"""Fixed validation snapshots, selected from val TARs without rewriting data.

Only the offline builder scans TAR headers. Evaluation seeks to saved member
offsets, verifies selected payloads, and replays frozen tasks and answer formats.
"""
from collections import Counter, defaultdict, deque
import hashlib
import io
import json
from pathlib import Path
import random
import tarfile

from data.comic_stream import IMAGE_EXTENSIONS, consecutive_pages, documents_for_window, read_splits
from data.comic_formats import FORMAT_VERSION, FORMATS
from data.comic_tasks import NoTask


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def encoding_policy(encoder):
    tokenizer = encoder.tokenizer
    backend = getattr(tokenizer, "backend_tokenizer", None)
    vocab = backend.to_str() if backend is not None else getattr(tokenizer, "get_vocab", lambda: {})()
    processor = getattr(encoder, "processor", None)
    image_processor = getattr(processor, "image_processor", None)
    policy = {"seq_len": encoder.row_length,
            "image_limit": encoder.data_args.comic_max_image_size,
            "tokenizer": digest(vocab),
            "chat_template": getattr(processor, "chat_template", None),
            "image_processor": image_processor.to_dict() if image_processor is not None else {},
            "image_token_id": encoder.image_token_id,
            "answer_format_version": FORMAT_VERSION}
    # Only when set, so manifests built before the switch existed stay valid.
    coordinates = getattr(encoder.data_args, "comic_coordinate_format", "")
    if coordinates:
        policy["coordinate_format"] = coordinates
    return json.loads(json.dumps(policy))


def page_record(root, shard, item, document, image=None):
    from data.comic_encoder import ComicPage
    from megatron.energon.epathlib import EPath
    from megatron.energon.source_info import SourceInfo
    return ComicPage(__key__=item["key"], __restore_key__=("manifest", shard, item["index"]),
                     __sources__=(SourceInfo(dataset_path=EPath(str(root)), index=item["index"],
                                             shard_name=shard, file_names=()),),
                     __subflavors__={"type_dataset": "comics"}, document=document, image=image)


def tar_pages(root, shard):
    """Read metadata only; image payloads are read only for shortlisted entries."""
    with tarfile.open(Path(root) / shard, "r:") as archive:
        current, item, index = None, {}, -1
        for member in archive:
            if not member.isfile() or "." not in member.name:
                continue
            key, extension = member.name.rsplit(".", 1)
            if extension not in IMAGE_EXTENSIONS | {"json"}:
                continue
            if key != current:
                if item:
                    yield item
                index += 1
                current, item = key, {"key": key, "index": index, "shard": shard}
            field = "json" if extension == "json" else "image"
            if field in item:
                raise ValueError(f"Duplicate {field} member for {shard}:{key}")
            item[field] = {"offset": member.offset_data, "size": member.size}
            if field == "json":
                try:
                    item["document"] = json.load(archive.extractfile(member))
                except (ValueError, UnicodeError):
                    item["document"] = None
        if item:
            yield item


def load_pages(root, refs, verify=True):
    from PIL import Image
    from megatron.energon import SkipSample
    from data.comic_encoder import cooker_comics
    pages = []
    for ref in refs:
        payloads = {}
        path = Path(root) / ref["shard"]
        with path.open("rb") as stream:
            for kind in ("json", "image"):
                location = ref[kind]
                if location["offset"] < 0 or location["size"] < 1:
                    raise ValueError("Invalid manifest member location")
                stream.seek(location["offset"])
                blob = stream.read(location["size"])
                if len(blob) != location["size"]:
                    raise ValueError(f"Truncated validation member: {path}")
                checksum = hashlib.sha256(blob).hexdigest()
                if verify and location.get("sha256") != checksum:
                    raise ValueError(f"Validation member changed: {path}:{ref['key']}:{kind}")
                if not verify:
                    location["sha256"] = checksum
                payloads[kind] = blob
        document = json.loads(payloads["json"])
        with Image.open(io.BytesIO(payloads["image"])) as im:
            if getattr(im, "n_frames", 1) != 1:
                raise SkipSample("animated_validation_image")
            image = im.convert("RGB")
        # Apply the same empty/legacy source policy as the training cooker.
        cooker_comics({"__key__": ref["key"], "__restore_key__": (),
                       "json": document, "png": image})
        pages.append(page_record(root, ref["shard"], ref, document, image))
    return pages


def rank_slots(count, rank, world_size):
    """Equal forward counts; duplicates in the last round are excluded from metrics."""
    if count < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid validation count/rank")
    for start in range(0, count, world_size):
        index = start + rank
        yield (index if index < count else 0), index < count


class ManifestValidation:
    def __init__(self, path, encoder):
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.data = json.loads(raw)
        if self.data.get("version") != 1 or self.data.get("split") != "val":
            raise ValueError("Expected a version-1 val manifest")
        encoder._resources()
        if self.data["catalog_sha256"] != encoder._catalog.sha256:
            raise ValueError("Validation catalog differs from manifest")
        if self.data["encoding_policy"] != encoding_policy(encoder):
            raise ValueError("Validation encoding policy changed; rebuild/version the manifest")
        self.entries = self.data["entries"]
        if not self.entries:
            raise ValueError("Empty validation manifest")
        self.encoder = encoder
        self.root = Path(encoder.data_args.comic_root)
        allowed = set(read_splits(self.root)["val"])
        for shard, size in self.data["shards"].items():
            if shard not in allowed or (self.root / shard).stat().st_size != size:
                raise ValueError(f"Validation TAR missing, changed, or outside val split: {shard}")
        for entry in self.entries:
            for ref in entry["pages"]:
                if ref["shard"] not in self.data["shards"]:
                    raise ValueError("Unregistered validation TAR")
        if len({entry["id"] for entry in self.entries}) != len(self.entries):
            raise ValueError("Duplicate validation entry IDs")

    def batches(self, rank, world_size):
        from megatron.energon import SkipSample
        for index, score in rank_slots(len(self.entries), rank, world_size):
            entry = self.entries[index]
            try:
                pages = load_pages(self.root, entry["pages"])
                encoded, _, reason = self.encoder.encode_window(
                    pages, entry["seed"], fixed_task=entry["task"], fixed_format=entry["format"])
                if encoded is None:
                    raise ValueError(f"Frozen validation example rejected: {reason}")
                if encoded.length != entry["tokens"]:
                    raise ValueError("Frozen validation example token length changed")
                batch = self.encoder.batch([self.encoder.pack_selected_samples([encoded])])
                yield batch, score
            except (SkipSample, NoTask) as error:
                raise ValueError(f"Frozen validation example unavailable: {entry['id']}") from error


def build_manifest(encoder, *, per_family=160, seed=1234, max_pages=0, families=None, progress=None):
    """Reservoir sample one random option/family/anchor; fully encode only finalists.

    max_pages=0 scans all val metadata. The manifest snapshots resolved tasks,
    not full annotations; selected original payloads are integrity-checked later.
    """
    from comic_maestro.instructions.compose import FAMILIES
    from comic_maestro.instructions.context import bucket
    from comic_maestro.instructions.multipage import TaskTooLarge
    from data.comic_resolver import TrainingCompactResolver
    from data.comic_multipage import TrainingMultiPageResolver
    from megatron.energon import SkipSample

    if per_family < 1 or max_pages < 0:
        raise ValueError("per_family must be positive and max_pages nonnegative")
    encoder._resources()
    root, catalog, sizer = Path(encoder.data_args.comic_root), encoder._catalog, encoder._selector.sizer
    registered = set(FAMILIES) | set(catalog.data["multi_page"]["templates"])
    target = sorted(registered if families is None else families)
    if not target or set(target) - registered:
        raise ValueError("Unknown or empty family selection")
    rng = random.Random(seed)
    pools, seen, report = defaultdict(list), Counter(), Counter()
    capacity = per_family * 4

    def consider(family, refs, spec):
        if family not in target:
            return
        seen[family] += 1
        position = rng.randrange(seen[family])
        candidate = {"family": family, "pages": refs, "spec": spec,
                     "seed": rng.randrange(2**32)}
        if len(pools[family]) < capacity:
            pools[family].append(candidate)
        elif position < capacity:
            pools[family][position] = candidate

    shards = list(read_splits(root)["val"])
    rng.shuffle(shards)
    stopped = False
    for shard in shards:
        window = deque()
        def anchors():
            nonlocal stopped
            for item in tar_pages(root, shard):
                if max_pages and report["pages_scanned"] >= max_pages:
                    stopped = True
                    break
                report["pages_scanned"] += 1
                window.append(item)
                if len(window) == 4:
                    yield list(window)
                    window.popleft()
            while window:
                yield list(window)
                window.popleft()
        for items in anchors():
            pages, refs = [], []
            for item in items:
                doc = item.get("document")
                if (not isinstance(doc, dict) or not isinstance(doc.get("tasks"), dict)
                        or not doc["tasks"] or "image" not in item
                        or not any(isinstance(doc.get(k), dict) and doc[k]
                                   for k in ("magi3", "qwen32B"))):
                    break
                page = page_record(root, shard, item, doc)
                if pages and not consecutive_pages(pages[-1], page):
                    break
                pages.append(page)
                refs.append({k: v for k, v in item.items() if k != "document"})
            if not pages:
                report["invalid_anchors"] += 1
                continue
            options = defaultdict(list)
            for cap, grouped in pages[0].document["tasks"].get("context_index", {}).items():
                if int(cap) > encoder.row_length:
                    continue
                for family, entries in grouped.items():
                    options[family].extend(entries)
            for family, choices in options.items():
                if choices:
                    recipe, question, _ = rng.choice(choices)
                    consider(family, refs[:1], {"kind": "single", "recipe": recipe, "question": question})
            if len(pages) >= 2:
                # Discover every size so three-page-only families cannot vanish
                # because an anchor happened to draw two or four pages.
                multi_options = defaultdict(list)
                for count in range(2, len(pages) + 1):
                    try:
                        resolver = TrainingMultiPageResolver(documents_for_window(pages[:count]),
                                                              catalog, context_sizer=sizer)
                        for family, choices in resolver.available().items():
                            if choices:
                                multi_options[family].append((count, choices, len(resolver.templates[family])))
                    except NoTask:
                        report["legacy_multi_windows"] += 1
                for family, options in multi_options.items():
                    count, choices, questions = rng.choice(options)
                    consider(family, refs[:count], {"kind": "multi", "option": rng.choice(choices),
                                                   "question": rng.randrange(questions)})
        if progress:
            progress(f"Scanned {report['pages_scanned']} pages; finished {shard}")
        if stopped:
            break

    entries, shortages = [], {}
    for family in target:
        candidates = pools[family]
        rng.shuffle(candidates)
        accepted = 0
        for candidate in candidates:
            if accepted >= per_family:
                break
            try:
                pages = load_pages(root, candidate["pages"], verify=False)
                documents = documents_for_window(pages)
                spec = candidate["spec"]
                if spec["kind"] == "single":
                    task = TrainingCompactResolver(documents[0], catalog).resolve(spec["recipe"], spec["question"])
                else:
                    resolver = TrainingMultiPageResolver(documents, catalog, context_sizer=sizer)
                    task = resolver.resolve(family, spec["option"], spec["question"])
                estimate = sizer.length(task, len(pages))
                cap = bucket(estimate, sizer.config)
                if cap is None or cap > encoder.row_length:
                    raise NoTask("context_limit")
                task.update(requested_pages=len(pages), requested_context=cap,
                            context_bucket=cap, estimated_context_tokens=estimate)
                answer_format = FORMATS[accepted % len(FORMATS)]
                encoded, _, reason = encoder.encode_window(pages, candidate["seed"],
                                                            fixed_task=task, fixed_format=answer_format)
                if encoded is None:
                    report[f"rejected/{reason}"] += 1
                    continue
                entry = {**candidate, "task": task, "format": answer_format, "tokens": encoded.length}
                entry["id"] = digest(entry)
                entries.append(entry)
                accepted += 1
            except (NoTask, SkipSample, TaskTooLarge):
                report["rejected/unavailable"] += 1
        if accepted < per_family:
            shortages[family] = {"requested": per_family, "selected": accepted}
        if progress:
            progress(f"{family}: selected {accepted}/{per_family}")
    rng.shuffle(entries)
    selected_shards = {ref["shard"] for entry in entries for ref in entry["pages"]}
    return {"version": 1, "split": "val", "seed": seed, "catalog_sha256": catalog.sha256,
            "encoding_policy": encoding_policy(encoder),
            "shards": {shard: (root / shard).stat().st_size for shard in sorted(selected_shards)},
            "entries": entries, "report": {"counts": dict(report), "eligible_anchors": dict(seen),
              "selected_families": dict(Counter(e["family"] for e in entries)),
              "selected_pages": dict(Counter(len(e["pages"]) for e in entries)),
              "selected_formats": dict(Counter(e["format"] for e in entries)),
              "selected_contexts": dict(Counter(e["task"]["context_bucket"] for e in entries)),
              "shortages": shortages}}
