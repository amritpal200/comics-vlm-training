"""Sequential comic stream boundaries and lightweight checkpoint identity."""
import json
from pathlib import Path

IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "gif", "image"}


def read_splits(root):
    import yaml

    data = yaml.safe_load((Path(root) / ".nv-meta/split.yaml").read_text())
    if data.get("exclude"):
        raise ValueError("Sequential comics currently require an empty Energon exclude list.")
    splits = data["split_parts"]
    names = [name for names in splits.values() for name in names]
    if len(names) != len(set(names)):
        raise ValueError("A TAR belongs to more than one split.")
    for name in names:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".tar":
            raise ValueError(f"Expected a relative, uncompressed TAR path: {name}")
    return splits


def dataset_manifest(root):
    root = Path(root)
    splits = read_splits(root)
    shards = {}
    for names in splits.values():
        for name in names:
            stat = (root / name).stat()
            shards[name] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return {"splits": splits, "shards": shards}


def split_page_count(root, split):
    """Pages in a split, from Energon's per-shard counts (.nv-meta/.info.json)."""
    root = Path(root)
    counts = json.loads((root / ".nv-meta" / ".info.json").read_text())["shard_counts"]
    names = read_splits(root)[split]
    missing = [name for name in names if name not in counts]
    if missing:
        raise ValueError(f"Energon shard counts missing for {missing[:3]}")
    return sum(counts[name] for name in names)


def consecutive_pages(left, right):
    """Use explicit order when present; otherwise trust same-TAR stream order."""
    def source(page):
        return tuple((str(s.dataset_path), s.shard_name) for s in page.__sources__)
    a = left.document["tasks"].get("multi_page", {}).get("order")
    b = right.document["tasks"].get("multi_page", {}).get("order")
    if not source(left) or source(left) != source(right):
        return False
    if a is not None and b is not None:
        return a["group"] == b["group"] and b["position"] == a["position"] + 1
    # Missing order: user-authorized assumption that adjacent TAR pages belong
    # together. Still prevent a repeated TAR's last page joining its first page.
    for first, second in zip(left.__sources__, right.__sources__):
        if isinstance(first.index, int) and isinstance(second.index, int):
            if second.index != first.index + 1:
                return False
    return left.__key__ != right.__key__


def documents_for_window(pages):
    """Give the resolver temporary order metadata without changing stored JSONs."""
    documents = [page.document for page in pages]
    if all(doc["tasks"].get("multi_page", {}).get("order") is not None for doc in documents):
        return documents
    # The caller has already checked same-TAR sequential adjacency. The resolver
    # needs one consistent local sequence, including windows mixing known/null order.
    group = repr(tuple((str(s.dataset_path), s.shard_name) for s in pages[0].__sources__))
    return [{**doc, "tasks": {**doc["tasks"], "multi_page": {
        **doc["tasks"]["multi_page"],
        "order": {"group": f"assumed-tar:{group}", "position": i},
    }}} for i, doc in enumerate(documents)]
