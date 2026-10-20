"""Read-only sequence lookup for shuffled Energon anchors.

Build once between runs, never while training. TAR offsets avoid rescanning an
archive for every neighbour. The index is relocatable with its dataset folder.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import tarfile
import tempfile

IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "gif"}
SCHEMA = 1


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_splits(root):
    import yaml

    data = yaml.safe_load((Path(root) / ".nv-meta/split.yaml").read_text())
    if data.get("exclude"):
        raise ValueError("Comic index currently requires an empty Energon exclude list.")
    splits = data["split_parts"]
    names = [name for names in splits.values() for name in names]
    if len(names) != len(set(names)):
        raise ValueError("A TAR belongs to more than one split.")
    for name in names:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".tar":
            raise ValueError(f"Expected a relative, uncompressed TAR path: {name}")
    return splits


def build_index(root, output, catalog_path, *, overwrite=False):
    from comic_maestro.instructions.compact import CompactResolver, TaskCatalog

    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} exists; use --overwrite between runs.")
    catalog = TaskCatalog.load(catalog_path)
    splits = read_splits(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".comic-index-", dir=output.parent)
    os.close(fd)
    conn = sqlite3.connect(temporary)
    try:
        conn.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE pages (
                key TEXT PRIMARY KEY, shard TEXT NOT NULL, split TEXT NOT NULL,
                json_offset INTEGER, json_size INTEGER, json_member TEXT,
                image_offset INTEGER, image_size INTEGER, image_member TEXT,
                sequence TEXT, position INTEGER
            );
            CREATE INDEX page_order ON pages(sequence, position);
        """)
        manifest, counts = {}, {}
        for split, names in splits.items():
            counts[split] = 0
            for name in names:
                path = root / name
                before = path.stat()
                pending_key, members = None, {}

                def finish():
                    if pending_key is None:
                        return
                    images = [v for ext, v in members.items() if ext in IMAGE_EXTENSIONS]
                    if "json" not in members or len(images) != 1 or len(members) != 2:
                        raise ValueError(f"{name}/{pending_key}: expected one image and one JSON")
                    jm, document = members["json"]
                    im, _ = images[0]
                    resolver = CompactResolver(document, catalog, verify_annotations=True)
                    expected_image_hash = resolver.tasks["metadata"].get("image_sha256")
                    if expected_image_hash:
                        with archive.extractfile(im) as image_stream:
                            actual_image_hash = hashlib.file_digest(image_stream, "sha256").hexdigest()
                        if actual_image_hash != expected_image_hash:
                            raise ValueError(f"{name}/{pending_key}: image checksum mismatch")
                    if "context_index" not in resolver.tasks:
                        raise ValueError(f"{name}/{pending_key}: missing context_index; prepare tasks first")
                    # Validate all references offline without expanding all questions.
                    for pointer_index in range(len(resolver.tasks["annotation_paths"])):
                        resolver.decode({"$ref": pointer_index})
                    order = resolver.tasks.get("multi_page", {}).get("order")
                    group, position = None, None
                    if order is not None:
                        group, position = order["group"], order["position"]
                        if not isinstance(group, str) or not group or type(position) is not int:
                            raise ValueError(f"{pending_key}: invalid sequence order")
                    conn.execute(
                        "INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (pending_key, name, split, jm.offset_data, jm.size, jm.name,
                         im.offset_data, im.size, im.name, group, position),
                    )
                    counts[split] += 1

                with tarfile.open(path, mode="r:") as archive:
                    for member in archive:
                        if not member.isfile():
                            continue
                        key, ext = member.name.rsplit(".", 1)
                        if key != pending_key:
                            finish()
                            pending_key, members = key, {}
                        if ext in members:
                            raise ValueError(f"Duplicate member in {name}: {member.name}")
                        document = json.load(archive.extractfile(member)) if ext == "json" else None
                        members[ext] = (member, document)
                    finish()
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError(f"TAR changed during indexing: {path}")
                manifest[name] = {"size": after.st_size, "mtime_ns": after.st_mtime_ns}
                conn.commit()
                print(f"Indexed {name} ({split})", flush=True)
        duplicate_positions = conn.execute(
            "SELECT COUNT(*) FROM (SELECT sequence, position FROM pages WHERE sequence IS NOT NULL "
            "GROUP BY sequence,position HAVING COUNT(*)>1)"
        ).fetchone()[0]
        metadata = dict(schema=SCHEMA, catalog_sha256=catalog.sha256, splits=splits,
                        manifest=manifest, counts=counts, duplicate_positions=duplicate_positions)
        metadata["fingerprint"] = digest(metadata)
        conn.executemany("INSERT INTO meta VALUES (?,?)",
                         ((k, json.dumps(v)) for k, v in metadata.items()))
        conn.commit()
        conn.close()
        os.replace(temporary, output)
        return metadata
    finally:
        conn.close()
        if os.path.exists(temporary):
            os.unlink(temporary)


class ComicIndex:
    def __init__(self, root, path, catalog_sha256):
        self.root = Path(root).resolve()
        self.connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
        self.connection.row_factory = sqlite3.Row
        self.meta = {r["key"]: json.loads(r["value"])
                     for r in self.connection.execute("SELECT * FROM meta")}
        if self.meta["schema"] != SCHEMA or self.meta["catalog_sha256"] != catalog_sha256:
            raise ValueError("Comic index schema/catalog mismatch; rebuild it.")
        if self.meta["splits"] != read_splits(self.root):
            raise ValueError("Dataset splits changed; rebuild the comic index.")
        for name, info in self.meta["manifest"].items():
            stat = (self.root / name).stat()
            if stat.st_size != info["size"] or stat.st_mtime_ns != info["mtime_ns"]:
                raise ValueError(f"TAR changed: {name}; rebuild the comic index.")

    def close(self):
        self.connection.close()

    def __del__(self):
        if hasattr(self, "connection"):
            self.connection.close()

    def window(self, key, split, max_pages=3):
        row = self.connection.execute("SELECT * FROM pages WHERE key=?", (key,)).fetchone()
        if row is None or row["split"] != split:
            raise ValueError(f"Anchor {key!r} is not indexed in split {split!r}")
        rows = [dict(row)]
        if row["sequence"] is None:
            return rows
        # Duplicate original positions are ambiguous, including the anchor.
        for offset in range(max_pages):
            matches = self.connection.execute(
                "SELECT * FROM pages WHERE sequence=? AND position=?",
                (row["sequence"], row["position"] + offset),
            ).fetchall()
            if len(matches) != 1 or matches[0]["split"] != split:
                break
            if offset:
                rows.append(dict(matches[0]))
        return rows

    def read_bytes(self, row, kind):
        with (self.root / row["shard"]).open("rb") as handle:
            handle.seek(row[f"{kind}_offset"])
            value = handle.read(row[f"{kind}_size"])
        if len(value) != row[f"{kind}_size"]:
            raise ValueError(f"Short TAR read: {row['key']}")
        return value

    def document(self, row):
        return json.loads(self.read_bytes(row, "json"))

    def image(self, row):
        from PIL import Image

        with Image.open(io.BytesIO(self.read_bytes(row, "image"))) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"Animated image is unsupported: {row['key']}")
            return image.convert("RGB")
