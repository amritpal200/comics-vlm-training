"""Sequential comic stream boundaries and lightweight checkpoint identity."""
from pathlib import Path

IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "gif"}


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


def consecutive_pages(left, right):
    """Never group across TARs, datasets, missing positions or chapter boundaries."""
    def source(page):
        return tuple((str(s.dataset_path), s.shard_name) for s in page.__sources__)
    a = left.document["tasks"].get("multi_page", {}).get("order")
    b = right.document["tasks"].get("multi_page", {}).get("order")
    return bool(source(left) and source(left) == source(right) and a and b
                and a["group"] == b["group"] and b["position"] == a["position"] + 1)
