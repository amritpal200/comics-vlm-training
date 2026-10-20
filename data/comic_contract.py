"""Checkpoint identity for the data stream and task policy."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path


def contract(data, training, dp_size):
    from comic_maestro.instructions.compact import TaskCatalog
    from data.comic_index import ComicIndex

    catalog = TaskCatalog.load(data.comic_catalog)
    index = ComicIndex(data.comic_root, data.comic_index, catalog.sha256)
    try:
        settings = asdict(data)
        for key in ("data_path", "comic_root", "comic_index", "comic_catalog",
                    "comic_log_every", "val_every", "val_batches", "restore_dataloader_state"):
            settings.pop(key)
        template = Path(training.chat_template).read_bytes()
        return {
            "adapter_version": 1, "index": index.meta["fingerprint"],
            "catalog": catalog.sha256, "settings": settings, "dp_size": dp_size,
            "chat_template_sha256": hashlib.sha256(template).hexdigest(),
        }
    finally:
        index.close()


def validate_contract(path, expected):
    saved = json.loads(Path(path).read_text())
    # JSON normalizes integer keys in the context weight mapping.
    if saved != json.loads(json.dumps(expected)):
        raise ValueError("Comic checkpoint data contract changed. Keep index, catalog, sampling, "
                         "worker/rank layout and chat template fixed for resume.")
