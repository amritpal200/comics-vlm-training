"""Checkpoint identity for the data stream and task policy."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path


def contract(data, training, dp_size):
    from comic_maestro.instructions.compact import TaskCatalog
    from data.comic_stream import dataset_manifest

    catalog = TaskCatalog.load(data.comic_catalog)
    settings = asdict(data)
    for key in ("data_path", "comic_root", "comic_catalog",
                "comic_log_every", "val_every", "val_early_every", "val_early_until",
                "comic_adaptive_weights_file",
                "val_batches", "comic_val_manifest",
                "restore_dataloader_state"):
        settings.pop(key)
    template = Path(training.chat_template).read_bytes()
    return {
        "adapter_version": 9, "dataset": dataset_manifest(data.comic_root),
        "grouping": "rolling-sequential-pages", "catalog": catalog.sha256,
        "settings": settings, "dp_size": dp_size,
        "chat_template_sha256": hashlib.sha256(template).hexdigest(),
    }


def validate_contract(path, expected):
    saved = json.loads(Path(path).read_text())
    # JSON normalizes integer keys in the context weight mapping.
    if saved != json.loads(json.dumps(expected)):
        raise ValueError("Comic checkpoint data contract changed. Keep dataset, catalog, sampling, "
                         "worker/rank layout and chat template fixed for resume.")
