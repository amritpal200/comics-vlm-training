"""Checkpoint identity for the data stream and task policy."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path


V2_DEFAULTS = {
    "comic_drawn_references": True, "comic_turns_weights": {1: 1.0}, "comic_chain_probability": 0.0,
    "comic_hierarchical_sampling": False, "comic_group_weights_file": "", "comic_density_multiplier": False,
    "comic_count_with_boxes_probability": 0.0, "comic_graph_relations_probability": 0.0,
    "comic_coordinate_format": "",  # values of the runs before these switches existed
    "comic_sparse_page_panels": 0, "comic_sparse_caption_boost": 2.0,
    "comic_graph_layouts": {}, "comic_graph_inline_full_share": 0.4, "comic_graph_chain_probability": 0.0,
    "comic_link_token_weight": 1.0, "comic_pair_token_weight": 1.0,  # e04
    "comic_graph_relations_probability_by_family": {}, "comic_graph_layouts_by_family": {},  # e05
}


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
    # Data v2 switches join the contract only when changed, so checkpoints written
    # before they existed (adapter_version 9) still resume with default settings.
    for key, default in V2_DEFAULTS.items():
        if settings.get(key) == default:
            settings.pop(key, None)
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
