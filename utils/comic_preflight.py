"""User-run import/config check; optional tiny CUDA kernel check, never training."""
import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local/comic_qwen3_5_2b.toml")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    for name in ["torch", "transformers", "megatron-energon", "attn-gym", "spmd-types",
                 "apache-tvm-ffi", "tilelang", "comic-maestro-data"]:
        print(name, importlib.metadata.version(name), flush=True)
    for name in ["data.comic_encoder", "models.qwen3_5.gdn", "train.train_qwen",
                 "comic_maestro.instructions.compact", "comic_maestro.instructions.multipage"]:
        importlib.import_module(name)
        print("import OK:", name, flush=True)
    from train.config import Config
    from train.config_manager import ConfigManager
    from transformers import AutoProcessor
    from comic_maestro.instructions.compact import TaskCatalog
    from data.comic_tasks import TaskSelector

    cfg = ConfigManager(Config).parse_args(["--config", args.config])
    hf = json.loads((Path(cfg.training.model_dir) / "config.json").read_text())
    if hf.get("model_type") != "qwen3_5":
        raise ValueError("Expected Qwen3.5 checkpoint")
    processor = AutoProcessor.from_pretrained(cfg.training.model_dir, local_files_only=True)
    catalog = TaskCatalog.load(cfg.data.comic_catalog)
    TaskSelector(catalog, processor.tokenizer, seq_len=cfg.data.seq_len,
                 context_weights=cfg.data.comic_context_weights,
                 family_weights=cfg.data.comic_family_weights,
                 page_probabilities=(cfg.data.comic_single_page_probability,
                                     cfg.data.comic_double_page_probability,
                                     cfg.data.comic_triple_page_probability,
                                     cfg.data.comic_quadruple_page_probability))
    if not list(Path(cfg.training.model_dir).glob("*.safetensors")):
        raise ValueError("Model snapshot has no safetensors files")
    print("catalog:", catalog.sha256)
    print("Local processor/catalog/config OK (weights not loaded).")
    if args.cuda:
        import torch
        from attn_gym.linear import causal_conv1d

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        # Check the actual imported kernel at call time, not just pip metadata.
        x = torch.randn(16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(16, 1, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        result = causal_conv1d(
            x.unsqueeze(0), w.squeeze(1), activation="silu",
            cu_seqlens=torch.tensor([0, 16], device="cuda", dtype=torch.int32),
        )
        result.float().square().sum().backward()
        torch.cuda.synchronize()
        assert torch.isfinite(result).all() and torch.isfinite(x.grad).all()
        print("CUDA convolution forward/backward OK:", torch.cuda.get_device_name())
    print("Preflight complete. Full model/GDN/collective validation still requires the debug run.")


if __name__ == "__main__":
    main()
