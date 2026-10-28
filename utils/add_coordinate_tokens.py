"""Make a copy of a Qwen3.5 HF model with coordinate tokens <c0>..<c1000> (CPU, one-off).

For data.comic_coordinate_format = "tokens" (data/comic_formats.py). Adds the 1,001
tokens to the tokenizer as regular (non-special) tokens, so generated text keeps them,
and grows the tied embedding to the next multiple of 128 rows. Existing rows are copied
unchanged; <cN> starts as the mean of the digit-token embeddings of str(N) plus small
noise. config.json gets the new vocab_size. The training, checkpoint and export code
read the vocabulary from config.json, so pointing training.model_dir at the copy is all
that is needed.

  python utils/add_coordinate_tokens.py --model-dir /data/151-3/comics/models/Qwen3.5-2B \
      --output /data/151-3/comics/models/Qwen3.5-2B-coord
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EMBEDDING = "model.language_model.embed_tokens.weight"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", type=float, default=0.02, help="Noise std as a fraction of the embedding std")
    a = p.parse_args()

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from tokenizers import AddedToken
    from transformers import AutoTokenizer
    from data.comic_formats import COORDINATE_TOKENS

    source, output = Path(a.model_dir), Path(a.output)
    if output.exists():
        raise SystemExit(f"Output exists: {output}")
    config = json.loads((source / "config.json").read_text())
    text = config.get("text_config", config)
    if not (config.get("tie_word_embeddings") or text.get("tie_word_embeddings")):
        raise SystemExit("Expected tied word embeddings (one embedding tensor)")
    old_vocab = text["vocab_size"]

    tokenizer = AutoTokenizer.from_pretrained(source)
    base = len(tokenizer)
    digit_ids = {n: tokenizer.encode(str(n), add_special_tokens=False) for n in range(1001)}
    if any(t in tokenizer.get_vocab() for t in COORDINATE_TOKENS):
        raise SystemExit("Tokenizer already has coordinate tokens")
    tokenizer.add_tokens([AddedToken(t, normalized=False, special=False, single_word=False,
                                     lstrip=False, rstrip=False) for t in COORDINATE_TOKENS])
    ids = tokenizer.convert_tokens_to_ids(COORDINATE_TOKENS)
    if ids != list(range(base, base + len(COORDINATE_TOKENS))):
        raise SystemExit("Coordinate token ids are not contiguous")
    new_vocab = max(old_vocab, -(-len(tokenizer) // 128) * 128)

    output.mkdir(parents=True)
    index = json.loads((source / "model.safetensors.index.json").read_text())
    files = sorted(set(index["weight_map"].values()))
    generator = torch.Generator().manual_seed(a.seed)
    total = 0
    for name in files:
        tensors = {}
        with safe_open(source / name, "pt") as f:
            metadata = f.metadata()
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        if EMBEDDING in tensors:
            old = tensors[EMBEDDING]
            weight = torch.zeros(new_vocab, old.shape[1], dtype=old.dtype)
            weight[:old.shape[0]] = old
            reference = old[:base].float()
            std = float(reference.std())
            for n, token_id in zip(range(1001), ids):
                row = reference[digit_ids[n]].mean(0)
                row += torch.randn(row.shape, generator=generator) * std * a.noise
                weight[token_id] = row.to(old.dtype)
            weight[base + len(ids):] = 0
            tensors[EMBEDDING] = weight
        total += sum(t.numel() * t.element_size() for t in tensors.values())
        save_file(tensors, output / name, metadata=metadata or {"format": "pt"})
    index.setdefault("metadata", {})["total_size"] = total
    (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    text["vocab_size"] = new_vocab
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for item in source.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name not in (
                "config.json", "model.safetensors.index.json") and not (output / item.name).exists():
            shutil.copy2(item, output / item.name)
    tokenizer.save_pretrained(output)
    (output / "coordinate_tokens.json").write_text(json.dumps({
        "source": str(source), "first_id": base, "count": len(ids), "old_vocab_size": old_vocab,
        "vocab_size": new_vocab, "init": "mean of digit-token embeddings + noise", "noise": a.noise,
        "seed": a.seed}, indent=2) + "\n")
    print(f"{len(ids)} coordinate tokens, ids {base}..{base + len(ids) - 1}, vocab {old_vocab} -> {new_vocab}"
          f" -> {output}")


if __name__ == "__main__":
    main()
