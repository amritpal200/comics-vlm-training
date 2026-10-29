"""Rollout generation for RL (post_training/00_RL_GENERAL.md, R0.1).

Our training model has no KV/recurrent cache, so rollouts use the transformers
implementation of Qwen3.5 in the same process: one bf16 copy of the policy per GPU,
refreshed from the training model before each rollout batch through the same state-dict
adapter the HF export uses. Sampling: temperature 1.0, top_p 1.0, one seeded generator per
rank; a sequence stops at end-of-turn (<|im_end|>). Prompts use the comic inference chat
template, the same image size limit as training and the processor's max_pixels.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


def _is_oom(error):
    """Out of memory, also when it surfaces inside cuDNN attention as a failed kernel launch
    (CUDA error 2), as in the RL smoke tests 48205072 / 48207616."""
    if isinstance(error, torch.OutOfMemoryError):
        return True
    text = str(error)
    return isinstance(error, RuntimeError) and ("out of memory" in text or
                                                ("CUDNN" in text and "err 2 " in text))


@dataclass
class Rollout:
    response_ids: list      # sampled tokens, including the final <|im_end|> when present
    text: str               # decoded answer without the end-of-turn token
    truncated: bool         # hit the length cap before <|im_end|>


class RolloutGenerator:
    def __init__(self, model_dir, device, chat_template="assets/chat_template_comic_inference.jinja",
                 max_pixels=1048576):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        self.device = torch.device(device)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16).to(self.device)
        self.model.eval().requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(model_dir, max_pixels=max_pixels)
        self.processor.chat_template = Path(chat_template).read_text()
        tokenizer = self.processor.tokenizer
        self.eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.pad = tokenizer.pad_token_id
        self.model_dir = str(model_dir)
        self._adapter = None

    def offload(self):
        """Move the generation model to CPU while the GPU trains (~4.4 GB): the SFT guard step
        ran out of memory with it resident (RC smoke test 48224748)."""
        self.model.to("cpu")
        torch.cuda.empty_cache()

    def _on_device(self):
        if next(self.model.parameters()).device != self.device:
            self.model.to(self.device)

    @torch.no_grad()
    def sync(self, train_model):
        """Copy the training model's weights into the generation model (tied lm_head)."""
        from models.qwen3_5.state_dict_adapter import Qwen35StateDictAdapter
        self._on_device()
        if self._adapter is None:
            self._adapter = Qwen35StateDictAdapter(train_model.config, self.model_dir)
        state = {}
        for key, value in train_model.state_dict().items():
            value = value.full_tensor() if hasattr(value, "full_tensor") else value
            state[key] = value.detach()
        hf = self._adapter.to_hf(state)
        target = self.model.state_dict()
        missing = set(target) - set(hf) - {"lm_head.weight"}
        if missing:
            raise KeyError(f"generation model weights not provided: {sorted(missing)[:5]}")
        for key, value in hf.items():
            target[key].copy_(value.to(device=self.device, dtype=target[key].dtype))
        self.model.tie_weights()

    def prompt_text(self, messages):
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def expected_tokens(self, text):
        return len(self.processor.tokenizer(text, add_special_tokens=False)["input_ids"])

    @torch.no_grad()
    def generate(self, prompts, *, n, max_new_tokens, seed, batch_rows=128, temperature=1.0, top_p=1.0,
                 greedy=False, length_ratio=0.0, min_cap=64):
        """prompts: [dict(messages, images, cap?, expected_tokens?)] -> [[Rollout] * n] in prompt order.

        A generate call runs until its longest sequence ends, so prompts are bucketed by
        length cap (powers of two) and each call holds one bucket: short answers never wait
        for long ones. With length_ratio > 0, a prompt's cap is min(cap, max(min_cap,
        length_ratio x reference answer tokens)): runaway answers stop early (they would be
        truncated -> reward 0 anyway). A call that runs out of memory is split in half."""
        torch.manual_seed(seed)
        self._on_device()
        torch.cuda.empty_cache()   # training blocks cached by PyTorch leave no room for cuDNN otherwise
        caps = []
        for p in prompts:
            cap = p.get("cap", max_new_tokens)
            if length_ratio > 0 and p.get("expected_tokens"):
                cap = min(cap, max(min_cap, int(length_ratio * p["expected_tokens"])))
            caps.append(cap)
        bucket = lambda i: 1 << max(0, (caps[i] - 1).bit_length())  # noqa: E731
        order = sorted(range(len(prompts)), key=lambda i: (bucket(i), caps[i]))
        per_call = max(1, batch_rows // n)
        results = [None] * len(prompts)
        chunks, current = [], []
        for i in order:
            if current and (len(current) >= per_call or bucket(i) != bucket(current[0])):
                chunks.append(current)
                current = []
            current.append(i)
        if current:
            chunks.append(current)
        while chunks:
            chunk = chunks.pop(0)
            try:
                self._generate_chunk(chunk, prompts, caps, results, n, greedy, temperature, top_p)
            except (torch.OutOfMemoryError, RuntimeError) as error:
                if not _is_oom(error):
                    raise
                torch.cuda.empty_cache()
                if len(chunk) == 1:
                    raise
                half = len(chunk) // 2
                chunks[:0] = [chunk[:half], chunk[half:]]
        return results

    def _generate_chunk(self, chunk, prompts, caps, results, n, greedy, temperature, top_p):
        cap = max(caps[i] for i in chunk)
        texts, images = [], []
        for i in chunk:
            text = self.prompt_text(prompts[i]["messages"])
            for _ in range(n):
                texts.append(text)
                images.extend(prompts[i]["images"])
        inputs = self.processor(text=texts, images=images or None, return_tensors="pt", padding=True,
                                padding_side="left").to(self.device)
        sampling = ({"do_sample": False} if greedy else
                    {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": 0})
        out = self.model.generate(**inputs, max_new_tokens=cap, eos_token_id=self.eos, pad_token_id=self.pad,
                                  **sampling)
        new = out[:, inputs["input_ids"].shape[1]:].tolist()
        del out, inputs
        for k, i in enumerate(chunk):
            rollouts = []
            for row in new[k * n:(k + 1) * n]:
                if self.eos in row[:caps[i]]:
                    ids = row[:row.index(self.eos) + 1]
                    truncated = False
                else:
                    ids = [t for t in row if t != self.pad][:caps[i]]
                    truncated = True
                text = self.processor.tokenizer.decode(ids[:-1] if not truncated else ids,
                                                       skip_special_tokens=False)
                rollouts.append(Rollout(ids, text, truncated))
            results[i] = rollouts
