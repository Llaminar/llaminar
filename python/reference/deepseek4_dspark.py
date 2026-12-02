"""CPU DSpark oracle for a DeepSeek-V4 target GGUF and its DFLASH draft GGUF.

The backbone follows the Vision-Exp inference/model.py. The request policy is
Llaminar's seeded, serial-equivalent target sampling, not DeepSeek's Gumbel
proposal sampler or probability-ratio rejection. History is independently
recomputed from committed target inputs; no draft rows persist across steps.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

from .deepseek4 import DeepSeekV4Config, DeepSeekV4Reference, load_gguf_tensors, rms

BLOCK_SIZE = 5
TRACE_VERSION = 1
TOP_K = 16
NO_CAPTURE = lambda _name, _tensor: None


@dataclass(frozen=True)
class SamplingPolicy:
    """Fixed top-k, no penalties, top-p=1; draft and target have separate RNG keys."""

    temperature: float
    seed: int

    def __post_init__(self) -> None:
        if self.temperature not in (0.0, 1.0) or not 0 < self.seed < 2**64:
            raise ValueError("tiny DSpark requires temperature 0 or 1 and a nonzero uint64 seed")

    def draw(self, position: int, *, draft: bool = False) -> int:
        """Return the 24 random bits used by SamplingMath.h's SplitMix64 draw."""
        mask = (1 << 64) - 1
        # Domain-separate the proposals without changing the serial target's key.
        key = self.seed ^ 0xD1B54A32D192ED03 if draft else self.seed
        x = (key + 8 * position + 0x9E3779B97F4A7C15) & mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return (x ^ (x >> 31)) >> 40

    def sample(self, logits: torch.Tensor, position: int, *, draft: bool = False) -> dict:
        """Record the ordered top-k support, exact draw bits, and selected token."""
        ids = torch.argsort(logits, descending=True, stable=True)[:TOP_K]
        scores = logits[ids].tolist()
        ids = ids.tolist()
        bits = self.draw(position, draft=draft)
        token = ids[0]
        if self.temperature:
            weights = np.exp(np.asarray(scores, dtype=np.float32) - np.float32(scores[0]))
            probs = weights / np.cumsum(weights, dtype=np.float32)[-1]
            cdf = np.cumsum(probs, dtype=np.float32)
            boundary = np.float32(bits / 2**24) * cdf[-1]
            token = ids[int(np.searchsorted(cdf, boundary, side="left"))]
        return {"position": position, "draw_u24": bits, "ids": ids, "logits": scores, "token": token}


class DeepSeekV4DSparkReference(DeepSeekV4Reference):
    """Independent full-history draft oracle; reuse target V4 block arithmetic only."""

    def __init__(self, target: DeepSeekV4Reference, draft_path: str):
        self.target, self.qat = target, target.qat
        md, self.w = load_gguf_tensors(draft_path)
        if md.get("general.architecture") != "dflash":
            raise ValueError("DSpark draft requires a dflash GGUF")
        self.cfg = c = DeepSeekV4Config.from_metadata(md, architecture="dflash")
        c.vocab_size = target.cfg.vocab_size
        self.layers = tuple(int(i) - 1 for i in md["dflash.target_layers"])
        self.noise_token = int(md["tokenizer.ggml.mask_token_id"])
        rank = self._t("markov_w1.weight").shape[-1]
        if (md["dflash.block_size"] != BLOCK_SIZE or md.get("dflash.sample_from_anchor", True) is not True
                or md.get("dflash.has_confidence_head", True) is not True
                or c.n_layer != 3 or c.compress_ratios != [0] * c.n_layer or c.n_hash_layers):
            raise ValueError("expected a three-stage, width-five Vision-Exp DSpark draft")
        if (not self.layers or tuple(sorted(set(self.layers))) != self.layers
                or self.layers[0] < 0 or self.layers[-1] >= target.cfg.n_layer
                or c.n_embd != target.cfg.n_embd or not 0 <= self.noise_token < c.vocab_size
                or c.window < 1 or rank < 1):
            raise ValueError("DSpark draft is incompatible with target geometry")
        for name, shape in {
            "fc.weight": (c.n_embd, c.n_embd * len(self.layers)),
            "enc.output_norm.weight": (c.n_embd,),
            "markov_w1.weight": (c.vocab_size, rank), "markov_w2.weight": (c.vocab_size, rank),
            "conf_proj.weight": (1, c.n_embd + rank),
        }.items():
            if tuple(self._t(name).shape) != shape:
                raise ValueError(f"{name} must have shape {shape}")

    def forward_spec(self, prefix: Sequence[int], anchor: int, policy: SamplingPolicy,
                     capture: Callable[[str, torch.Tensor], None] = NO_CAPTURE) -> tuple[list[dict], list[float]]:
        """Propose five tokens after an already-sampled anchor; emit raw confidence logits."""
        if len(prefix) < 2:
            raise ValueError("DSpark oracle requires an initialized window and a decode row")
        c = self.cfg
        n = len(prefix)
        start = max(0, n - c.window)
        features = {}
        names = {f"layer{i}_layer_out": i for i in self.layers}

        def capture_main(name: str, tensor: torch.Tensor) -> None:
            if name in names:
                features[names[name]] = tensor[start:].reshape(n - start, self.target.cfg.hc_mult, c.n_embd).mean(1)

        self.target.forward(prefix, capture_main)
        main_hidden = torch.cat([features[i] for i in self.layers], 1)
        main_x = rms(main_hidden @ self._t("fc.weight").T, c.norm_eps, self._t("enc.output_norm.weight"))
        capture("main_hidden", main_hidden)
        capture("main_x", main_x)
        main_positions = torch.arange(start, n)
        draft_positions = torch.arange(n, n + BLOCK_SIZE)
        tokens = torch.tensor([anchor] + [self.noise_token] * (BLOCK_SIZE - 1))
        h = self.target.w["token_embd.weight"][tokens, None, :].repeat(1, c.hc_mult, 1)
        for i in range(c.n_layer):
            inv_freq = self._layer_rope(i)
            cap = lambda name, tensor: capture(f"draft{i}_{name}", tensor)
            main_kv = self.attention_latent(main_x, i, main_positions, inv_freq)
            if n > c.window:
                # Official attention enumerates the wrapped ring in physical slot order.
                main_kv = main_kv.roll(n % c.window, dims=0)
            cap("main_kv", main_kv)

            def attention(a: torch.Tensor) -> torch.Tensor:
                q, _ = self.attention_queries(a, i, draft_positions, inv_freq)
                block_kv = self.attention_latent(a, i, draft_positions, inv_freq)
                cap("block_kv", block_kv)
                # Every block query sees the same main window and all five draft rows.
                keys = torch.cat([main_kv, block_kv], 0)
                return self.attention_output(q, keys, i, draft_positions, inv_freq, cap)

            h = self.block(h, tokens, i, cap, attention)
        hidden = self.head_hidden(h)
        base_logits = rms(hidden, c.norm_eps, self._t("output_norm.weight")) @ self.target.w["output.weight"].T
        capture("base_logits", base_logits)
        records, embeddings = [], []
        previous = anchor
        for i, base in enumerate(base_logits):
            embed = self._t("markov_w1.weight")[previous]
            bias = self._t("markov_w2.weight") @ embed
            capture(f"markov_bias{i}", bias)
            records.append(policy.sample(base + bias, n + i, draft=True))
            previous = records[-1]["token"]
            embeddings.append(embed)
        scores = torch.cat([hidden, torch.stack(embeddings)], dim=1) @ self._t("conf_proj.weight").T
        return records, scores.flatten().tolist()

    def record(self, prompt: Sequence[int], steps: int, policy: SamplingPolicy,
               capture: Callable[[int, str, torch.Tensor], None] = lambda _step, _name, _tensor: None) -> dict:
        """Record grouped proposal/verification and independently recompute the serial stream."""
        if steps < 1 or len(prompt) < 2 or any(not 0 <= t < self.cfg.vocab_size for t in prompt):
            raise ValueError("DSpark oracle requires at least two text tokens and one transaction")
        prefix, prefix_size = list(prompt), len(prompt)
        transactions = []
        for i in range(steps):
            n = len(prefix)
            anchor = policy.sample(self.target.forward(prefix)[-1], n - 1)
            draft, confidence = self.forward_spec(prefix, anchor["token"], policy,
                                                  lambda name, tensor: capture(i, name, tensor))
            proposals = [r["token"] for r in draft]
            inputs = prefix + [anchor["token"], *proposals]
            logits = self.target.forward(inputs)
            target = [policy.sample(logits[n + j], n + j) for j in range(BLOCK_SIZE)]
            accepted = next((j for j, r in enumerate(target) if r["token"] != proposals[j]), BLOCK_SIZE)
            consumed = min(accepted + 1, BLOCK_SIZE)
            bonus = policy.sample(logits[-1], len(inputs) - 1) if accepted == BLOCK_SIZE else None
            output = [anchor["token"], *(r["token"] for r in target[:consumed])]
            for j in range(consumed + 1):
                serial_row = policy.sample(self.target.forward(inputs[:n + j])[-1], n + j - 1)
                if serial_row["token"] != output[j]:
                    raise RuntimeError(f"grouped and serial target tokens differ at position {n + j - 1}")
            transactions.append({"anchor": anchor, "draft": draft, "target": target, "bonus": bonus,
                                 "confidence": confidence, "accepted": accepted, "consumed": consumed,
                                 "output": output})
            prefix.extend(output)
        serial = list(prompt)
        for _ in prefix[prefix_size:]:
            serial.append(policy.sample(self.target.forward(serial)[-1], len(serial) - 1)["token"])
        if serial != prefix:
            raise RuntimeError("DSpark transaction stream does not match independent serial decode")
        return {"version": TRACE_VERSION, "block_size": BLOCK_SIZE, "temperature": policy.temperature,
                "seed": policy.seed, "top_k": TOP_K, "vocab_size": self.cfg.vocab_size,
                "prompt": list(prompt), "transactions": transactions, "serial": serial[prefix_size:]}


def main() -> None:
    """Export replay inputs and expected decisions from the converted tiny pair."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True, help="target deepseek4 GGUF")
    parser.add_argument("--draft", required=True, help="Vision-Exp dflash GGUF")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dump", type=Path, help="optional per-step stage arrays")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--tokens", type=int, nargs="+", default=[11, 23, 42, 97])
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    with torch.inference_mode():
        oracle = DeepSeekV4DSparkReference(DeepSeekV4Reference(args.main), args.draft)
        reports = []
        for mode, temperature in (("greedy", 0.0), ("seeded", 1.0)):
            if args.dump:
                (args.dump / mode).mkdir(parents=True, exist_ok=True)

            def capture(step: int, name: str, tensor: torch.Tensor) -> None:
                if args.dump:
                    np.save(args.dump / mode / f"{step:02d}-{name}.npy", tensor.numpy())

            reports.append(oracle.record(args.tokens, args.steps, SamplingPolicy(temperature, args.seed), capture))
    args.out.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
