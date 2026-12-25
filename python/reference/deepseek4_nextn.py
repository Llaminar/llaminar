"""CPU oracle for a DeepSeek-V4 target and its learned NextN layer.

The layer follows ``MTPBlock`` in the V4-Flash ``inference/model.py``: its row p
joins the target's last residual at position p with the embedding of token p+1
and runs one uncompressed V4 block, so its head predicts token p+2. Later
proposals of one transaction continue from the layer's own residual. Every
transaction is recomputed from the complete committed history; no draft state
persists, so the record is independent of any cache or rollback logic.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import torch

from .deepseek4 import DeepSeekV4Config, DeepSeekV4LayerHistory, DeepSeekV4Reference, load_gguf_tensors, rms

SCHEMA = "llaminar.deepseek4.nextn_reference.v1"


class DeepSeekV4NextNReference(DeepSeekV4Reference):
    """Full-history oracle of one learned layer; only the V4 block arithmetic is shared with the target."""

    def __init__(self, target: DeepSeekV4Reference, draft_path: str):
        self._stream, self.target, self.qat = None, target, target.qat
        md, self.w = load_gguf_tensors(draft_path)
        if md.get("general.architecture") != "deepseek4" or md.get("deepseek4.nextn_predict_layers") != 1:
            raise ValueError("NextN oracle requires a deepseek4 drafter with one learned layer")
        self.cfg = c = DeepSeekV4Config.from_metadata(md)
        c.vocab_size = target.cfg.vocab_size
        self.layer = target.cfg.n_layer
        if c.n_layer != self.layer + 1 or c.compress_ratios[self.layer] != 0 or c.n_embd != target.cfg.n_embd:
            raise ValueError("NextN drafter does not continue this target")

    def _rows(self, residual: torch.Tensor, tokens: Sequence[int], history: DeepSeekV4LayerHistory) -> tuple[torch.Tensor, torch.Tensor]:
        """Run consecutive rows after ``history``; return their residuals and next-token logits."""
        c, p = self.cfg, f"blk.{self.layer}.nextn."
        ids = torch.as_tensor(list(tokens), dtype=torch.long)
        e = rms(self.target._t("token_embd.weight")[ids], c.norm_eps, self._t(p + "enorm.weight"))
        h = rms(residual, c.norm_eps, self._t(p + "hnorm.weight"))
        joint = torch.cat([e[:, None, :].expand_as(h), h], -1)
        x = joint @ self._t(p + "eh_proj.weight").T
        none = lambda _name, _value: None
        x = self.block(x, ids, self.layer, none, lambda a: self.attention(a, ids, self.layer, none, history))
        y = rms(self.head_hidden(x), c.norm_eps, self._t(p + "shared_head_norm.weight"))
        return x, y @ self.target._t("output.weight").T

    def propose(self, prefix: Sequence[int], anchor: int, count: int) -> tuple[list[int], torch.Tensor]:
        """Return ``count`` greedy proposals after an already chosen anchor, and their logits."""
        residual = {}

        def tap(name: str, value: torch.Tensor) -> None:
            if name == f"layer{self.layer - 1}_layer_out":
                residual["last"] = value.view(len(prefix), self.cfg.hc_mult, self.cfg.n_embd)

        self.target.forward(prefix, tap)
        history = DeepSeekV4LayerHistory()
        if len(prefix) > 1:
            self._rows(residual["last"][:-1], prefix[1:], history)
        state, token, tokens, logits = residual["last"][-1:], anchor, [], []
        for _ in range(count):
            state, row = self._rows(state, [token], history)
            token = int(row[0].argmax())
            tokens.append(token)
            logits.append(row[0])
        return tokens, torch.stack(logits)

    def record(self, prompt: Sequence[int], outputs: int, depth: int) -> dict:
        """Record greedy transactions and check them against independent serial decode."""
        prefix, steps, stream = list(prompt), [], []
        while len(stream) < outputs:
            anchor = int(self.target.forward(prefix)[-1].argmax())
            proposals, _ = self.propose(prefix, anchor, depth)
            rows = self.target.forward(prefix + [anchor, *proposals])[len(prefix):]
            choice = rows.argmax(-1).tolist()
            accepted = next((i for i, t in enumerate(proposals) if choice[i] != t), depth)
            steps.append({"frontier": len(prefix), "anchor": anchor, "proposals": proposals, "accepted": accepted})
            emitted = [anchor, *proposals[:accepted]]
            prefix += emitted
            stream += emitted
        serial = self.target.greedy(prompt, outputs - 1)
        if serial != stream[:outputs]:
            raise RuntimeError("NextN transactions changed the target's greedy stream")
        return {"schema": SCHEMA, "prompt": list(prompt), "depth": depth, "transactions": steps, "serial": serial}


def main() -> None:
    """Write one JSON record for a target GGUF and its external NextN GGUF."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", required=True, help="target deepseek4 GGUF")
    ap.add_argument("--draft", required=True, help="external NextN GGUF")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--outputs", type=int, default=12)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tokens", type=int, nargs="+", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    with torch.inference_mode():
        oracle = DeepSeekV4NextNReference(DeepSeekV4Reference(a.main), a.draft)
        report = oracle.record(a.tokens, a.outputs, a.depth)
    a.out.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
