#!/usr/bin/env python3
"""Compare the engine with the Python reference on fixed token sequences of one GGUF file.

usage: frozen_history_panel.py reference MODEL.gguf HISTORIES.json DIRECTORY DRAWS
       frozen_history_panel.py score HISTORIES.json DIRECTORY OBSERVATION

Stored state is rounded coarsely, so runs that differ in the last bit of one product end with visibly different logits. One
reference run therefore says little. `reference` writes DRAWS runs for each of two references, as <case>.<reference>.<draw>.f32:
the logits behind the prompt and behind each decoded token. Draw 0 is the plain computation. The others multiply every layer
input by 1 + 1e-7 * normal, which is about the rounding error of one FP32 matrix product.

  fp32  the official arithmetic
  q8    the same, but the routed experts round their activations as the engine does for quantized experts

`score` compares the distance of the engine from all draws with the distance of each draw from the others. A distance is the
KL divergence KL(draw || run), averaged over the rows and draws. OBSERVATION is the output directory of
llaminar_model_kld_canary for the same HISTORIES.json. A distance inside the spread does not prove a stage correct.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts/ci")]
import numpy as np

NOISE = 1e-7
REFERENCES = ("fp32", "q8")


class LayerCache:
    """Decoded weights of the current layer, so all runs read them once."""

    def __init__(self, source):
        self.source, self.kept = source, {}

    def rows(self, name, rows=None, expert=None):
        if rows is not None:
            return self.source.rows(name, rows)
        if (name, expert) not in self.kept:
            self.kept[name, expert] = self.source.rows(name, None, expert)
        return self.kept[name, expert]


def reference(model, histories, directory, draws):
    import torch
    from reference.deepseek41 import DeepSeekV41Config, DeepSeekV41Reference, GGUFShards, quant_expert_q8
    source = GGUFShards(model)
    weights, config = LayerCache(source), DeepSeekV41Config.from_metadata(source.metadata)
    decoders = {"fp32": DeepSeekV41Reference(config, weights), "q8": DeepSeekV41Reference(config, weights, expert_activation=quant_expert_q8)}
    directory.mkdir(parents=True)
    for case in histories["cases"]:
        prompt, tokens = len(case["prompt_ids"]), case["prompt_ids"] + case["continuation_ids"][:-1]
        states = {(name, draw): decoders[name].start(tokens) for name in REFERENCES for draw in range(draws)}
        random = {run: torch.Generator().manual_seed(2 * run[1] + REFERENCES.index(run[0])) for run in states}
        for layer in range(config.n_layer):
            for run, state in states.items():
                h = state["h"]
                if run[1]:
                    h = h * (1 + NOISE * torch.randn(h.shape, generator=random[run]))
                states[run] = decoders[run[0]].step({**state, "h": h}, layer, len(h))
            weights.kept.clear()
            print(case["id"], "layer", layer, flush=True)
        for (name, draw), state in states.items():
            decoders[name].finish(state)[prompt - 1:len(tokens)].numpy().tofile(directory / f"{case['id']}.{name}.{draw}.f32")


def score(histories, directory, observation):
    from full_vocabulary_metrics import _log_probabilities
    print("| Case | Reference | Engine: KL | Draws: KL min / median / max | Draws at or above | Rows above every draw | Top-1 equal | Largest logit difference |\n"
          "|---|---|---:|---:|---:|---:|---:|---:|")
    for case in histories["cases"]:
        def read(path):
            return np.fromfile(path, np.float32).reshape(case["decode_rows"] + 1, histories["vocabulary"]).astype(np.float64)
        def logs(rows):
            return np.stack([_log_probabilities(row) for row in rows])
        engine = read(observation / f"{case['id']}.f32")
        for name in REFERENCES:
            first = read(directory / f"{case['id']}.{name}.0.f32")
            draws = [logs(read(path)) for path in sorted(directory.glob(f"{case['id']}.{name}.*.f32"))]
            def distance(run, others):
                return np.mean([(np.exp(p) * (p - run)).sum(1) for p in others], axis=0)
            spread = np.stack([distance(run, [other for other in draws if other is not run]) for run in draws])
            mine, means = distance(logs(engine), draws), spread.mean(1)
            print(f"| {case['id']}, {len(case['prompt_ids'])} tokens | {name} | {mine.mean():.2e} | {means.min():.2e} / {np.median(means):.2e} / {means.max():.2e} | "
                  f"{(means >= mine.mean()).sum()}/{len(draws)} | {(mine > spread.max(0)).sum()}/{len(mine)} | {(first.argmax(1) == engine.argmax(1)).sum()}/{len(mine)} | "
                  f"{np.abs(first - engine).max():.3f} |")


def main():
    if len(sys.argv) == 6 and sys.argv[1] == "reference" and int(sys.argv[5]) > 2:
        reference(sys.argv[2], json.loads(Path(sys.argv[3]).read_text()), Path(sys.argv[4]), int(sys.argv[5]))
    elif len(sys.argv) == 5 and sys.argv[1] == "score":
        score(json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
