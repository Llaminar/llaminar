#!/usr/bin/env python3
"""Compare the logits that v2_serving_logit_panel wrote.

usage: serving_logit_panel.py <vocabulary> <reference directory> <directory>...
       serving_logit_panel.py <vocabulary> <reference directory> --compare <candidate directory> <control directory>

The reference may be complete (.f32) or compact (.top); the others are complete. The score is KL(reference || other) in
FP64. --compare decides whether a candidate is further from the reference than its control. Rows of one text depend on each
other, so the unit is the text: the mean KL of its decode rows, candidate minus control, with a bootstrap over the texts. The
candidate passes if the upper end of the 95 % interval is below 20 % of the control's mean. Otherwise it is not settled.
With a compact reference the tokens outside its 1,024 largest count as one, which can only lower the result.
"""
import pathlib
import sys

import numpy as np

LARGEST = 1024


def log_softmax(rows):
    rows = rows - rows.max(axis=1, keepdims=True)
    return rows - np.log(np.exp(rows).sum(axis=1, keepdims=True))


def complete(path, vocabulary):
    return np.fromfile(path, np.float32).reshape(-1, vocabulary).astype(np.float64)


def largest(path):
    """Tokens and log-probabilities of each row, and the log-probability of all other tokens together."""
    row = np.dtype([("token", "<u4", LARGEST), ("logit", "<f4", LARGEST), ("rest", "<f8")])
    rows = np.fromfile(path, row)
    logits = np.concatenate([rows["logit"].astype(np.float64), rows["rest"][:, None]], axis=1)
    return rows["token"].astype(np.int64), log_softmax(logits)


def score(reference, other, vocabulary):
    q = log_softmax(complete(other, vocabulary))
    if reference.suffix == ".f32":
        p = log_softmax(complete(reference, vocabulary))
        best = np.argsort(-p, axis=1, kind="stable")[:, :5]
        kl = (np.exp(p) * (p - q)).sum(axis=1)
    else:
        tokens, p = largest(reference)
        best = tokens[:, :5]
        inside = np.take_along_axis(q, tokens, axis=1)
        mask = np.ones_like(q, bool)
        np.put_along_axis(mask, tokens, False, axis=1)
        rest = np.log(np.where(mask, np.exp(q), 0.0).sum(axis=1))
        q_all = np.concatenate([inside, rest[:, None]], axis=1)
        kl = (np.exp(p) * (p - q_all)).sum(axis=1)
    mine = np.argsort(-q, axis=1, kind="stable")[:, :5]
    overlap = [len(set(a) & set(b)) / 5 for a, b in zip(best, mine)]
    return kl, best[:, 0] == mine[:, 0], overlap


def compare(files, candidate, control, vocabulary):
    means = np.array([[score(file, pathlib.Path(name) / (file.stem + ".f32"), vocabulary)[0][1:].mean() for name in (candidate, control)] for file in files])
    difference = means[:, 0] - means[:, 1]
    for file, (a, b) in zip(files, means):
        print(f"{file.stem:20} candidate {a:.3e}  control {b:.3e}  difference {a - b:+.2e}")
    draws = np.random.default_rng(1).choice(difference, (100000, len(difference))).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    limit = 0.2 * means[:, 1].mean()
    print(f"candidate {means[:, 0].mean():.3e}, control {means[:, 1].mean():.3e}, difference {difference.mean():+.2e}, 95 % interval {low:+.2e} to {high:+.2e} over {len(files)} texts; "
          f"limit {limit:+.2e}: {'passed' if high < limit else 'not settled'}")


def main():
    vocabulary, reference = int(sys.argv[1]), pathlib.Path(sys.argv[2])
    files = sorted(p for p in reference.iterdir() if p.suffix in (".f32", ".top"))
    if not files:
        raise SystemExit(f"{reference} has no logits")
    if sys.argv[3] == "--compare":
        candidate, control = sys.argv[4:]
        return compare(files, candidate, control, vocabulary)
    for name in sys.argv[3:]:
        prompt, decode, first, five = [], [], [], []
        for file in files:
            kl, same, overlap = score(file, pathlib.Path(name) / (file.stem + ".f32"), vocabulary)
            prompt.append(kl[0])
            decode.extend(kl[1:])
            first.extend(same)
            five.extend(overlap)
        print(f"{pathlib.Path(name).name:24} KL after the prompt {np.mean(prompt):.3e}, decode mean {np.mean(decode):.3e}, largest {max(decode):.3e}; "
              f"top-1 {100 * np.mean(first):.1f} %, top-5 {100 * np.mean(five):.1f} %, {len(first)} rows")


if __name__ == "__main__":
    main()
