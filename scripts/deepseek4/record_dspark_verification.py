#!/usr/bin/env python3
"""Record independent DSpark probability-ratio row decisions and commit boundaries.

This directed fixture is not a real-model acceptance measurement. It freezes
identical proposal support and draws for CPU/CUDA replay, explicitly includes
zero-mass residual slots, and separates emitted corrections from durable KV.
"""

import argparse
import json
import math
from fractions import Fraction as F
from pathlib import Path


VOCAB = 9
ANCHOR = 8
BONUS = 5
PROPOSALS = [1, 2, 3, 4, 6]
EOS = 7


def score(ids, values):
    """Use exact rational arithmetic for the deliberately dyadic probabilities."""
    mass = sum(map(F, values))
    return {i: F(p) / mass for i, p in zip(ids, values, strict=True) if i >= 0}


def verify(row):
    """Independently specify acceptance and select the positive residual interval."""
    target = score(row["target_ids"], row["target_probs"])
    draft = score(row["draft_ids"], row["draft_probs"])
    t = row["proposal"]
    ratio = min(1, target.get(t, 0) / draft[t])
    if F(row["accept_draw"]) < ratio:
        return {"acceptance": float(ratio), "accepted": True, "token": t}
    residual = {i: max(F(0), target[i] - draft.get(i, 0)) for i in row["target_ids"] if i >= 0}
    amount = F(row["residual_draw"]) * sum(residual.values())
    for i, p in residual.items():
        if p > amount:
            return {"acceptance": float(ratio), "accepted": False, "token": i}
        amount -= p
    raise ValueError("impossible residual")


def row(proposal, mode, accept_draw=0.25, residual_draw=0.0):
    """Build mismatched q/p widths with an explicit inactive and zero-residual slot."""
    p = {"accept": [0.125, 0.5, 0.125, 0.25], "reject": [0.125, 0.0, 0.375, 0.5],
         "ratio": [0.125, 0.125, 0.25, 0.5]}[mode]
    operands = {"proposal": proposal, "target_ids": [0, proposal, EOS, 5], "target_probs": p,
                "draft_ids": [proposal, 0, -1], "draft_probs": [0.5, 0.5, 0.0],
                "accept_draw": accept_draw, "residual_draw": residual_draw}
    dense = dict(operands, target_ids=list(range(VOCAB)), target_probs=[dict(zip(operands["target_ids"], p))[t]
                 if t in operands["target_ids"] else 0.0 for t in range(VOCAB)])
    return dict(operands, expected=verify(operands), dense_expected=verify(dense))


def transaction(name, proposals, reject=None, remaining=6, anchor=ANCHOR, carried=False, residual_draw=0.875,
                context_rows=16):
    """Record publication shape through first rejection, EOS, or output limit."""
    rows = [row(t, "reject" if j == reject else "accept", residual_draw=residual_draw)
            if t != EOS else dict(row(1, "accept"), proposal=EOS, target_ids=[0, EOS, 1, 5],
                                  draft_ids=[EOS, 0, -1], expected={"acceptance": 1.0, "accepted": True, "token": EOS},
                                  dense_expected={"acceptance": 1.0, "accepted": True, "token": EOS})
            for j, t in enumerate(proposals)]
    def summarize(decisions):
        out, committed, correction, stop = ([] if carried else [anchor]), 1, -1, anchor == EOS
        for decision in decisions:
            if len(out) == remaining or stop or committed == context_rows:
                break
            out.append(decision["token"])
            stop = decision["token"] == EOS
            if not decision["accepted"]:
                correction = decision["token"]
                break
            committed += 1
        finished = len(out) == remaining or stop or committed == context_rows
        needs_bonus = not finished and correction < 0 and committed == len(rows) + 1
        return dict(output=out, committed=committed, ready=BONUS if needs_bonus else -1, correction=correction,
                    finished=finished)

    # Greedy consumes the ordinary target argmax, not an outcome of a p/q
    # draw. Stable lowest-ID ties match the target sampling contract.
    argmax = [min(score(r["target_ids"], r["target_probs"]).items(), key=lambda x: (-x[1], x[0]))[0]
              for r in rows]
    greedy = [dict(token=token, accepted=token == p) for p, token in zip(proposals, argmax, strict=True)]
    return dict(name=name, anchor=anchor, carried=carried, remaining=remaining, remaining_context=context_rows,
                rows=rows, expected=summarize([r["expected"] for r in rows]),
                target_argmax=argmax, greedy_expected=summarize(greedy))


def threshold(seed, position, purpose):
    """Independent integer counter generator followed by exact dyadic conversion."""
    mask = (1 << 64) - 1
    domain = 0xE7037ED1A0B428DB
    x = ((seed ^ domain) + position * 8 + purpose + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    x ^= x >> 31
    return float(F(x >> 40, 1 << 24))


def seeded_recording(rows):
    """Freeze position-keyed verifier thresholds and rational outcomes independently of the native code."""
    cases = []
    for seed, frontier in [(0, 0), (0x1234FFFFF0A54213, 4095), (0xFFFFFFFFFFFFFFF1, 0x7FFFFFFB)]:
        draws = [[threshold(seed, frontier + j, 1), threshold(seed, frontier + j, 2)] for j in range(len(rows))]
        decisions = [verify(dict(row, accept_draw=draw[0], residual_draw=draw[1]))
                     for row, draw in zip(rows, draws, strict=True)]
        cases.append(dict(seed=seed, frontier=frontier, draws=draws, expected=decisions,
                          boundary_draw=threshold(seed, frontier, 3)))
    return dict(schema="llaminar.deepseek4.dspark.seeded_verifier.v1", cases=cases)


def depth_recording():
    """Freeze exact rational progress/cost decisions for the independent CUDA/CPU selector replay."""
    bands = [(1, 2, 5), (3, 4, 3), (5, 8, 2)]
    costs = [10_000, 11_500, 13_000, 14_500, 16_000, 17_500]
    frontier_limit = 29
    draft_limit = 31
    scenarios = []

    def freeze(name, high, active=1, frontier=14, outputs=20, anchor=ANCHOR, carried=False):
        confidence = [F(15, 16)] * high + [F(1, 16)] * (5 - high)
        cap = next((k for a, b, k in bands if a <= active <= b), bands[-1][2])
        if anchor == EOS or draft_limit - frontier < len(confidence):
            cap = 0
        cap = min(cap, frontier_limit - frontier - 1, outputs - (not carried))
        progress = [F(1)]
        p = F(1)
        for allowed in confidence[:cap]:
            p *= allowed
            progress.append(progress[-1] + p)
        selected = max(range(cap + 1), key=lambda k: (progress[k] / costs[k], -k))
        scenarios.append(dict(name=name, active=active, frontier=frontier, outputs=outputs, anchor=anchor,
                              carried=carried, confidence=[math.log(c / (1 - c)) for c in confidence],
                              expected_adaptive=1 + selected, expected_fixed=cap + 1))

    for k in range(6):
        freeze(f"confidence_depth_{k}", k)
    freeze("inclusive_two", 5, active=2)
    freeze("start_next_band", 5, active=3)
    freeze("inclusive_eight", 5, active=8)
    freeze("final_band_persists", 5, active=11)
    freeze("draft_block_exact_fit_target_tail", 5, frontier=26)
    freeze("draft_block_overflows_despite_fitting_target_comparison", 5, frontier=27)
    freeze("short_response", 5, outputs=2)
    freeze("carried_correction_consumes_input_not_output", 5, outputs=2, carried=True)
    freeze("emitted_anchor_only", 5, outputs=1)
    freeze("anchor_stops", 5, anchor=EOS)
    return dict(schema="llaminar.deepseek4.dspark.depth_selection.v2", bands=bands, costs_ns=costs,
                context=frontier_limit, draft_context=draft_limit, scenarios=scenarios)


def generation_recording(transactions):
    """Freeze exact next-anchor identity separately from emitted response and committed rows."""
    layout = [0, BONUS, ANCHOR, -1]
    masses = [0.0, 0.5, 0.5, 0.0]
    cases = []
    txs = transactions + [transaction("carried_at_zero_depth", [], carried=True),
                           transaction("carried_final_context_row", [], carried=True, context_rows=1)]
    for i, tx in enumerate(txs):
        frontier = 4096 - tx["remaining_context"]
        seed = [0, 0xA125F536FF8A126B, (1 << 64) - 5][i % 3]
        inputs = [tx["anchor"], *(r["proposal"] for r in tx["rows"])]
        target_ids = [r["target_ids"] for r in tx["rows"]] + [layout]
        target_probs = [r["target_probs"] for r in tx["rows"]] + [masses]
        argmax = tx["target_argmax"] + [BONUS]

        def note(expect, greedy, window=False):
            last = expect["committed"] - 1
            tail = expect["output"][-1] if expect["output"] else tx["anchor"]
            paused = (window and len(expect["output"]) == tx["remaining"] and tail != EOS
                      and expect["committed"] < tx["remaining_context"])
            if expect["finished"] and not paused:
                return dict(expect, next="terminal", token=-1, stopped=tail == EOS, paused=False)
            if expect["correction"] >= 0:
                return dict(expect, next="correction", token=expect["correction"], stopped=False, paused=paused)
            if greedy:
                sampled = argmax[last]
            else:
                draw = F(threshold(seed, frontier + last, 3))
                cumulative = F(0)
                for token, p in zip(target_ids[last], target_probs[last]):
                    cumulative += F(p)
                    if draw < cumulative:
                        sampled = token
                        break
                else:
                    raise ValueError("recorded compact law cannot satisfy boundary draw")
            return dict(expect, next="bonus", token=sampled, stopped=False, paused=paused)
        cases.append(dict(name=tx["name"], seed=seed, frontier=frontier, carried=tx["carried"],
                          remaining=tx["remaining"], inputs=inputs,
                          decisions=[r["expected"] for r in tx["rows"]],
                          target_ids=target_ids, target_probs=target_probs, argmax=argmax,
                          stochastic=note(tx["expected"], False), greedy=note(tx["greedy_expected"], True),
                          stochastic_window=note(tx["expected"], False, window=True),
                          greedy_window=note(tx["greedy_expected"], True, window=True)))
    return dict(schema="llaminar.deepseek4.dspark.generation_decision.v2", context=4096, cases=cases)


def cpu_sampler_recording():
    """Record native logits plus independent exact top-k/nucleus and p/q outcomes."""
    top_k, temperature, frontier = 3, 0.8, 23

    def logits_and_law(ordered, top_p):
        # Logits are a deliberately encoded rational weight fixture. The
        # oracle never rounds through exp of the native logits or calls its sampler.
        values = {t: F(1, 128) for t in range(VOCAB)} | ordered
        logits = [temperature * math.log(values[t]) for t in range(VOCAB)]
        ranked = sorted(values, key=lambda t: (-values[t], t))[:top_k]
        total, cdf, keep = sum(values[t] for t in ranked), F(0), []
        for t in ranked:
            keep.append(t)
            cdf += F(values[t]) / total
            if cdf >= F(str(top_p)):
                break
        kept = sum(values[t] for t in keep)
        return logits, keep + [-1] * (top_k - len(keep)), [float(F(values[t]) / kept) for t in keep] + [0.0] * (top_k - len(keep))

    def draw(ids, mass, u):
        amount = F(u) * sum(map(F, mass))
        for token, p in zip(ids, mass, strict=True):
            if F(p) > amount:
                return token
            amount -= F(p)
        raise ValueError("impossible sorted-law draw")

    def make(name, proposals, reject=None, remaining=10, seed=37, top_p=0.7):
        logits, ids, p, qids, q, decisions = [], [], [], [], [], []
        for i, proposal in enumerate([*proposals, None]):
            choices = {5: 8, 4: 4, 0: 2} if proposal is None or i == reject else {proposal: 8, 5: 4, 0: 2}
            lx, pi, pm = logits_and_law(choices, top_p)
            logits.extend(lx); ids.extend(pi); p.extend(pm)
            if proposal is not None:
                di, dm = [proposal, 0], [0.5, 0.5]
                qids.extend(di); q.extend(dm)
                decisions.append(verify(dict(proposal=proposal, target_ids=pi, target_probs=pm, draft_ids=di, draft_probs=dm,
                    accept_draw=threshold(seed, frontier + i, 1), residual_draw=threshold(seed, frontier + i, 2))))
        out, accepted, correction, stopped = [ANCHOR], 1, -1, False
        for decision in decisions:
            if len(out) >= remaining or stopped:
                break
            out.append(decision['token'])
            stopped = decision['token'] == EOS
            if not decision['accepted']:
                correction = decision['token']
                break
            accepted += 1
        terminal = stopped or len(out) >= remaining
        next_kind = 'terminal' if terminal else 'correction' if correction >= 0 else 'bonus'
        r = (accepted - 1) * top_k
        token = -1 if terminal else correction if correction >= 0 else draw(ids[r:r + top_k], p[r:r + top_k],
            threshold(seed, frontier + accepted - 1, 3))
        first = draw(ids[:top_k], p[:top_k], threshold(seed ^ 0xE7037ED1A0B428DB, frontier, 0))
        return dict(name=name, seed=seed, frontier=frontier, top_k=top_k, top_p=top_p, temperature=temperature, remaining=remaining,
                    inputs=[ANCHOR, *proposals], logits=logits, target_ids=ids, target_probs=p, draft_ids=qids, draft_probs=q,
                    decisions=decisions, first=first, expected=dict(committed=accepted, correction=correction, output=out,
                    next=next_kind, token=token, stopped=stopped))

    return dict(schema='llaminar.deepseek4.dspark.cpu_target_sampler.v1', cases=[
        make('accepted_with_next_bonus', [1, 2, 3]), make('only_anchor_fits', [], remaining=1),
        make('reject_second_with_independent_residual', [1, 2, 3], reject=1, top_p=0.94),
        make('accepted_proposal_eos', [EOS, 1]), make('anchor_only_bonus', []),
    ])


def main():
    """Emit independent ratio decisions, publication boundaries and depth selections."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    transactions = [transaction("full_acceptance", PROPOSALS, remaining=20)]
    transactions.extend(transaction(f"rejection_{j}", PROPOSALS, reject=j) for j in range(len(PROPOSALS)))
    transactions.extend([transaction("proposal_eos", [1, EOS, 3]), transaction("anchor_eos", PROPOSALS, anchor=EOS),
                         transaction("budget_mid_block", PROPOSALS, remaining=3),
                         transaction("depth_two", PROPOSALS[:2], remaining=20),
                         transaction("zero_depth", [], remaining=20),
                         transaction("only_anchor_fits", PROPOSALS, remaining=1),
                         transaction("carried_correction", PROPOSALS, remaining=2, carried=True),
                         transaction("correction_eos", PROPOSALS, reject=1, residual_draw=0.0, remaining=3),
                         transaction("single_row_window", [], remaining=1),
                         transaction("context_and_window_end", [], remaining=1, context_rows=1),
                         transaction("context_anchor_only", [], remaining=6, context_rows=1),
                         transaction("context_exact_fill", PROPOSALS, remaining=20, context_rows=6),
                         transaction("context_room_for_correction", PROPOSALS, reject=4, remaining=20, context_rows=6)])
    rows = [row(3, "ratio", accept_draw=0.125), row(3, "ratio", accept_draw=0.25),
            row(3, "ratio", accept_draw=0.875, residual_draw=0.875), row(4, "reject"), row(2, "reject", accept_draw=0.0)]
    payload = {"schema": "llaminar.deepseek4.dspark.verification.v1", "vocab": VOCAB, "eos": EOS,
               "bonus_ids": [0, BONUS, ANCHOR], "bonus_probs": [0.0, 0.5, 0.5], "bonus_draw": 0.125,
               "rows": rows, "transactions": transactions,
               "depth_selection": depth_recording(), "seeded_verifier": seeded_recording(rows),
               "generation_decision": generation_recording(transactions), "cpu_sampler": cpu_sampler_recording()}
    args.out.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
