#!/usr/bin/env python3
"""Mechanical signoff gate for Llaminar V2 roofline & certification scorecards.

Prevents roofline drift during model onboarding and topology tuning by enforcing
the anti-drift rules in `.agents/new-model-onboarding/SKILL.md`:
  1. Strict hardware denominator only (bans relaxed software/measured-overhead roofs).
  2. Every admitted (topology, quant) row must clear >= 85% of strict hardware roof
     in BOTH prefill (off, and dyn when present) AND decode M=1 (cold, and hot_prior
     when present), unless an explicit user-approved physical hardware exception with
     profiler evidence is recorded.
  3. Dynamic MTP must achieve >= 1.0x M=1 throughput on BOTH code and prose prompts
     with zero parity diffs (0/N); flat/regressed prose or code MTP is a FAIL.
  4. 2K -> 64K prefill scaling retention must be >= 80%.
  5. Zero punted follow-up blockers for any failing/unclosed bottleneck.
  6. KLD accuracy panel (passed + reset_byte_equal) and 10-stage OpenCode stress
     (protocol=PASS, task=PASS, all phases passed) when required.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

DEFAULT_ROOFLINE_MIN_PCT = 85.0
DEFAULT_SCALING_MIN_PCT = 80.0
ALLOWED_DENOMINATOR_TYPES = {"strict_hardware"}

_FENCED_SCORECARD_RE = re.compile(
    r"```json\s+roofline-scorecard\s*\n(.*?)\n```",
    re.DOTALL,
)


def extract_scorecards_from_markdown(markdown_text: str) -> list[dict[str, Any]]:
    """Extract all fenced `json roofline-scorecard` blocks from a dashboard."""
    blocks = _FENCED_SCORECARD_RE.findall(markdown_text)
    if not blocks:
        raise ValueError(
            "No fenced ```json roofline-scorecard``` block found in markdown file"
        )
    return [json.loads(block) for block in blocks]


def _validate_hardware_exception(
    exc: Any, context: str, errors: list[str]
) -> bool:
    """Return True iff an explicit user-approved physical exception is valid."""
    if not isinstance(exc, dict):
        return False
    approved = exc.get("approved_by_user") is True
    reason = str(exc.get("reason", "")).strip()
    evidence = str(exc.get("profiler_evidence", "")).strip()
    if approved and reason and evidence:
        return True
    errors.append(
        f"{context}: invalid hardware_exception (requires approved_by_user=true, "
        f"non-empty reason, and profiler_evidence; agents cannot self-approve)"
    )
    return False


def _check_roof_metric(
    metric: Any,
    label: str,
    min_pct: float,
    errors: list[str],
    summary_rows: list[str],
) -> float | None:
    if not isinstance(metric, dict):
        errors.append(f"{label}: missing required metric object")
        return None
    measured = metric.get("measured_tps")
    roof = metric.get("strict_hardware_roof_tps")
    if not isinstance(measured, (int, float)) or measured <= 0:
        errors.append(f"{label}: measured_tps must be a positive number")
        return None
    if not isinstance(roof, (int, float)) or roof <= 0:
        errors.append(f"{label}: strict_hardware_roof_tps must be a positive number")
        return None
    pct = 100.0 * float(measured) / float(roof)
    status = "PASS"
    if pct + 1e-9 < min_pct:
        if "hardware_exception" in metric and _validate_hardware_exception(
            metric["hardware_exception"], label, errors
        ):
            status = "EXEMPT"
        else:
            status = "FAIL"
            errors.append(
                f"{label}: {measured:.2f} / {roof:.2f} tok/s = {pct:.1f}% < {min_pct:.1f}% strict hardware roof"
            )
    summary_rows.append(
        f"  [{status:6s}] {label}: {measured:.2f} / {roof:.2f} tok/s ({pct:.1f}%)"
    )
    return float(measured)


def validate_scorecard(
    scorecard: dict[str, Any],
    *,
    min_roofline_pct: float = DEFAULT_ROOFLINE_MIN_PCT,
    min_scaling_pct: float = DEFAULT_SCALING_MIN_PCT,
    require_kld: bool = True,
    require_opencode: bool = True,
) -> tuple[bool, list[str], list[str]]:
    """Validate one roofline scorecard dict.

    Returns (passed, summary_lines, error_lines).
    """
    errors: list[str] = []
    summary: list[str] = []

    if not isinstance(scorecard, dict):
        return False, [], ["scorecard root must be a JSON object"]

    model = str(scorecard.get("model", "")).strip()
    topology = str(scorecard.get("topology", "")).strip()
    if not model:
        errors.append("missing non-empty 'model'")
    if not topology:
        errors.append("missing non-empty 'topology'")

    denom_type = scorecard.get("denominator_type")
    if denom_type not in ALLOWED_DENOMINATOR_TYPES:
        errors.append(
            f"{topology or '<unknown>'}: denominator_type must be 'strict_hardware', "
            f"got {denom_type!r} (relaxed/measured-overhead roofs are forbidden)"
        )

    punted = scorecard.get("punted_blockers", [])
    if not isinstance(punted, list):
        errors.append(f"{topology}: punted_blockers must be a list")
    elif punted:
        errors.append(
            f"{topology}: unresolved punted_blockers present ({len(punted)}): "
            + "; ".join(str(x) for x in punted)
        )

    quants = scorecard.get("quants")
    if not isinstance(quants, list) or not quants:
        errors.append(f"{topology}: 'quants' must be a non-empty list")
        return False, summary, errors

    summary.append(f"Scorecard: model={model} topology={topology} denominator={denom_type}")

    for idx, entry in enumerate(quants):
        if not isinstance(entry, dict):
            errors.append(f"{topology}: quants[{idx}] must be an object")
            continue
        qname = str(entry.get("quant", f"quant[{idx}]")).strip()
        prefix = f"{topology}/{qname}"

        # 1. Prefill (off required; dyn checked if present)
        pf = entry.get("prefill")
        if not isinstance(pf, dict):
            errors.append(f"{prefix}: missing 'prefill' section")
        else:
            _check_roof_metric(
                pf.get("off"), f"{prefix}.prefill.off", min_roofline_pct, errors, summary
            )
            if "dyn" in pf and pf["dyn"] is not None:
                _check_roof_metric(
                    pf["dyn"], f"{prefix}.prefill.dyn", min_roofline_pct, errors, summary
                )

        # 2. Decode M=1 (cold required; hot_prior checked if present)
        dc = entry.get("decode_m1")
        m1_cold_tps: float | None = None
        if not isinstance(dc, dict):
            errors.append(f"{prefix}: missing 'decode_m1' section")
        else:
            m1_cold_tps = _check_roof_metric(
                dc.get("cold"),
                f"{prefix}.decode_m1.cold",
                min_roofline_pct,
                errors,
                summary,
            )
            if "hot_prior" in dc and dc["hot_prior"] is not None:
                _check_roof_metric(
                    dc["hot_prior"],
                    f"{prefix}.decode_m1.hot_prior",
                    min_roofline_pct,
                    errors,
                    summary,
                )

        # 3. Dynamic MTP (when model/quant supports MTP: both code & prose >= M=1, 0 diffs)
        if "dynamic_mtp" in entry and entry["dynamic_mtp"] is not None:
            mtp = entry["dynamic_mtp"]
            if not isinstance(mtp, dict):
                errors.append(f"{prefix}.dynamic_mtp: must be an object")
            else:
                for prompt_kind in ("code", "prose"):
                    pentry = mtp.get(prompt_kind)
                    plabel = f"{prefix}.dynamic_mtp.{prompt_kind}"
                    if not isinstance(pentry, dict):
                        errors.append(f"{plabel}: missing required '{prompt_kind}' MTP entry")
                        continue
                    dyn_tps = pentry.get("measured_tps")
                    ref_m1 = pentry.get("ref_m1_tps", m1_cold_tps)
                    diffs = pentry.get("parity_diffs")
                    if not isinstance(dyn_tps, (int, float)) or dyn_tps <= 0:
                        errors.append(f"{plabel}: measured_tps must be positive")
                        continue
                    if diffs != 0:
                        errors.append(f"{plabel}: parity_diffs must be 0, got {diffs!r}")
                    if not isinstance(ref_m1, (int, float)) or ref_m1 <= 0:
                        errors.append(f"{plabel}: missing positive ref_m1_tps")
                        continue
                    ratio = float(dyn_tps) / float(ref_m1)
                    status = "PASS"
                    if float(dyn_tps) + 1e-9 < float(ref_m1):
                        if "hardware_exception" in pentry and _validate_hardware_exception(
                            pentry["hardware_exception"], plabel, errors
                        ):
                            status = "EXEMPT"
                        else:
                            status = "FAIL"
                            errors.append(
                                f"{plabel}: dynamic MTP regressed below M=1 "
                                f"({dyn_tps:.2f} < {ref_m1:.2f} tok/s, {ratio:.2f}x)"
                            )
                    summary.append(
                        f"  [{status:6s}] {plabel}: {dyn_tps:.2f} vs M=1 {ref_m1:.2f} tok/s "
                        f"({ratio:.2f}x, parity_diffs={diffs})"
                    )

        # 4. 2K -> 64K scaling (if required / present on this quant)
        if "scaling_64k" in entry and entry["scaling_64k"] is not None:
            sc = entry["scaling_64k"]
            if not isinstance(sc, dict):
                errors.append(f"{prefix}.scaling_64k: must be an object")
            else:
                ret = sc.get("prefill_retention_pct")
                if not isinstance(ret, (int, float)):
                    errors.append(f"{prefix}.scaling_64k: missing prefill_retention_pct")
                elif float(ret) + 1e-9 < min_scaling_pct:
                    errors.append(
                        f"{prefix}.scaling_64k: prefill_retention_pct={ret:.1f}% < {min_scaling_pct:.1f}%"
                    )
                else:
                    summary.append(
                        f"  [PASS  ] {prefix}.scaling_64k: prefill_retention={ret:.1f}%"
                    )

        # 5. KLD accuracy panel
        if require_kld or ("kld" in entry and entry["kld"] is not None):
            kld = entry.get("kld")
            if not isinstance(kld, dict):
                if require_kld:
                    errors.append(f"{prefix}.kld: missing required KLD panel receipt")
            else:
                if kld.get("passed") is not True:
                    errors.append(f"{prefix}.kld: passed must be true")
                if kld.get("reset_byte_equal") is not True:
                    errors.append(f"{prefix}.kld: reset_byte_equal must be true")
                if kld.get("passed") is True and kld.get("reset_byte_equal") is True:
                    summary.append(f"  [PASS  ] {prefix}.kld: passed=True reset_byte_equal=True")

    # 6. Topology-level 64K scaling presence check (at least one quant must certify 64K)
    if not any(
        isinstance(e, dict) and isinstance(e.get("scaling_64k"), dict)
        for e in quants
    ):
        errors.append(
            f"{topology}: at least one admitted quant must include 2K->64K scaling_64k"
        )

    # 7. Topology-level 10-stage OpenCode stress signoff
    if require_opencode:
        oc = scorecard.get("opencode")
        if not isinstance(oc, dict):
            errors.append(f"{topology}.opencode: missing required 10-stage OpenCode receipt")
        else:
            proto = oc.get("protocol")
            task = oc.get("task")
            passed_phases = oc.get("phases_passed")
            total_phases = oc.get("phases_total")
            if proto != "PASS":
                errors.append(f"{topology}.opencode: protocol must be 'PASS', got {proto!r}")
            if task != "PASS":
                errors.append(f"{topology}.opencode: task must be 'PASS', got {task!r}")
            if (
                not isinstance(total_phases, int)
                or total_phases <= 0
                or passed_phases != total_phases
            ):
                errors.append(
                    f"{topology}.opencode: phases_passed ({passed_phases!r}) must equal "
                    f"positive phases_total ({total_phases!r})"
                )
            else:
                summary.append(
                    f"  [PASS  ] {topology}.opencode: {passed_phases}/{total_phases} "
                    f"protocol={proto} task={task}"
                )

    return len(errors) == 0, summary, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify strict hardware roofline & onboarding signoff scorecards."
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="JSON scorecard or Markdown dashboard file(s)")
    parser.add_argument(
        "--min-roofline-pct",
        type=float,
        default=DEFAULT_ROOFLINE_MIN_PCT,
        help="Minimum strict hardware roofline percentage (default: 85.0)",
    )
    parser.add_argument(
        "--min-scaling-pct",
        type=float,
        default=DEFAULT_SCALING_MIN_PCT,
        help="Minimum 2K->64K prefill scaling retention percentage (default: 80.0)",
    )
    parser.add_argument(
        "--roofline-only",
        action="store_true",
        help="Check roofline/MTP/scaling gates only (skip KLD/OpenCode requirement during active tuning)",
    )
    args = parser.parse_args(argv)

    all_ok = True
    for path in args.inputs:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".md":
            scorecards = extract_scorecards_from_markdown(text)
        else:
            loaded = json.loads(text)
            scorecards = loaded if isinstance(loaded, list) else [loaded]

        for sc in scorecards:
            ok, summary, errors = validate_scorecard(
                sc,
                min_roofline_pct=args.min_roofline_pct,
                min_scaling_pct=args.min_scaling_pct,
                require_kld=not args.roofline_only,
                require_opencode=not args.roofline_only,
            )
            for line in summary:
                print(line)
            if not ok:
                all_ok = False
                for err in errors:
                    print(f"  [ERROR ] {err}", file=sys.stderr)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
