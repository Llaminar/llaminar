# DeepSeek-V4 frozen-history paired panel: retained scored receipts

Scored metrics of nine real candidate builds, used by
`tests/v2/unit/scripts/test_deepseek4_frozen_panel.py` to replay their paired
gate verdicts byte for byte.

- `control.json`: the control arm (`f924bd935`) per topology, shared by all
  nine receipts, and the SHA-256 of the policy that produced the verdicts.
- `b2-*.json`: one candidate arm per file, with the SHA-256 of both original
  score receipts and of the original printed verdict.

The files hold row coordinates, complete-vocabulary metrics and prompt-balanced
means only. They contain no logits, prompt token IDs, weights or host paths.
They are measured evidence: do not edit or regenerate them by hand. Provenance:
`docs/v2/projects/2026-12/DEEPSEEK_V4_FROZEN_PANEL_PROVENANCE.md`.
