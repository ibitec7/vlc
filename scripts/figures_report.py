"""Two report figures drawn from the committed measurements only.

Usage:
    uv run python scripts/figures_report.py

fig7 reproduces the report's Fig. 1: speedup over plain AR falls with concurrency on MATH-500,
default kernels, for the shipped 17-column arm and the measured 9-column arm.
fig8 reproduces the report's Fig. 2: acceptance at a fixed 9-column window across draft widths
(left) and at a fixed 16-slot draft across verify windows (right), MATH-500, standalone harness.

Nothing is interpolated or projected. Every point is read from `results/` or from
`experiments/standalone/accept_math500_sweep.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
RESULTS = ROOT / "results"
SWEEP = ROOT / "experiments" / "standalone" / "accept_math500_sweep.json"


def _save(fig, stem: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / stem}.png")


def fig7() -> None:
    """Speedup over plain AR vs concurrency, math500, default kernels, seed 0."""
    arms = [("A0", "DFlash, 17 verify columns", "#1f5fa8"),
            ("A1", "9 verify columns (measured arm)", "#7a7a7a")]
    series: dict[str, list[tuple[int, float]]] = {arm: [] for arm, _, _ in arms}
    for arm, _, _ in arms:
        for path in sorted(RESULTS.glob(f"{arm}_math500_c*_s0.json")):
            rec = json.loads(path.read_text())
            series[arm].append((rec["concurrency"], rec["tok_per_s"] / rec["ar_tok_per_s"]))

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for arm, label, colour in arms:
        pts = sorted(series[arm])
        ax.plot([c for c, _ in pts], [r for _, r in pts], marker="o", ms=4.5,
                lw=1.6, color=colour, label=label)
    ax.axhline(1.0, color="black", lw=0.9, ls="--")
    ax.text(1.05, 1.04, "plain AR = 1x", fontsize=8)
    # The two report call-outs: c=1 for 17 columns, c=32 for both arms.
    ax.annotate(f"{dict(series['A0'])[1]:.2f}x", (1, dict(series["A0"])[1]),
                textcoords="offset points", xytext=(6, 4), fontsize=8, color="#1f5fa8")
    ax.annotate(f"{dict(series['A0'])[32]:.2f}x", (32, dict(series["A0"])[32]),
                textcoords="offset points", xytext=(-6, 6), ha="right", fontsize=8,
                color="#1f5fa8")
    ax.annotate(f"{dict(series['A1'])[32]:.2f}x", (32, dict(series["A1"])[32]),
                textcoords="offset points", xytext=(-6, 6), ha="right", fontsize=8,
                color="#555555")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 8, 16, 32])
    ax.set_xticklabels(["1", "4", "8", "16", "32"])
    ax.set_xlabel("concurrent requests c")
    ax.set_ylabel("throughput / plain AR (same concurrency)")
    ax.set_title("DFlash speedup collapses with load (MATH-500, A100, default kernels)",
                 fontsize=9.5)
    ax.grid(True, axis="y", color="0.9", lw=0.6)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    _save(fig, "fig7_report_throughput_ar")


def fig8() -> None:
    """Acceptance follows the verify window, not the draft width."""
    tau = json.loads(SWEEP.read_text())["tau"]
    left = [(b, tau[f"b{b}_k9"]) for b in range(9, 17) if f"b{b}_k9" in tau]
    right = [(k, tau[f"b16_k{k}"]) for k in (5, 8, 9, 10, 12, 16) if f"b16_k{k}" in tau]
    if not left or not right:
        raise SystemExit("sweep artifact is missing cells")

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
    axl.plot([b for b, _ in left], [t for _, t in left], marker="o", ms=4.5,
             lw=1.6, color="#1f5fa8")
    axl.set_xlabel("draft width b (window fixed at 9 columns)")
    axl.set_ylabel("acceptance tau")
    axl.set_title("Window fixed at 9 columns\n2.9% spread over widths 9-16", fontsize=8.8)
    axl.annotate("D8", (9, tau["b9_k9"]), textcoords="offset points", xytext=(-2, -14),
                 ha="center", fontsize=8, color="#555555")
    axl.annotate("VLC", (16, tau["b16_k9"]), textcoords="offset points", xytext=(0, 8),
                 ha="center", fontsize=8, color="#1f5fa8")

    axr.plot([k for k, _ in right], [t for _, t in right], marker="o", ms=4.5,
             lw=1.6, color="#b5651d")
    axr.set_xlabel("verify window k (draft width fixed at 16)")
    axr.set_title("Draft width fixed at 16\n+19.7% from 9 to 16 columns", fontsize=8.8)
    axr.annotate("", xy=(16, tau["b16_k16"]), xytext=(9, tau["b16_k9"]),
                 arrowprops={"arrowstyle": "->", "color": "#b5651d", "lw": 1.0})
    for ax in (axl, axr):
        ax.grid(True, axis="y", color="0.9", lw=0.6)
    fig.suptitle("Acceptance follows the verify window, not the draft width "
                 "(MATH-500, 15,594 rounds)", fontsize=9.5)
    fig.tight_layout()
    _save(fig, "fig8_report_acceptance_window")


if __name__ == "__main__":
    fig7()
    fig8()
