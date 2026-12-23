# VLC — Verify-Length Control for DFlash block-diffusion speculative decoding

Course project (undergraduate ML, group): a critique of **DFlash** (arXiv 2602.06036, ICML 2026), a
pre-registered test of **VLC (Verify-Length Control)** as the replacement for DFlash's block-size
knob, and a drafter-compression study. Measured on one A100 80 GB with SGLang 0.5.23; the full
report is [`DFlash_report.pdf`](DFlash_report.pdf).

**Verdict, first.** VLC(16, 9) drafts 16 tokens and verifies only 9 columns. It is **not supported**
as an improvement over the paper's own remedy of shrinking the draft block to 8 at the same
9-column window: acceptance ratio 1.018 [0.989, 1.049] on MATH-500, 1.052 [1.016, 1.094] on
MT-Bench, throughput 1.01-1.05x against a pre-registered bar of 1.10x. The cause is mechanical:
acceptance is set by the verify window, and draft width only caps it. What does hold is the load
critique and the window remedy: the shipped 17-column DFlash arm falls to 0.92x plain AR at
concurrency 32, and verifying 9 columns recovers 1.32-1.50x over it with bit-identical outputs.

## The method: VLC

DFlash's drafter is a 16-token block-diffusion model. SGLang 0.5.23 ties one flag to both the
drafter block width and the verify length, so the shipped arm drafts and verifies the same width.
VLC separates the two:

| symbol | meaning |
|---|---|
| `b` | draft width: token slots the drafter fills in one forward pass |
| `k` | verify window: columns the target checks in one pass, `k = submitted drafts + 1`; the extra column is the target's own correction token |
| `tau` | tokens committed per round, `tau = 1` for plain AR |
| `c` | concurrent requests in the serving batch |

`VLC(b, k)` drafts `b` tokens and submits only the first `k - 1` for verification, so the target
runs `k` columns. With `a` the accepted prefix of a block-`b` draft, `tau_k(b) = E[min(a + 1, k)]`.
Nothing is retrained and the rejection rule is exact.

| index | method | b / k | what it is |
|---|---|---|---|
| **DFlash** | published, as shipped | 16 / 17 | wide block, full window; engine arm A0 |
| **VLC** | this project | 16 / 9 | wide block, nine-column window; composed, not directly executable on SGLang 0.5.23 |
| **D8** | control | 8 / 9 | the block-size flag's output, same nine-column window; engine arm A3 |
| **AR** | control floor | 1 / 1 | plain autoregressive decoding of the target; engine arm A5 |

AR is not EAGLE-3: no EAGLE-3 arm ran in this project.

## Results

### DFlash under load

MATH-500, 32 frozen prompts, greedy, 256 new tokens, default kernels, seed 0. `x AR` is tok/s
over the plain-AR arm at the same concurrency (source: `results/aggregate.csv`, report Fig. 1).

| c | DFlash 17 col. tok/s | x AR | 9 col. tok/s | x AR | 9 col. x DFlash |
|---|---|---|---|---|---|
| 1 | 301.4 | 3.39x | 259.1 | 2.92x | 0.86x |
| 4 | 787.9 | 2.26x | 772.7 | 2.22x | 0.98x |
| 8 | 1390.9 | 2.03x | 1327.8 | 1.94x | 0.95x |
| 16 | 1779.5 | 1.34x | 2363.9 | 1.78x | 1.33x |
| 32 | 2245.1 | 0.92x | 3363.7 | 1.37x | 1.50x |

MT-Bench crosses in the same place: DFlash falls from 2.25x AR at `c = 1` to 0.63x at `c = 32`;
nine columns reach 0.92x AR and 1.46x over DFlash. The crossover sits between `c = 8` and
`c = 16` on MATH-500 (about `c = 8` on MT-Bench). The cause is the verify pass: from `c = 1` to
`c = 32` the 17-column round grows 3.29x (15.41 to 50.74 ms) while the 9-column round grows 2.01x
(15.05 to 30.31 ms), and the drafter's share of the round falls from 35.1% to 16.5%.

![DFlash speedup collapses with load](figures/fig7_report_throughput_ar.png)

The pre-registered reproduction check failed: the paper reports 5.1x at `c = 1` on a B200, this
box measures 3.39x (4.08x with deterministic kernels), so arm A0 is the baseline throughout.

### The VLC test

Paired over 32 prompts on identical contexts, 9-column window shared by both arms, only draft
width differs (source: report Table IV, `experiments/standalone/accept_*_sweep.json`).

| benchmark | tau ratio VLC(16, 9) / D8 | 95% CI | prompts better/worse | verdict |
|---|---|---|---|---|
| MATH-500 | 1.018 | [0.989, 1.049] | 20 / 12 | not supported |
| MT-Bench | 1.052 | [1.016, 1.094] | 25 / 7 | acceptance bar met, throughput bar missed |

Both arms pay the same nine-column round cost, so any acceptance edge carries to throughput
one-for-one (predicted 1.013 and 1.051). The bar was 1.05 acceptance and 1.10 throughput.

Across nine draft widths at a **fixed** 9-column window, `tau` spans 4.284 to 4.409 (2.9%, rank
correlation 0.38); widening the **window** 9 to 16 columns at a fixed width of 16 moves `tau` from
4.409 to 5.278 (+19.7%). Draft width is a ceiling on the window, not a quality parameter.

![Acceptance follows the verify window](figures/fig8_report_acceptance_window.png)

Against the shipped arm, VLC's composed throughput at `c = 32` is 1.345x (same acceptance
surface, nine-column round cost). The composition over-predicts by up to 14% under deterministic
kernels, so the defensible range is **1.18-1.41x**, overlapping the measured 1.32-1.50x of the
block-8 setting. VLC never ran end to end: SGLang 0.5.23 rejects a draft width that differs from
the verify length.

### Drafter compression

The drafter is 35.1% / 28.1% / 16.5% of a round at `c = 1 / 8 / 32`. Four-bit weights cost no
acceptance (tau ratio 0.993 [0.959, 1.026]) but no int4 weight-only kernel on this stack beats
bf16 (`_weight_int4pack_mm` runs at 0.89x at batch 1, 0.27x at batch 48), so the speed is not
measurable here. Deleting one of the five layers saves 19-21% of drafter time and costs 16-34% of
acceptance (middle 0.837, last 0.658), giving net throughput 0.680-0.902x: pruning is a net loss
at every concurrency. Details in [`docs/PRUNING.md`](docs/PRUNING.md).

## Layout

```
DFlash_report.pdf          the report: critique, method, pre-registered bars, results
PROPOSAL.md                the original proposal, kept as written before the GPU runs
docs/RESULTS-VLC.md        the headline tables with notation and captions
docs/RESULTS.md            every measured finding F1-F22 from the committed JSON
docs/AGGREGATE.md          aggregate cells for both benchmarks and all concurrency
docs/PRUNING.md            drafter-compression study: acceptance, cost, break-even
docs/EXPLAINER-DFLASH-VLC.md  a walkthrough for a reader new to the method
docs/EXPERIMENTS.md        hypothesis register H1-H12 and pre-registered thresholds
docs/PLAN.md               original plan; superseded where results differ
docs/RELATED.md            page-anchored positioning against related work
docs/SERVING.md, RUNBOOK.md  serving runbook and GPU-host procedure
scripts/figures_report.py  report Figs. 1-2 from committed measurements
scripts/figures.py         concurrency and ablation figures (fig1-fig3)
scripts/figures_accept.py  acceptance-surface figures (fig4, fig6)
scripts/vlc_tokps.py       composed VLC throughput and its interval (fig5)
scripts/vlc.py             acceptance table and paired VLC-vs-D8 contrast
scripts/decide.py          verdict from measured results against the pre-registered bars
scripts/prune_report.py    regenerates every table in docs/PRUNING.md
results/, results_*/       measurement JSON, one file per (arm, concurrency, benchmark, seed)
experiments/standalone/    standalone acceptance harness and artifacts
figures/                   measured figures; fig7 and fig8 are the report figures
tests/                     model algebra, decision rules, grid glue, prompts, analysis
logs/WORKLOG.md            append-only record of what ran, what worked and what failed
```

## Setup

```bash
uv sync
uv run pytest -q
uv run python scripts/figures_report.py    # rebuild the two report figures
uv run python scripts/decide.py --results results --benchmark math500
```

The GPU experiments ran on a rented A100 80 GB with SGLang 0.5.23; SGLang and vLLM are not in
this project's dependencies because they pin their own torch/CUDA builds. The local laptop GPU
cannot host the 8B target.

## What this repo is not

- Not a claim that truncating verification is new. LibraSpec (2608.08721) publishes a
  training-free marginal-gain rule and AdaFlash (2607.19223) truncates before verification. The
  contribution here is the controlled comparison of draft width against verify length at equal
  column count, across concurrency, which the paper and those works do not report.
- Not a positive result for VLC. The pre-registered test fails on MATH-500 and the collapse rule
  classifies VLC and block-width reduction as the same knob on this drafter.
- Not a bit-level reproduction of the paper. Different GPU, prompt subset and output length; no
  cross-paper comparison of absolute tau is made.
- Not a losslessness claim from the default-kernel grid. Default kernels give AR-vs-AR agreement
  of only 27/64 on this stack; equality rests on the batch-invariant kernels, where every arm
  matches AR on 64/64 prompts.
