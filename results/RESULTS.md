# Fix 1 (weighted voting) — Phase 1 results

Data: the authors' released MATH128 solutions and GenRM-FT verifications for two models. No new
generation. Compute: C = S(1 + 2V), in units of one solution (lambda = 2, as in the paper).

Reproduce:
```
python src/load_data.py --model llama8b      # ~20 min (mostly answer grading)
python src/load_data.py --model qwen7b       # ~6 min
python src/analyze.py --model llama8b        # Yes/No verdict scores, as in the paper
python src/analyze.py --model qwen7b         # probability ("hybrid") scores, as in the paper
python src/analyze.py --model qwen7b --score text   # same Qwen reviews, Yes/No scores
```
Outputs: `results/<run>/fig_A_repro.png`, `fig_B_bon_vs_weighted.png`, `fig_B_envelopes.png`, `summary.json`.

## Sanity checks
| | Llama-3.1-8B | Qwen-2.5-7B |
|---|---|---|
| Review k matches solution k | 100% | 100% |
| Single-solution accuracy | 34.2% | 56.3% |
| Verifier says "Yes" | 56% | 89% (much more lenient) |
| Unreadable verdicts (dropped, as in authors' code) | 8.0% | 11.3% |
| SC pool (authors' config) | 16,384 | 256 |

## A. Reproduction of the paper's figures (authors' protocol): `fig_A_repro.png`
| | SC best | GenRM Best-of-N best | Gain | Paper |
|---|---|---|---|---|
| Llama (Yes/No scores) | 55.8% | 58.9% | +3.1 | +3.8 (Fig. 1b) |
| Qwen (probability scores) | 66.0% | 71.1% | +5.1 | +5.4 (Fig. 9) |

Both reproduce closely.

## B. Same solutions, same reviews, different selection rule: `fig_B_*.png`
Monte Carlo, 200 draws per (problem, S, V), identical draws for all methods; SC uses the same
256-solution pool. 95% bootstrap CIs over problems.

| | Llama | Qwen (prob.) | Qwen (Yes/No) |
|---|---|---|---|
| SC best | 55.4% | 65.6% | 65.6% |
| Best-of-N best | 59.0% | **71.1%** | 63.5% |
| Weighted voting best | **60.7%** | 66.7% | **66.7%** |
| First budget where Best-of-N ≥ SC | ~1056 | ~2080 | never (in 80% of resamples) |
| First budget where weighted ≥ SC | ~160 | ~96 | ~96 |

Weighted minus Best-of-N at the same (S, V), in points [95% CI]:

| (S, V) | Llama | Qwen (prob.) | Qwen (Yes/No) |
|---|---|---|---|
| (8, 1) | +5.3 [4.1, 6.7] | +3.6 [2.2, 5.0] | +4.3 [2.8, 5.8] |
| (32, 1) | +12.6 [10.0, 15.6] | +5.6 [3.2, 8.0] | +6.1 [3.7, 8.5] |
| (256, 1) | +18.1 [13.5, 22.9] | +6.5 [2.7, 10.0] | +6.9 [3.0, 10.6] |
| (64, 8) | +5.1 [2.3, 8.1] | +3.2 [0.5, 6.2] | +5.1 [2.3, 8.0] |
| (256, 32) | +1.2 [−4.2, 6.3] | **−4.7 [−10.9, 0.0]** | +3.1 [−1.0, 7.2] |

## Reading
1. **Weighted voting reaches SC much sooner, on both models.** Its break-even with SC moves from about
   2^10–2^11 to about 2^7 (6–20× less compute). Much of the paper's "verification is expensive" gap
   comes from Best-of-N discarding agreement between solutions.
2. **SC still wins at small budgets on both models** (below roughly C = 100). Fix 1 does not overturn
   the paper's low-budget claim.
3. **New finding: there is a tradeoff at very high budgets.** On Qwen with probability scores,
   Best-of-N with many reviews (V = 32) beats weighted voting (71.1% vs 66.7%). With a lenient verifier,
   weighted voting behaves almost like majority voting and cannot rescue a correct answer that only a few
   solutions found; Best-of-N with precise scores can. So the best rule depends on the budget: weighted
   voting at low and medium budgets, Best-of-N only at the very top.
4. **Not a tie-breaking artifact.** The gain at small V is similar with probability scores and with
   Yes/No scores on the same Qwen reviews (e.g. (32, 1): +5.6 vs +6.1). Probability scores mainly help
   Best-of-N at large V (63.5% → 71.1% best).
5. Weighted voting's best settings use few reviews (V = 1–4) and many solutions, which points the same
   way as the paper's scaling law ("scale solutions faster than verifications"), only more strongly.
6. The authors' repo already contains `compute_weighted_sc`, but their configs leave it off and the
   paper does not report it.

## Caveats
- 128 problems only. Whole-curve bands are wide because the same problems drive every method; the
  paired differences above are the right test.
- The "first budget where GenRM ≥ SC" metric is ours; the paper reads its "8×" off its plots
  differently, so compare curves, not that number directly. For Qwen the weighted-voting break-even CI
  is wide (24–2304) because weighted voting tracks SC closely there.
- GenRM curves stop at S = 256 (verified pool); SC-256 is flat beyond C = 256 by construction.
- Qwen probability scores are still 0 or 1 in 66% of reviews, so ties are reduced, not removed.
- Ties are broken uniformly at random for all methods.
- MATH only; fine-tuned 7–8B verifiers only. Phase 2 (fresh generation on more problems, A100) would
  address sample size.

---

# Phase 2: fresh problems (generated on a Jetstream2 A100, Nov 17–18)

Same pipeline as the paper on **489 MATH-500 problems not in MATH128**: Llama-3.1-8B-Instruct, 128 solutions
per problem; the authors' GenRM-FT verifier, 8 reviews for each of the first 64 solutions (250,368 reviews).
Authors' prompts and sampling settings. Scores = Yes/No text verdicts (paper's Llama setting). 200 Monte Carlo
repetitions per (S, V), 2,000 bootstrap resamples over problems. Folder: `results/phase2/`.
Commands: `python src/load_phase2.py` then `python src/analyze.py --model phase2`.

| Sanity check | Value |
|---|---|
| Solutions with a "Final Answer" line | 90.6% |
| Single-solution accuracy | 33.6% (MATH128: 34.2%) |
| Reviews with a readable verdict | 78.5% |
| Verifier says "Yes" | 57% (MATH128: 56%) |
| Review k matches solution k | 100% |

| | Phase 2 (489 fresh) | Phase 1 Llama (MATH128) |
|---|---|---|
| SC best, same 64-solution pool | 55.5% | — |
| SC best, all 128 solutions | 58.5% | 55.8% (16,384 pool) |
| Best-of-N best (S=64, V=8) | 54.7% | 59.0% |
| **Weighted voting best (S=64, V=8)** | **61.1%** | 60.7% |
| First budget where Best-of-N ≥ SC (same pool) | **never** (in 69% of resamples; else median 544) | ~1056 |
| **First budget where weighted ≥ SC (same pool)** | **~96 [80, 160]** | ~160 [80, 320] |
| Compute to reach SC's best, relative to SC | Best-of-N: never; **weighted: 1.5×** | 16× vs 1.25× |
| Weighted vs SC over all 128 solutions | crosses at ~192; 61.1% vs 58.5% | — |

Weighted − Best-of-N at the same (S, V), percentage points [95% CI]:

| (S, V) | Phase 2 | Phase 1 Llama |
|---|---|---|
| (8, 1) | +5.1 [4.5, 5.7] | +5.3 [4.1, 6.7] |
| (32, 1) | +12.6 [11.0, 14.2] | +12.6 [10.0, 15.6] |
| (64, 1) | +15.1 [13.1, 17.1] | — |
| (64, 8) | +6.4 [4.2, 8.8] | +5.1 [2.3, 8.1] |

**Reading.** On problems the authors never used, the paper's selection rule does not beat SC at any budget we
test (up to C = 1088), while weighted voting overtakes SC at C ≈ 96 and ends 5.6 points above it. The
head-to-head gains at equal (S, V) match Phase 1 almost exactly. Limits: S ≤ 64 and V ≤ 8 (the paper's grid
goes to 256 × 32), one model and one verifier, MATH only.

---

# Seed robustness (Part B, Monte Carlo seeds 0-4)

`bash src/seed_check.sh` then `python src/summarize_seeds.py` (output: `results/seeds/seed_summary.json`).
Best accuracies vary by at most 0.13 points (SD) across seeds. Weighted-voting crossover: Llama MATH128 96-160,
Qwen MATH128 48-160, fresh 489: 96 in every seed. Best-of-N crossover: 1,056 (Llama, every seed), 2,080-4,160
(Qwen), never (fresh 489, every seed).
