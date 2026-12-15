# When verification pays off: weighted voting vs. Best-of-N for GenRM

CSCI 567 final project (Samuel Sameliak, Greg Sargsyan, Amy Suo, Anna Aldrin).

Paper examined: Singhi et al., *When To Solve, When To Verify: Compute-Optimal Problem Solving and
Generative Verification for LLM Reasoning* (arXiv:2504.01005, code: github.com/nishadsinghi/sc-genrm-scaling).

**Question.** The paper finds that Self-Consistency (SC) beats generative verification (GenRM) at most
compute budgets. GenRM there picks its answer by Best-of-N. We test whether the gap is due to that selection
rule: same solutions, same verifications, answer chosen by weighted voting (sum of verifier scores per answer).

## Layout

| Path | What |
|---|---|
| `report/` | LaTeX report (`report.tex`) and its figures |
| `src/mathgrade.py` | answer extraction and grading (copied from lm_eval 0.4.8, as the authors use; Windows-safe timeout) |
| `src/load_data.py` | parses the authors' released MATH128 generations into `data/processed/<model>_math128.pkl` |
| `src/load_phase2.py` | parses our Phase 2 generations into `data/processed/phase2_math489.pkl` |
| `src/analyze.py` | Part A: reproduction of the paper's figure; Part B: SC vs Best-of-N vs weighted voting on identical draws |
| `src/seed_check.sh`, `src/summarize_seeds.py` | robustness of Part B to the Monte Carlo seed (seeds 0-4) |
| `tests/verify_analyze.py` | checks the three selection rules against exact enumeration on small synthetic problems |
| `experiments/phase2/` | fresh generation on 489 MATH-500 problems with vLLM (runbook: `PHASE2_RUNBOOK.md`) |
| `results/` | figures, `summary.json` per setting, `RESULTS.md` (all numbers) |

Not in the repository (see `.gitignore`): `data/` (released generations, ~GBs), `external/` (a clone of the
authors' repo and the lm_eval wheel, for reference), `experiments/phase2/outputs/*.jsonl` (650 MB of our
generations; available on request), `.venv/`.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Linux/macOS: .venv/bin/pip
```

**Phase 1 (released data, laptop, no GPU).** Download the authors' released generations from Hugging Face
(dataset repos under `sc-genrm-scaling`):
`MATH128_Solutions_Llama-3.1-8B-Instruct`, `MATH128_verifications_GenRM-FT_Llama-3.1-8B-Instruct`,
`MATH128_Solutions_Qwen-2.5-7B-Instruct`, `MATH128_verifications_GenRM-FT_Qwen-2.5-7B-Instruct`.
Extract them so that these folders exist (paths are set in `src/load_data.py`):

```
data/solutions/Llama-3.1-8B-Instruct/{0..127}.yaml
data/verifications/data/problem_<p>/solution_<k>.yaml
data/qwen/solutions/Qwen2.5-7B-Instruct/{0..127}.yaml
data/qwen/verifications/data/problem_<p>/solution_<k>.yaml
```

Then:

```bash
python src/load_data.py --model llama8b      # ~20 min (grading 2M answers)
python src/load_data.py --model qwen7b
python src/analyze.py --model llama8b        # Yes/No text scores (paper's Llama setting)
python src/analyze.py --model qwen7b         # p(Yes) hybrid scores (paper's Qwen setting)
python src/analyze.py --model qwen7b --score text
```

**Phase 2 (fresh problems, one A100 40 GB, ~13 h).** See `experiments/phase2/PHASE2_RUNBOOK.md`
(`run_full.sh`: 128 Llama-3.1-8B-Instruct solutions for each of 489 problems, then 8 verifications with the
authors' `sc-genrm-scaling/llama_3.1_8b_genrm_ft` for each of the first 64). Then on the laptop:

```bash
python src/load_phase2.py
python src/analyze.py --model phase2
```

**Seed robustness.** `bash src/seed_check.sh` then `python src/summarize_seeds.py`.

**Check of the analysis code (no data, no GPU, ~2 min).** `python tests/verify_analyze.py` compares SC,
Best-of-N and weighted voting in `src/analyze.py` with exact enumeration on small synthetic problems. Give it
the path to the authors' `llmonk/evaluate/eval_utils.py` (or keep their repo under `external/`) to also compare
our verdict parsing with theirs.

## Seeds

Generation: vLLM seed 0. Analysis: seed 0 for the reproduction (Part A), seed+1 for the Monte Carlo draws
(Part B, 200 repetitions per configuration), seed+2 for the bootstrap (2,000 resamples over problems).
`seed_check.sh` repeats Part B with seeds 1-4.
