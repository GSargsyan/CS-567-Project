# Phase 2 runbook — fresh generation for the Fix 1 experiment

What it does: regenerates the paper's Llama-3.1-8B + GenRM-FT setup on **489 fresh MATH problems**
(MATH-500 minus the 11 that are in the paper's MATH128), with 128 solutions per problem and 8 verifications
for each of the first 64 solutions. Prompts and sampling settings are the authors'. Our prompts were checked
to be character-identical to the prompts in their released files.

All commands run in Ubuntu (WSL) from the project folder:
```bash
wsl ~ -u root
cd /mnt/c/Users/gsarg/Documents/MLProject/csci567-solve-verify
```
Always name the instance (`solve-verify`). Other teams' machines are visible on the shared allocation.

## Costs (credits = SU)
| flavor | GPU | SU/hour | use |
|---|---|---|---|
| a100-10 | 10 GB slice | 16 | smoke test with a tiny model (no hosts free in Nov) |
| a100-20 | 20 GB slice | 32 | smoke test done here; too slow for the real run (318 tok/s) |
| a100 | 40 GB | 64 | timing run + full run |

Estimate for the full run: ~2 h solutions + ~20 h verifications on a100, about 1,500 SU. The timing run
(LIMIT=20) gives the real number before committing.

## 0. One-time (per person)
- Accept the Llama 3.1 license on Hugging Face (meta-llama/Llama-3.1-8B-Instruct) with your account. (Done for Greg.)
- Hugging Face read token: kept in Ubuntu at `/root/.hf_token` (chmod 600, outside the project, never uploaded).
  After the instance exists, log it in from the Ubuntu window (not PowerShell):
  `js2 ssh solve-verify "source /workspace/env.sh && hf auth login --token $(cat /root/.hf_token)"`

## 1. Smoke test (a100-10, ~20 min, ~6 SU)
```bash
js2 launch solve-verify a100-10          # creates the VM and a volume solve-verify-vol at /workspace
js2 setup solve-verify                   # vLLM venv on /workspace (~4 min)
js2 push-code solve-verify               # experiments/ -> /workspace/MLProject
js2 ssh solve-verify "bash /workspace/MLProject/phase2/run_smoke.sh"
js2 pull-results solve-verify
js2 stop solve-verify                    # SHELVE: stops billing
```

## 2. Timing run (a100, ~1 h, ~64 SU)
**No volume (Nov 2026):** the class volume quota is full (990/1000 GB), so everything lives on the
instance's root disk. Pull results before any `js2 kill`; a killed instance loses its disk.
`run_full.sh` deletes the Llama cache before the verifier download if free space is under 40 GB.
Full A100 hosts are often all taken ("No valid host was found"); retry later.
```bash
js2 launch solve-verify a100
js2 ssh solve-verify "sudo mkdir -p /workspace && sudo chown ubuntu:ubuntu /workspace"
js2 setup solve-verify                   # vLLM venv on /workspace (~4 min)
js2 push-code solve-verify
# HF login (step 0), then:
js2 ssh solve-verify "cd /workspace/MLProject/phase2 && tmux new -d -s phase2 'LIMIT=20 bash run_full.sh 2>&1 | tee outputs/run.log'"
```
Read the tok/s and ETA lines in `outputs/log_*.log`, then size the full run.

## 3. Full run (a100, ~20–25 h)
```bash
js2 ssh solve-verify "cd /workspace/MLProject/phase2 && tmux new -d -s phase2 'bash run_full.sh 2>&1 | tee -a outputs/run.log'"
js2 ssh solve-verify "tail -3 /workspace/MLProject/phase2/outputs/log_verifications.log"   # progress
```
Resumable: if it stops, run the same command again. Finished work is skipped.

## 4. Results back, machine off
```bash
js2 pull-results solve-verify            # outputs/*.jsonl and logs -> experiments/phase2/outputs/
js2 stop solve-verify
```
Then on the laptop: `python src/load_phase2.py` and `python src/analyze.py --model phase2`.

## Rules
- Shelve (`js2 stop`) whenever nothing is running. A forgotten full A100 burns 64 SU/hour.
- Never touch instances you did not launch.
- Outputs are `.jsonl`/`.log` on purpose: `pull-results` skips code-like files (.py .sh .md .txt .yaml ...).
