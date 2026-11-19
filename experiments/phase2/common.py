"""Shared helpers for Phase 2 generation (runs on the Jetstream2 instance).

Prompts and sampling settings follow the authors' code (github.com/nishadsinghi/sc-genrm-scaling,
Apache-2.0). The two prompt files in prompts/ are copied verbatim from that repo:
  prompts/math_cot_4shot.txt          = llmonk/generate/prompts.py: MATH_COT_PROMPT
  prompts/genrm_ft_verification.txt   = llmonk/verify/prompts/llama3.1_8b_instruct/finetuned.txt

Outputs are .jsonl because `js2 pull-results` copies everything except code-like files (.py, .yaml, ...).
"""

import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"

MATH_COT_PROMPT = (HERE / "prompts" / "math_cot_4shot.txt").read_text(encoding="utf-8")
VERIFICATION_TEMPLATE = (HERE / "prompts" / "genrm_ft_verification.txt").read_text(encoding="utf-8")

# Paper settings (Section 4 and the authors' README / configs).
SOLUTION_SETTINGS = dict(temperature=0.7, top_p=0.95, max_tokens=1024, stop=["Problem:"])
VERIFICATION_SETTINGS = dict(temperature=0.7, top_p=0.95, max_tokens=2048, logprobs=1)


def solution_prompt(question: str) -> str:
    """Authors' run_inference for Llama with the 4-shot prompt (apply_chat_template=False)."""
    return MATH_COT_PROMPT + f"\n\nProblem:\n{question}\n\nSolution:"


def crop_sample(sample: str) -> str:
    """Authors' crop_samples: cut everything after 'I hope it is correct.'"""
    if "I hope it is correct." in sample:
        return sample.split("I hope it is correct.")[0] + "I hope it is correct."
    return sample


def verification_prompt(tokenizer, question: str, solution: str) -> str:
    """Authors' prepare_prompt with the GenRM-FT template, wrapped in the chat template."""
    prompt = VERIFICATION_TEMPLATE.format(question, solution)
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def extract_p_yes(logprobs, tokenizer):
    """Authors' extract_P_yes on vLLM per-position logprob dicts. Returns (p_yes, p_no), -1 if absent."""
    if not logprobs:
        return -1.0, -1.0

    def at(pos):
        p_yes, p_no = -1.0, -1.0
        try:
            entry = logprobs[pos]
        except IndexError:
            return p_yes, p_no
        for tok_id, lp in entry.items():
            text = tokenizer.decode(int(tok_id))
            val = lp.logprob if hasattr(lp, "logprob") else float(lp)
            if text in (" Yes", "Yes"):
                p_yes = math.exp(val)
            if text in (" No", "No"):
                p_no = math.exp(val)
        return p_yes, p_no

    p = at(0)
    if p != (-1.0, -1.0):
        return p
    p = at(-2)
    if p == (-1.0, -1.0):
        p = at(-3)
    return p


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i : i + n]
