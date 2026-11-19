"""Step 1: sample solutions with the solution model (vLLM, offline).

Each output line: {id, prompt, question, gt_answer, samples: [str]*n, model, settings}.
Resumable: problems already in the output file are skipped.

Usage:
  python gen_solutions.py --model meta-llama/Llama-3.1-8B-Instruct --n 128
  python gen_solutions.py --model Qwen/Qwen2.5-0.5B-Instruct --n 4 --limit 3 --out outputs/smoke_solutions.jsonl
"""

import argparse
import time

from vllm import LLM, SamplingParams

from common import OUT_DIR, SOLUTION_SETTINGS, append_jsonl, chunks, read_jsonl, solution_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--problems", default=str(OUT_DIR / "problems.jsonl"))
    ap.add_argument("--out", default=str(OUT_DIR / "solutions.jsonl"))
    ap.add_argument("--n", type=int, default=128, help="solutions per problem")
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems")
    ap.add_argument("--chunk", type=int, default=20, help="problems per vLLM call (= checkpoint size)")
    ap.add_argument("--max-model-len", type=int, default=3072)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    problems = read_jsonl(args.problems)[: args.limit]
    done = {r["id"] for r in read_jsonl(args.out)}
    todo = [p for p in problems if p["id"] not in done]
    print(f"{len(problems)} problems, {len(done)} already done, {len(todo)} to go", flush=True)
    if not todo:
        return

    llm = LLM(model=args.model, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
              seed=args.seed)
    params = SamplingParams(n=args.n, seed=args.seed, **SOLUTION_SETTINGS)
    settings = {**SOLUTION_SETTINGS, "n": args.n, "seed": args.seed, "max_model_len": args.max_model_len}

    t0, n_tok = time.time(), 0
    for batch in chunks(todo, args.chunk):
        prompts = [solution_prompt(p["question"]) for p in batch]
        outs = llm.generate(prompts, params)
        rows, chunk_tok = [], 0
        for p, prompt, o in zip(batch, prompts, outs):
            chunk_tok += sum(len(c.token_ids) for c in o.outputs)
            rows.append({
                "id": p["id"], "prompt": prompt, "question": p["question"], "gt_answer": p["gt_answer"],
                # Stored uncropped: the released solutions keep the trailing "\n\n" that crop_samples
                # would remove, and the verifier sees the solution text, so we match the release.
                "samples": [c.text for c in o.outputs],
                "model": args.model, "settings": settings,
            })
        append_jsonl(args.out, rows)
        n_tok += chunk_tok
        el = time.time() - t0
        print(f"  +{len(batch)} problems; {n_tok / el:.0f} output tok/s; "
              f"{chunk_tok / (len(batch) * args.n):.0f} tok/solution; elapsed {el / 60:.1f} min", flush=True)
    print(f"done: {n_tok} output tokens in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
