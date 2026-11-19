"""Quick sanity check of Phase 2 outputs (runs on the instance or locally).

Usage:  python check_outputs.py [--solutions outputs/solutions.jsonl] [--verifications outputs/verifications.jsonl]
"""

import argparse
import re
from collections import Counter

from common import OUT_DIR, read_jsonl

VERDICT = re.compile(r"(?i)Is the (?:answer|solution) correct(?:\s*\(yes/no\))?\??\**\s*(.+)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solutions", default=str(OUT_DIR / "solutions.jsonl"))
    ap.add_argument("--verifications", default=str(OUT_DIR / "verifications.jsonl"))
    args = ap.parse_args()

    sols = read_jsonl(args.solutions)
    if sols:
        samples = [s for r in sols for s in r["samples"]]
        n_per = Counter(len(r["samples"]) for r in sols)
        has_final = sum("Final Answer: The final answer is" in s for s in samples) / len(samples)
        print(f"solutions: {len(sols)} problems, samples per problem {dict(n_per)}")
        print(f"  with a 'Final Answer: The final answer is' line: {100 * has_final:.1f}%")
        print(f"  mean length: {sum(map(len, samples)) / len(samples):.0f} chars")
        print(f"  example ending: {samples[0][-160:]!r}")
    else:
        print(f"no solutions at {args.solutions}")

    vers = read_jsonl(args.verifications)
    if vers:
        vs = [v for r in vers for v in r["verifications"]]
        texts = [v["verification"] for v in vs]
        verdict = sum(bool(VERDICT.search(t.strip())) for t in texts) / len(texts)
        p_found = sum(v["p(yes)"] != -1 or v["p(no)"] != -1 for v in vs) / len(vs)
        per_problem = Counter(r["id"] for r in vers)
        print(f"verifications: {len(vers)} (problem, solution) pairs over {len(per_problem)} problems, "
              f"{len(vs)} verifications")
        print(f"  with a readable Yes/No verdict: {100 * verdict:.1f}%   with p(yes)/p(no) recorded: {100 * p_found:.1f}%")
        print(f"  mean length: {sum(map(len, texts)) / len(texts):.0f} chars")
        print(f"  example ending: {texts[0][-160:]!r}")
    else:
        print(f"no verifications at {args.verifications}")


if __name__ == "__main__":
    main()
