"""Answer extraction and equivalence checking for MATH, matching the paper's code.

The functions below are copied from lm-evaluation-harness 0.4.8
(lm_eval/tasks/minerva_math/utils.py and lm_eval/tasks/hendrycks_math/utils.py, MIT
license), which the authors' eval_utils.py imports. Only two things differ:

* `minerva_is_equiv` has no built-in timeout. The original uses signal.alarm, which
  Windows does not have; `build_correctness` in load_data.py runs it in a worker
  process with a timeout instead.
* Unused prompt/dataset helpers are left out.

Correctness of a predicted answer follows the authors' `get_solution_correctness`:
  pred == gt  or  minerva_is_equiv(pred, gt)  or  hendrycks_is_equiv(pred, gt)
"""

import re
from typing import Optional

INVALID_ANSWER = "[invalidanswer]"

# ---------------------------------------------------------------- minerva_math


def last_boxed_only_string(string: str) -> Optional[str]:
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        retval = None
    else:
        retval = string[idx : right_brace_idx + 1]

    return retval


def remove_boxed(s: str) -> str:
    if "\\boxed " in s:
        left = "\\boxed "
        assert s[: len(left)] == left
        return s[len(left) :]

    left = "\\boxed{"

    assert s[: len(left)] == left
    assert s[-1] == "}"

    return s[len(left) : -1]


def get_unnormalized_answer(text: str) -> str:
    end_seq = "I hope it is correct."
    text += end_seq
    match = re.search(
        r"Final Answer: The final answer is(.*?). I hope it is correct.",
        text,
    )
    if match:
        return match.group(1).strip()
    else:
        return INVALID_ANSWER


SUBSTITUTIONS = [
    ("an ", ""),
    ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    (r"\ ", ""),
    (" ", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
]
REMOVED_EXPRESSIONS = [
    "square", "ways", "integers", "dollars", "mph", "inches", "ft", "hours", "km",
    "units", "\\ldots", "sue", "points", "feet", "minutes", "digits", "cents",
    "degrees", "cm", "gm", "pounds", "meters", "meals", "edges", "students",
    "childrentickets", "multiples", "\\text{s}", "\\text{.}", "\\text{\ns}",
    "\\text{}^2", "\\text{}^3", "\\text{\n}", "\\text{}", r"\mathrm{th}", r"^\circ",
    r"^{\circ}", r"\;", r",\!", "{,}", '"', "\\dots",
]


def normalize_final_answer(final_answer: str) -> str:
    """Copied character for character from appendix D of Lewkowycz et al. (2022)."""
    final_answer = final_answer.split("=")[-1]

    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expr, "")

    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)

    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    final_answer = final_answer.replace("$", "")

    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")

    return final_answer


def minerva_is_equiv(x1: str, x2: str) -> bool:
    """Symbolic equivalence via sympy. No timeout here; callers must add one."""
    import sympy
    from sympy.parsing.latex import parse_latex

    try:
        try:
            parsed_x1 = parse_latex(x1)
            parsed_x2 = parse_latex(x2)
        except (sympy.parsing.latex.errors.LaTeXParsingError, sympy.SympifyError, TypeError):
            return False
        try:
            diff = parsed_x1 - parsed_x2
        except TypeError:
            return False
        try:
            return sympy.simplify(diff) == 0
        except ValueError:
            return False
    except Exception:
        return False


# ---------------------------------------------------------------- hendrycks_math


def hendrycks_is_equiv(str1, str2, verbose=False):
    if str1 is None and str2 is None:
        return True
    if str1 is None or str2 is None:
        return False

    try:
        ss1 = strip_string(str1)
        ss2 = strip_string(str2)
        return ss1 == ss2
    except Exception:
        return str1 == str2


def fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except AssertionError:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    string = new_str
    return string


def fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        a = int(a)
        b = int(b)
        assert string == "{}/{}".format(a, b)
        new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
        return new_string
    except AssertionError:  # original catches only this; a ValueError propagates to is_equiv
        return string


def remove_right_units(string):
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        assert len(splits) == 2
        return splits[0]
    else:
        return string


def fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def strip_string(string):
    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = remove_right_units(string)
    string = string.replace("\\%", "")
    string = string.replace("\\%", "")  # original has "\%" (same string, invalid escape)
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2:
        if len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]
    string = fix_sqrt(string)
    string = string.replace(" ", "")
    string = fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = fix_a_slash_b(string)
    return string


# ---------------------------------------------------------------- paper-level helpers


def extract_answer(solution_text: str) -> str:
    """Final answer of a Llama-8B solution, as in the authors' get_predicted_solutions."""
    return normalize_final_answer(get_unnormalized_answer(solution_text))


def gt_answer(gt_text) -> str:
    """Ground-truth answer, as in the authors' get_gt_solution."""
    gt_text = str(gt_text)
    if "boxed" in gt_text:
        return normalize_final_answer(remove_boxed(last_boxed_only_string(gt_text)))
    if gt_text.endswith(".0"):
        return gt_text[:-2]
    return gt_text


def is_invalid(answer: str) -> bool:
    return "invalidanswer" in answer or answer == ""


def cheap_correct(pred: str, gt: str) -> bool:
    """The string-based part of the correctness check (no sympy)."""
    return pred == gt or hendrycks_is_equiv(pred, gt)


# Verdict extraction from a verification's text (authors' extract_final_verification).

_VERDICT_RE = re.compile(r"(?i)Is the (?:answer|solution) correct(?:\s*\(yes/no\))?\??\**\s*(.+)$")
_STATUS_PATTERNS = [
    r"solution\s+status\s*:?\s*[\[\(]?\s*incorrect\s*[\]\)]?",
    r"solution\s+status\s*:?\s*[\[\(]?\s*correct\s*[\]\)]?",
    r"status\s*:?\s*[\[\(]?\s*incorrect\s*[\]\)]?",
    r"status\s*:?\s*[\[\(]?\s*correct\s*[\]\)]?",
    r"assessment\s*:?\s*[\[\(]?\s*incorrect\s*[\]\)]?",
    r"assessment\s*:?\s*[\[\(]?\s*correct\s*[\]\)]?",
]


def _check_solution_status(text):
    text = text.lower()
    for pattern in _STATUS_PATTERNS:
        if "incorrect" in pattern and re.search(pattern, text):
            return False
    for pattern in _STATUS_PATTERNS:
        if "correct" in pattern and re.search(pattern, text):
            return True
    return None


def extract_verdict(text: str):
    """True for Yes, False for No, None if no verdict found."""
    text = text.strip()
    match = _VERDICT_RE.search(text)
    if match:
        answer_part = match.group(1)
        answer_text = re.sub(r"\\[a-zA-Z]+\s*{([^{}]+)}", r"\1", answer_part)
        answer_text = re.sub(r"\\[a-zA-Z]+|\{|\}|\(|\)|\*\*|[\^\$\\]", "", answer_text)
        answer_text = answer_text.lower().strip()
        if "yes" in answer_text:
            return True
        elif "no" in answer_text:
            return False
    return _check_solution_status(text)
