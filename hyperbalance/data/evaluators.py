from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Optional, Tuple

from hyperbalance.core.sandbox import PythonSandbox


def _extract_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    out = []
    for ch in text[start:]:
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out).strip()
            out.append(ch)
        else:
            out.append(ch)
    return "".join(out).strip()


def _strip_latex_delims(s: str) -> str:
    s = s.strip().strip("*` ")
    for l_del, r_del in (("\\(", "\\)"), ("\\[", "\\]"), ("$$", "$$"), ("$", "$")):
        if s.startswith(l_del) and s.endswith(r_del) and len(s) > len(l_del) + len(r_del):
            s = s[len(l_del) : -len(r_del)].strip()
    return s


def _canonicalize_unicode_and_latex(raw: str) -> str:
    s = _strip_latex_delims(raw)
    boxed = _extract_boxed(s)
    if boxed is not None:
        s = _strip_latex_delims(boxed)

    s = re.sub(r"\\(?:quad|qquad|left|right)\b", "", s)
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = s.replace("\\left", "").replace("\\right", "")

    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = s.replace("×", "*").replace("·", "*").replace("÷", "/")
    s = s.replace("π", "\\pi")

    s = re.sub(r"√\s*\(([^()]+)\)", r"\\sqrt{\1}", s)
    s = re.sub(r"√\s*\{([^{}]+)\}", r"\\sqrt{\1}", s)
    s = re.sub(r"√\s*(\d+(?:\.\d+)?|[a-zA-Z])", r"\\sqrt{\1}", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\$", "").replace("$", "").replace("^{\\circ}", "").replace("^\\circ", "").replace("°", "")

    s = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^{}]*)\}", r"\1", s)

    if not any(ch in s for ch in ("(", ")", "[", "]")):
        s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
        s = re.sub(r"(?<=\d),\s*(?=\d{3}(?!\d))", "", s)
    return s.strip()


def _to_python_math(s: str) -> str:
    s_py = _canonicalize_unicode_and_latex(s)
    s_py = s_py.replace("%", "").strip().rstrip(".!?;:")

    for _ in range(3):
        s_py = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s_py)
        s_py = re.sub(r"\\frac\s*(\d)\s*(\d)", r"((\1)/(\2))", s_py)
        s_py = re.sub(r"\\sqrt\{([^{}]+)\}", r"math.sqrt(\1)", s_py)
        s_py = re.sub(r"\\sqrt\s*(\d)", r"math.sqrt(\1)", s_py)
    s_py = s_py.replace("\\pi", "math.pi").replace("\\cdot", "*").replace("\\times", "*")
    s_py = s_py.replace("^", "**")

    s_py = re.sub(r"(\d)\s*(math\.pi|math\.sqrt|[a-zA-Z]|\()", r"\1*\2", s_py)
    s_py = re.sub(r"(math\.pi|\))\s*(\d|math\.pi|math\.sqrt|[a-zA-Z]|\()", r"\1*\2", s_py)
    return s_py


def _eval_numeric_expr(raw: str) -> Optional[float]:
    s = _canonicalize_unicode_and_latex(raw).replace("%", "").strip().rstrip(".!?;:")
    if not s or any(ch in s for ch in ("[", "]", ";")):
        return None

    s_nocomma = s.replace(",", "")
    try:
        return float(s_nocomma)
    except ValueError:
        pass

    s_py = _to_python_math(raw)
    cleaned = s_py.replace("math.pi", "").replace("math.sqrt", "")
    if re.fullmatch(r"[\d\s\.\+\-\*/\(\)]+", cleaned):
        try:
            val = eval(s_py, {"__builtins__": {}, "math": math}, {})
            if isinstance(val, (int, float)) and math.isfinite(val):
                return float(val)
        except Exception:
            pass

    if re.fullmatch(r"-?\d+\s*/\s*-?\d+", s_nocomma):
        try:
            return float(Fraction(s_nocomma.replace(" ", "")))
        except ZeroDivisionError:
            return None
    return None


def _symbolic_poly_equal(pred: str, gold: str, tol: float = 1e-4) -> bool:
    p_py = _to_python_math(pred)
    g_py = _to_python_math(gold)

    p_vars = set(re.findall(r"\b[a-zA-Z]\b", p_py.replace("math.pi", "").replace("math.sqrt", "")))
    g_vars = set(re.findall(r"\b[a-zA-Z]\b", g_py.replace("math.pi", "").replace("math.sqrt", "")))
    if not p_vars or p_vars != g_vars or len(p_vars) > 2:
        return False
    allowed = re.compile(r"^[\d\s\.\+\-\*/\(\)a-zA-Z]+$")
    if not allowed.match(p_py.replace("math.pi", "").replace("math.sqrt", "")) or not allowed.match(g_py.replace("math.pi", "").replace("math.sqrt", "")):
        return False
    vars_sorted = sorted(p_vars)
    probe_pts = [(2.13, 1.47), (-1.73, 0.83), (0.37, -2.19), (3.11, 2.71), (-0.59, -1.27)]
    try:
        for vals in probe_pts:
            env = {"__builtins__": {}, "math": math}
            for vn, vv in zip(vars_sorted, vals):
                env[vn] = vv
            vp = eval(p_py, env, {})
            vg = eval(g_py, env, {})
            if not (isinstance(vp, (int, float)) and isinstance(vg, (int, float)) and math.isfinite(vp) and math.isfinite(vg)):
                return False
            if not math.isclose(float(vp), float(vg), rel_tol=tol, abs_tol=tol):
                return False
        return True
    except Exception:
        return False


def extract_math_answer(text: str) -> str:
    if not text:
        return ""
    patterns = [
        r"(?:Final Answer|The final answer|The answer)\s*(?:is|:)\s*([^\n]+)",
        r"####\s*([^\n]+)",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            candidate = _strip_latex_delims(matches[-1])
            boxed = _extract_boxed(candidate)
            if boxed is not None:
                return _strip_latex_delims(boxed)
            if not any(tok in candidate for tok in ("[", "]", "\\cot", "\\sin", "\\cos", "\\tan", "\\in", "\\pi", "\\sqrt", "√", "\\frac", "x", "y")):
                num = _eval_numeric_expr(candidate)
                if num is not None:
                    return str(int(num)) if abs(num - round(num)) < 1e-9 else f"{num:.6g}"
            return candidate

    boxed = _extract_boxed(text)
    if boxed is not None:
        return _strip_latex_delims(boxed)

    sb_matches = re.findall(r"\[Sandbox Verified Output\]:\s*([^\n]+)", text)
    if sb_matches:
        num = _eval_numeric_expr(sb_matches[-1])
        if num is not None:
            return str(int(num)) if abs(num - round(num)) < 1e-9 else f"{num:.6g}"

    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        num = _eval_numeric_expr(nums[-1])
        if num is not None:
            return str(int(num)) if abs(num - round(num)) < 1e-9 else f"{num:.6g}"
    return ""


def normalize_math_expr(s: str) -> str:
    s = _canonicalize_unicode_and_latex(s)
    s = re.sub(r"^[a-zA-Z]\s*\\in\s*", "", s)

    s = re.sub(r"\\?(sin|cos|tan|cot|sec|csc|ln|log)\s*\(\s*([a-zA-Z0-9]+)\s*\)", r"\1\2", s, flags=re.IGNORECASE)
    s = re.sub(r"\\(sin|cos|tan|cot|sec|csc|ln|log)\b", r"\1", s, flags=re.IGNORECASE)

    m_opt = re.fullmatch(r"\(\s*([a-eA-E])\s*\)", s)
    if m_opt:
        s = m_opt.group(1)
    s = re.sub(r"\s+", "", s).rstrip(".")
    return s.lower()


def math_answers_equal(pred: str, gold: str, tol: float = 1e-3) -> bool:
    if not pred or not gold:
        return False
    p_norm = normalize_math_expr(pred)
    g_norm = normalize_math_expr(gold)
    if p_norm == g_norm:
        return True
    p_num = _eval_numeric_expr(pred)
    g_num = _eval_numeric_expr(gold)
    if p_num is not None and g_num is not None:
        return math.isclose(p_num, g_num, rel_tol=tol, abs_tol=tol)
    if _symbolic_poly_equal(pred, gold):
        return True
    return False


def extract_mcqa_answer(text: str, valid_choices: str = "ABCDE") -> str:
    if not text:
        return ""
    patterns = [
        rf"(?:Final Answer|The answer|Answer)\s*(?:is|:)\s*\(?([{valid_choices}])\)?\b",
        rf"\\boxed\{{\s*([{valid_choices}])\s*\}}",
        rf"^\s*\(?([{valid_choices}])\)?(?:\.|\)|:|\s|$)",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE | re.MULTILINE)
        if matches:
            return matches[-1].upper()

    tail_matches = re.findall(rf"\b([{valid_choices}])\b", text[-200:])
    if tail_matches:
        return tail_matches[-1].upper()
    return ""


def evaluate_prediction(
    dataset: str,
    prediction_text: str,
    gold_answer: str,
    *,
    test_code: str = "",
    entry_point: str = "",
    prompt: str = "",
    sandbox: Optional[PythonSandbox] = None,
) -> Tuple[bool, str]:
    ds = dataset.lower()
    if ds in {"humaneval", "mbpp", "code"}:
        sb = sandbox or PythonSandbox(timeout_s=5.0)
        res = sb.run_humaneval(prediction_text, test_code=test_code, entry_point=entry_point, prompt=prompt)
        return res.passed, ("PASS" if res.passed else f"FAIL: {res.stderr[:120]}")

    if ds in {"mmlu", "scienceqa"}:
        pred = extract_mcqa_answer(prediction_text, valid_choices="ABCD")
        return pred == gold_answer.strip().upper(), pred

    if ds == "aqua":
        pred = extract_mcqa_answer(prediction_text, valid_choices="ABCDE")
        return pred == gold_answer.strip().upper(), pred

    pred = extract_math_answer(prediction_text)
    return math_answers_equal(pred, gold_answer), pred
