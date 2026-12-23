from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Optional


@dataclass
class SandboxResult:

    passed: bool
    stdout: str = ""
    stderr: str = ""
    return_value: Optional[str] = None
    timed_out: bool = False


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:

        def_blocks = [b.strip() for b in blocks if "def " in b]
        return max(def_blocks, key=len) if def_blocks else max((b.strip() for b in blocks), key=len)
    return text.strip()


def extract_doctest_asserts(prompt: str) -> list[str]:
    lines = [line.strip() for line in prompt.splitlines() if line.strip()]
    asserts: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith(">>>"):
            expr = lines[i][3:].strip()
            if i + 1 < len(lines) and not lines[i + 1].startswith((">>>", '"""', "'''")):
                expected = lines[i + 1].strip()
                if expr and expected and not expected.startswith("#"):
                    asserts.append(f"assert ({expr}) == ({expected})")
                i += 2
                continue
        i += 1
    return asserts


class PythonSandbox:

    def __init__(self, timeout_s: float = 5.0) -> None:
        self.timeout_s = timeout_s

    def _run_script(self, script: str, timeout_s: Optional[float] = None) -> SandboxResult:
        t_lim = self.timeout_s if timeout_s is None else timeout_s
        with tempfile.TemporaryDirectory(prefix="hyperbalance_sandbox_") as tmpdir:
            script_path = os.path.join(tmpdir, "run_eval.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(script)
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
            }
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", script_path],
                    cwd=tmpdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=t_lim,
                )
                return SandboxResult(
                    passed=(proc.returncode == 0),
                    stdout=proc.stdout.strip(),
                    stderr=proc.stderr.strip(),
                    timed_out=False,
                )
            except subprocess.TimeoutExpired:
                return SandboxResult(passed=False, stderr=f"Timed out after {t_lim:.1f}s", timed_out=True)
            except Exception as exc:
                return SandboxResult(passed=False, stderr=str(exc), timed_out=False)

    def run_humaneval(self, solution_text: str, test_code: str, entry_point: str = "", prompt: str = "") -> SandboxResult:
        code = extract_python_code(solution_text)

        if entry_point and f"def {entry_point}" not in code and prompt:
            indented = "\n".join("    " + ln if ln.strip() else "" for ln in code.splitlines())
            code = f"{prompt}\n{indented}\n"

        header = "from typing import *\nimport math, collections, itertools, heapq, bisect, re, functools\n"
        if "test_check()" in test_code or f"check({entry_point})" in test_code:
            script = f"{header}\n{code}\n\n{test_code}\n"
        elif entry_point:
            script = f"{header}\n{code}\n\n{test_code}\n\ncheck({entry_point})\n"
        else:
            script = f"{header}\n{code}\n\n{test_code}\n"
        return self._run_script(script)

    def run_internal_doctests(self, solution_text: str, prompt: str, entry_point: str = "") -> SandboxResult:
        asserts = extract_doctest_asserts(prompt)
        if not asserts:
            return SandboxResult(passed=False, stderr="No internal doctests extracted.")
        code = extract_python_code(solution_text)
        if entry_point and f"def {entry_point}" not in code:
            indented = "\n".join("    " + ln if ln.strip() else "" for ln in code.splitlines())
            code = f"{prompt}\n{indented}\n"
        header = "from typing import *\nimport math, collections, itertools, heapq, bisect, re, functools\n"
        script = f"{header}\n{code}\n\n" + "\n".join(asserts) + "\nprint('INTERNAL_TESTS_PASSED')\n"
        return self._run_script(script, timeout_s=3.0)

    def run_math_program(self, solution_text: str) -> SandboxResult:
        code = extract_python_code(solution_text)
        if not code or ("def " not in code and "answer" not in code and "print(" not in code):
            return SandboxResult(passed=False, stderr="No executable Python snippet.")
        wrapper = (
            "import math, fractions, decimal, itertools\n"
            f"{code}\n"
            "if 'answer' in locals():\n"
            "    print(f'__ANSWER__={answer}')\n"
        )
        res = self._run_script(wrapper, timeout_s=3.0)
        if res.passed:
            m = re.search(r"__ANSWER__=(.+)", res.stdout)
            if m:
                res.return_value = m.group(1).strip()
            elif res.stdout:
                res.return_value = res.stdout.splitlines()[-1].strip()
        return res
