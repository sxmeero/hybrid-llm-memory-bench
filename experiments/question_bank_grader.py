"""Deterministic grader for ``local_question_bank.py``.

No LLM judge, no expected answers in prompts. Checkers are applied to the model's
generation after the run; code tasks are AST-filtered and executed in an isolated
subprocess with a short timeout.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def strip_code_fence(text: str) -> str:
    text = str(text or "").strip()
    match = re.search(r"```(?:python|py|json)?\s*\n?(.*?)```", text, flags=re.S | re.I)
    if match:
        return match.group(1).strip()
    return text.strip("`").strip()


def normalize_text(text: str) -> str:
    cleaned = strip_code_fence(text)
    cleaned = (
        cleaned.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.strip(" \t\r\n.,!?;:\"'`*")
    return cleaned.lower()


def _num_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))
    return False


def _json_equal(got: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        if not isinstance(got, dict) or set(got.keys()) != set(expected.keys()):
            return False
        return all(_json_equal(got[k], expected[k]) for k in expected)
    if isinstance(expected, list):
        if not isinstance(got, list) or len(got) != len(expected):
            return False
        return all(_json_equal(a, b) for a, b in zip(got, expected))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return _num_equal(got, expected)
    return got == expected


_UNSAFE_CALLS = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "help",
    "exit",
    "quit",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
}


def _validate_python_code(code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax error: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            return False, f"disallowed statement: {type(node).__name__}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"disallowed attribute: {node.attr}"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return False, f"disallowed name: {node.id}"
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("__"):
            return False, "disallowed dunder string"
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _UNSAFE_CALLS:
                return False, f"disallowed call: {node.func.id}"
    return True, ""


_RUNNER_SOURCE = r'''
import contextlib
import io
import json
import sys
from pathlib import Path

SAFE = {
    "len": len, "range": range, "enumerate": enumerate, "zip": zip, "sum": sum,
    "min": min, "max": max, "abs": abs, "int": int, "float": float, "str": str,
    "bool": bool, "list": list, "tuple": tuple, "dict": dict, "set": set,
    "frozenset": frozenset, "sorted": sorted, "reversed": reversed, "any": any,
    "all": all, "isinstance": isinstance, "ord": ord, "chr": chr, "round": round,
    "pow": pow, "divmod": divmod, "map": map, "filter": filter, "slice": slice,
    "ValueError": ValueError, "TypeError": TypeError, "KeyError": KeyError,
    "IndexError": IndexError, "ZeroDivisionError": ZeroDivisionError,
    "True": True, "False": False, "None": None,
}

def main():
    code_path = Path(sys.argv[1])
    tests_path = Path(sys.argv[2])
    entry = sys.argv[3]
    code = code_path.read_text(encoding="utf-8")
    ns = {"__builtins__": SAFE}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code, "model_code.py", "exec"), ns)
        fn = ns[entry]
    except Exception as exc:
        print(json.dumps({"error": f"load: {type(exc).__name__}: {exc}"}))
        return
    tests = json.loads(tests_path.read_text(encoding="utf-8"))
    results = []
    for test in tests:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                got = fn(*test["args"])
            ok = got == test["expected"]
            results.append({"ok": bool(ok), "got": repr(got)[:160]})
        except Exception as exc:
            results.append({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    print(json.dumps({"results": results}))

if __name__ == "__main__":
    main()
'''


def check_python_tests(text: str, checker: dict[str, Any]) -> tuple[bool, str]:
    code = strip_code_fence(text)
    ok, reason = _validate_python_code(code)
    if not ok:
        return False, reason
    entry = str(checker["entry"])
    tests = checker.get("tests") or []
    if not tests:
        return False, "no hidden tests"
    with tempfile.TemporaryDirectory(prefix="qb_code_") as tmp:
        tmp_path = Path(tmp)
        code_path = tmp_path / "model_code.py"
        tests_path = tmp_path / "tests.json"
        runner_path = tmp_path / "runner.py"
        code_path.write_text(code, encoding="utf-8")
        tests_path.write_text(json.dumps(tests), encoding="utf-8")
        runner_path.write_text(_RUNNER_SOURCE, encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_path), str(code_path), str(tests_path), entry],
                cwd=tmp_path,
                env=env,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if proc.returncode != 0:
            return False, f"runner exit {proc.returncode}: {proc.stderr[:120]}"
        try:
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception as exc:
            return False, f"bad runner output: {exc}"
        if "error" in payload:
            return False, str(payload["error"])
        results = payload.get("results") or []
        passed = sum(1 for r in results if r.get("ok"))
        if passed == len(results) and len(results) == len(tests):
            return True, f"tests {passed}/{len(results)}"
        failures = [r for r in results if not r.get("ok")]
        return False, f"tests {passed}/{len(results)}; first={failures[:1]}"


def check_answer(checker: dict[str, Any], text: str) -> tuple[bool, str]:
    kind = checker.get("type")
    if kind == "exact_normalized":
        norm = normalize_text(text)
        ok = any(norm == normalize_text(v) for v in checker.get("values", []))
        return ok, f"normalized={norm!r}"
    if kind == "contains_all":
        hay = text if checker.get("case_sensitive") else text.lower()
        vals = [str(v) if checker.get("case_sensitive") else str(v).lower() for v in checker.get("values", [])]
        ok = all(v in hay for v in vals)
        return ok, f"missing={[v for v in vals if v not in hay]}"
    if kind == "contains_any":
        hay = text if checker.get("case_sensitive") else text.lower()
        vals = [str(v) if checker.get("case_sensitive") else str(v).lower() for v in checker.get("values", [])]
        ok = any(v in hay for v in vals)
        return ok, f"matched={[v for v in vals if v in hay]}"
    if kind == "regex":
        ok = bool(re.search(str(checker["pattern"]), text))
        return ok, f"pattern={checker['pattern']}"
    if kind == "python_tests":
        return check_python_tests(text, checker)
    if kind == "bullets_colors":
        lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
        count = int(checker.get("count", 3))
        if len(lines) != count:
            return False, f"lines={len(lines)} expected={count}"
        colors = [str(c).lower() for c in checker.get("colors", [])]
        for line in lines:
            if not line.startswith("- "):
                return False, f"not bullet: {line[:40]!r}"
            body = line[2:].strip().lower()
            if not any(c in body for c in colors):
                return False, f"no allowed color: {line[:60]!r}"
        return True, f"bullets={len(lines)}"
    if kind == "ends_with":
        clean = re.sub(r"\s+", " ", text.strip()).lower().rstrip(".!")
        value = str(checker["value"]).lower()
        require = str(checker.get("require_word", "")).lower()
        ok = clean.endswith(value) and (not require or require in clean)
        return ok, f"clean={clean[-80:]!r}"
    if kind == "contains_all_ending_period":
        stripped = text.strip()
        hay = stripped if checker.get("case_sensitive") else stripped.lower()
        vals = [str(v) if checker.get("case_sensitive") else str(v).lower() for v in checker.get("values", [])]
        ok = stripped.endswith(".") and all(v in hay for v in vals)
        return ok, f"period={stripped.endswith('.')} missing={[v for v in vals if v not in hay]}"
    if kind == "json_exact":
        cleaned = strip_code_fence(text)
        try:
            got = json.loads(cleaned)
        except Exception as exc:
            return False, f"json error: {exc}"
        ok = _json_equal(got, checker["expected"])
        return ok, f"json={str(got)[:160]}"
    if kind == "word_count_and_keywords":
        words = [w for w in text.strip().split() if any(ch.isalnum() for ch in w)]
        expected_words = int(checker["words"])
        lower = text.lower()
        keywords = [str(k).lower() for k in checker.get("keywords", [])]
        matched = [k for k in keywords if k in lower]
        ok = len(words) == expected_words and len(matched) >= int(checker.get("min_keywords", 0))
        return ok, f"words={len(words)}/{expected_words} keywords={matched}"
    raise ValueError(f"unknown checker type: {kind}")


def grade_item(item: dict[str, Any], text: str) -> dict[str, Any]:
    try:
        ok, detail = check_answer(item["checker"], text)
    except Exception as exc:
        ok, detail = False, f"grader error: {type(exc).__name__}: {exc}"
    return {"passed": bool(ok), "detail": detail}
