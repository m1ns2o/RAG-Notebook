from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ..config import get_settings
from ..models import PythonCheckResult


ALLOWED_MODULES = {
    "math",
    "cmath",
    "fractions",
    "decimal",
    "ipaddress",
    "itertools",
    "collections",
    "heapq",
    "bisect",
    "statistics",
    "re",
    "struct",
    "functools",
    "operator",
    "string",
    "json",
    "datetime",
    "random",
    "copy",
    "enum",
    "dataclasses",
    "typing",
    "array",
    "queue",
}

BLOCKED_CALLS = {
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "memoryview",
}

BLOCKED_ATTRS = {
    "__subclasses__",
    "__bases__",
    "__mro__",
    "__globals__",
    "__code__",
    "__builtins__",
    "__import__",
    "__class__",
}


def validate_python_ast(code: str) -> str | None:
    """Return None if code passes AST safety checks, otherwise return a clear rejection reason."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return f"Python 구문 오류: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_MODULES:
                    return f"보안 정책상 허용되지 않는 모듈 import: '{root}'"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_MODULES:
                return f"보안 정책상 허용되지 않는 모듈 from-import: '{root}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                return f"보안 정책상 허용되지 않는 내장 함수 호출: '{node.func.id}'"
        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_ATTRS:
                return f"보안 정책상 허용되지 않는 속성 접근: '{node.attr}'"
    return None


def _wrap_script_with_limits(user_code: str, max_memory_mb: int) -> str:
    prefix = ""
    if os.name != "nt":
        mem_bytes = max_memory_mb * 1024 * 1024
        prefix = (
            "import resource\n"
            f"resource.setrlimit(resource.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))\n"
        )
    return prefix + user_code + "\n"


def run_python_verification(
    code: str,
    expected_answer: str | None = None,
) -> PythonCheckResult:
    """
    Execute CS algorithm / base-conversion / IEEE-754 / subnetting / scheduling
    verification code inside an isolated subprocess with AST whitelist and strict timeout.
    """
    settings = get_settings()
    cleaned = code.strip()
    if not cleaned:
        return PythonCheckResult(executed=False, blocked_reason="실행할 코드가 비어 있습니다.")

    reason = validate_python_ast(cleaned)
    if reason:
        return PythonCheckResult(
            executed=False,
            code=cleaned,
            expected_answer=expected_answer,
            blocked_reason=reason,
        )

    wrapped = _wrap_script_with_limits(cleaned, settings.python_sandbox_max_memory_mb)
    max_bytes = settings.python_sandbox_max_output_bytes
    timeout_s = settings.python_sandbox_timeout_seconds

    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="rag_notebook_py_") as tmpdir:
        script_path = Path(tmpdir) / "verify.py"
        script_path.write_text(wrapped, encoding="utf-8")

        env = {
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if os.name == "nt" and "SYSTEMROOT" in os.environ:
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                timeout=timeout_s,
            )
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            stdout = proc.stdout[:max_bytes].decode("utf-8", errors="replace").strip()
            stderr = proc.stderr[:max_bytes].decode("utf-8", errors="replace").strip()
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            return PythonCheckResult(
                executed=True,
                code=cleaned,
                stdout="",
                stderr=f"실행 시간 초과 ({timeout_s}초 제한 — 무한 루프 가능성)",
                exit_code=-1,
                elapsed_ms=elapsed_ms,
                expected_answer=expected_answer,
                matches_expected=False if expected_answer else None,
            )

    matches: bool | None = None
    if expected_answer is not None and expected_answer.strip():
        exp_norm = " ".join(expected_answer.strip().lower().split())
        out_norm = " ".join(stdout.lower().split())
        matches = exit_code == 0 and (exp_norm in out_norm)

    return PythonCheckResult(
        executed=True,
        code=cleaned,
        stdout=stdout,
        stderr=stderr,
        exit_code=exit_code,
        elapsed_ms=elapsed_ms,
        expected_answer=expected_answer,
        matches_expected=matches,
    )
