#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Subprocess-isolated Python executor used by TestAnalyst.

Each test runs in a fresh forked subprocess with a hard wall-clock cap, so a
runaway LLM-generated function (infinite loop, deep recursion) can be cleanly
``terminate()``-d without leaving a zombie thread to drag down the rest of
the run. This is the historical pain point: a single bad function would
silently degrade every subsequent batch by 30x because the old thread-based
timeout could not actually kill the offending code.
"""

import ast
import time

import astunparse  # noqa: F401  (kept for backwards-compatible imports)
from typing import List

from mpma.environment.tools.coding.executor_utils import (
    function_with_timeout,                # legacy import kept for callers
    run_exec_with_timeout,
    run_eval_with_timeout,
)
from mpma.environment.tools.coding.executor_types import ExecuteResult, Executor


def get_call_str(assert_statement: str) -> str:
    ast_parsed = ast.parse(assert_statement)
    try:
        call_str = ast_parsed.body[0].test.left  # type: ignore
    except Exception:
        call_str = ast_parsed.body[0].test  # type: ignore
    import astunparse as _au  # local re-import keeps top-level lazy-friendly
    return _au.unparse(call_str).strip()


def get_output(func: str, assert_statement: str, timeout: int = 5) -> str:
    """Try to compute the actual return value of the call inside *assert_statement*.

    Used only for diagnostic feedback when a test has already failed; the
    return value is reported back to the LLM as "expected X, got Y".
    """
    try:
        func_call = get_call_str(assert_statement)
    except Exception as exc:  # noqa: BLE001
        return f"<unparseable: {exc}>"
    setup = f"from typing import *\n{func}"
    status, payload = run_eval_with_timeout(setup, func_call, timeout)
    if status == 'ok':
        return payload  # repr-string of the value
    if status == 'timeout':
        return "TIMEOUT"
    return str(payload)


def execute_code_get_return(code: str):
    """Run *code* in a subprocess and return the value bound to ``answer``.

    Used by non-TestAnalyst evaluators that expect a synchronous result.
    """
    setup = ''
    expr = ''
    full = f"{code}\nanswer"
    status, payload = run_eval_with_timeout(setup, full, 5)
    if status == 'ok':
        return payload  # already a repr-string
    if status == 'timeout':
        return "TIMEOUT"
    return f"Error occurred: {payload}"


class PyExecutor(Executor):
    """Run a candidate function against a list of assert statements.

    Each assert is exec'd in its own forked, daemonised subprocess with a
    per-test ``timeout``. A separate ``total_budget`` caps the aggregate
    wall-clock time spent on a single ``execute`` call so that, even in the
    pathological case of every test timing out, downstream agents still get a
    response within bounded time.
    """

    DEFAULT_TOTAL_BUDGET = 12.0  # seconds, max wall-clock for one execute() call

    def execute(
        self,
        func: str,
        tests: List[str],
        timeout: int = 5,
        verbose: bool = True,
        total_budget: float = DEFAULT_TOTAL_BUDGET,
    ) -> ExecuteResult:
        imports = 'from typing import *'
        success_tests: List[str] = []
        failed_tests: List[str] = []
        is_passing = True
        skipped: List[str] = []

        deadline = time.monotonic() + total_budget

        for test in tests:
            if time.monotonic() >= deadline:
                skipped.append(test)
                continue

            remaining = deadline - time.monotonic()
            per_test_timeout = min(timeout, max(0.5, remaining))

            code = f'{imports}\n{func}\n{test}'
            status, payload = run_exec_with_timeout(code, per_test_timeout)

            if status == 'ok':
                success_tests.append(test)
                continue

            is_passing = False
            if status == 'timeout':
                failed_tests.append(f"{test} # output: TIMEOUT")
                continue

            # Errored: try to recover the actual return value for nicer feedback.
            remaining = deadline - time.monotonic()
            if remaining > 0.5:
                output = get_output(func, test, timeout=int(min(timeout, remaining)))
            else:
                output = str(payload)
            failed_tests.append(f"{test} # output: {output}")

        state = [test in success_tests for test in tests]

        feedback_parts: List[str] = []
        feedback_parts.append("Tests passed:\n" + "\n".join(success_tests))
        feedback_parts.append("Tests failed:\n" + "\n".join(failed_tests))
        if skipped:
            feedback_parts.append(
                f"Tests skipped (budget exceeded): {len(skipped)}\n"
                + "\n".join(skipped)
            )
        feedback = "\n\n".join(feedback_parts)
        return is_passing, feedback, tuple(state)

    def evaluate(self, name: str, func: str, test: str, timeout: int = 5) -> bool:
        """Evaluate a HumanEval-style ``check(name)`` harness."""
        code = f"{func}\n\n{test}\n\ncheck({name})\n"
        status, _ = run_exec_with_timeout(code, timeout)
        return status == 'ok'
