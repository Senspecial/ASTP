import os
import re
from typing import List, Optional

from mpma.system import Agent, Message
from mpma.environment.operations import CodeWriting
from mpma.environment.agents.agent_registry import AgentRegistry
from mpma.environment.tools.coding.python_executor import PyExecutor


def _diag(msg: str) -> None:
    """Optional stderr diagnostic for the TestAnalyst execution path.

    Enabled when env ``MPAS_TESTANALYST_DEBUG=1`` so it can be flipped on
    for a single run without touching code, then turned off again to keep
    the production log clean.
    """
    if os.environ.get('MPAS_TESTANALYST_DEBUG') == '1':
        print(f"[TestAnalystExec] {msg}", flush=True)


_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)
_VERDICT_MARKER = '[Real execution verdict:'


def _extract_prior_verdict(messages: Optional[List[Message]]) -> Optional[str]:
    """Find the most recent ``[Real execution verdict: ...]`` block embedded
    in *messages*, walking from latest to earliest. Used to keep the verdict
    sticky across rounds: TestAnalyst recomputes asserts every round, but the
    *last* execution verdict (computed in the previous round's update) needs
    to ride forward inside TA's message-generation output, otherwise the
    aggregator never sees it and BugFixer / ProgrammingExpert lose the
    grounded signal.
    """
    if not messages:
        return None
    for m in reversed(messages):
        if getattr(m, 'EOF', False):
            continue
        text = getattr(m, 'textual_output', None) or ''
        idx = text.find(_VERDICT_MARKER)
        if idx >= 0:
            return text[idx:].strip()
    return None


def _extract_latest_function_code(
    messages: Optional[List[Message]],
) -> Optional[str]:
    """Walk ``messages`` in reverse and return the first python block that
    looks like a function implementation.

    Aggregator paraphrasing usually keeps fenced code intact, so this works
    on the GraphTransformer outputs that arrive in TestAnalyst's ``messages``.
    """
    if not messages:
        return None
    for m in reversed(messages):
        if getattr(m, 'EOF', False):
            continue
        text = getattr(m, 'textual_output', None) or ""
        for block in _CODE_BLOCK_RE.findall(text):
            block = block.strip()
            if "def " in block:
                return block
    return None


def _extract_asserts(text: Optional[str]) -> List[str]:
    """Pull ``assert ...`` lines out of an LLM response.

    Prefers asserts inside fenced code blocks; falls back to bare-line
    asserts so we still recover something if the LLM forgot the fence.
    """
    if not text:
        return []
    tests: List[str] = []
    blocks = _CODE_BLOCK_RE.findall(text)
    if blocks:
        for block in blocks:
            for line in block.splitlines():
                stripped = line.strip()
                if stripped.startswith("assert "):
                    tests.append(stripped)
    if not tests:
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("assert "):
                tests.append(stripped)
    seen = set()
    deduped: List[str] = []
    for t in tests:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped


class _TestAnalystExecutionOp(CodeWriting):
    """``CodeWriting`` variant that actually *runs* the tests it generates.

    Pipeline per call:

    1. Standard LLM call (parent ``_execute``) producing analysis + asserts.
    2. Find the most recent function implementation in ``messages`` (or
       ``self_messages`` as a fallback).
    3. Parse ``assert ...`` lines from the LLM response.
    4. Execute the asserts against the candidate code via ``PyExecutor``.
    5. Append a structured ``[Real execution verdict: ...]`` block to the
       returned message so downstream agents (BugFixer, SystemDecision)
       get a *grounded* signal instead of speculation.

    Falls back to LLM-only output when:
      - no candidate code is available (round 0, or aggregator stripped it)
      - the LLM produced no parsable asserts
      - the executor itself errors out
    """

    EXEC_TIMEOUT = 5
    MAX_TESTS = 8

    async def _execute(self, raw_inputs, messages, self_messages, **kwargs):
        result = await super()._execute(
            raw_inputs, messages, self_messages, **kwargs
        )
        if not result:
            _diag("empty parent result, skip")
            return result

        msg = result[0]
        analysis = msg.textual_output or ""

        prior_verdict = (
            _extract_prior_verdict(self_messages)
            or _extract_prior_verdict(messages)
        )

        candidate_code = (
            _extract_latest_function_code(messages)
            or _extract_latest_function_code(self_messages)
        )
        if not candidate_code:
            def _summarize(msgs, label):
                if not msgs:
                    return f"{label}=None"
                parts = []
                for i, m in enumerate(msgs):
                    if getattr(m, 'EOF', False):
                        parts.append(f"[{i}]EOF")
                        continue
                    t = getattr(m, 'textual_output', '') or ''
                    has_fence = '```' in t
                    has_def = 'def ' in t
                    parts.append(
                        f"[{i}]role={m.agent_role!r} "
                        f"len={len(t)} fence={has_fence} def={has_def} "
                        f"head={t[:140]!r}"
                    )
                return f"{label}=[{' || '.join(parts)}]"
            _diag(
                "SKIP no_code | "
                f"{_summarize(messages, 'msgs')} | "
                f"{_summarize(self_messages, 'selfs')} | "
                f"prior_verdict={'YES' if prior_verdict else 'NO'}"
            )
            if prior_verdict:
                msg.textual_output = f"{analysis}\n\n{prior_verdict}"
                return [msg]
            return result

        tests = _extract_asserts(analysis)
        if not tests:
            _diag(
                f"SKIP no_asserts | llm_output_len={len(analysis)} | "
                f"code_head={candidate_code.splitlines()[0][:80]!r} | "
                f"preview={analysis[:300]!r}"
            )
            if prior_verdict:
                msg.textual_output = f"{analysis}\n\n{prior_verdict}"
                return [msg]
            return result
        tests = tests[: self.MAX_TESTS]

        try:
            executor = PyExecutor()
            is_passing, feedback, _ = executor.execute(
                candidate_code,
                tests,
                timeout=self.EXEC_TIMEOUT,
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001 - report-and-continue
            is_passing = False
            feedback = f"[Execution harness error: {exc}]"

        verdict = "ALL_PASS" if is_passing else "FAILURES_FOUND"
        _diag(
            f"EXECUTED verdict={verdict} | n_tests={len(tests)} | "
            f"code_head={candidate_code.splitlines()[0][:80]!r} | "
            f"asserts={[t[:80] for t in tests]}"
        )
        msg.textual_output = (
            f"{analysis}\n\n"
            f"[Real execution verdict: {verdict}]\n"
            f"{feedback}"
        )
        return [msg]


@AgentRegistry.register('TestAnalyst')
class TestAnalyst(Agent):
    def __init__(self, domain: str, model_name: Optional[str] = None):
        super().__init__(domain, model_name)

    def build_agent(self):
        qa_operation = _TestAnalystExecutionOp(self.domain, self.model_name)
        self.add_operation(qa_operation)
        self.input_operations[qa_operation.id] = qa_operation
        self.output_operations[qa_operation.id] = qa_operation