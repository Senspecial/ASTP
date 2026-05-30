#!/usr/bin/env python
# -*- coding: utf-8 -*-

from copy import deepcopy
from collections import defaultdict, Counter
from typing import List, Any, Optional, Dict, Tuple, TYPE_CHECKING
import re
import logging

from mpma.llm.format import LLM_Message
from mpma.system import Operation, Message
from mpma.environment.prompt import PromptSetRegistry, PromptSet
from mpma.environment.prompt.common import get_message_prompt
from mpma.llm import LLMRegistry, LLM
from mpma.environment.operations.operation_registry import OperationRegistry

if TYPE_CHECKING:
    from mpma.system.agent import Agent

logger = logging.getLogger(__name__)


_FENCE_RE = re.compile(r'```[a-zA-Z]*\s*\n.*?\n```', re.DOTALL)
_VERDICT_MARKER = '[Real execution verdict:'
_VERDICT_FEEDBACK_CHAR_LIMIT = 1200  # cap forwarded verdict block to keep prompt size bounded


def _extract_code_fences(text: str) -> List[str]:
    """Return all fenced ```...``` blocks in *text*, preserving the original
    fence including the language tag. Empty list if none found."""
    if not text:
        return []
    return _FENCE_RE.findall(text)


def _pick_primary_fence(fences: List[str]) -> Optional[str]:
    """From a list of code fences, return the most likely "primary
    implementation" fence: prefer the longest fence that contains ``def `` or
    ``class `` (likely an implementation), else the longest overall."""
    if not fences:
        return None
    impl = [f for f in fences if 'def ' in f or 'class ' in f]
    pool = impl if impl else fences
    pool = sorted(pool, key=len, reverse=True)
    return pool[0]


def _extract_verdict_block(text: str) -> Optional[str]:
    """Extract the structured verdict block written by TestAnalyst's executor:
    everything from ``[Real execution verdict:`` to end-of-text. Truncated to
    ``_VERDICT_FEEDBACK_CHAR_LIMIT`` characters so a single bloated traceback
    cannot dominate the aggregator prompt."""
    if not text or _VERDICT_MARKER not in text:
        return None
    idx = text.find(_VERDICT_MARKER)
    block = text[idx:].strip()
    if len(block) > _VERDICT_FEEDBACK_CHAR_LIMIT:
        block = block[:_VERDICT_FEEDBACK_CHAR_LIMIT].rstrip() + '\n[...truncated...]'
    return block


@OperationRegistry.register("MessageAggregation")
class MessageAggregation(Operation):
    def __init__(self,
                 domain: str,
                 model_name: Optional[str],
                 aggregation_strategy: str,
                 operation_description: str = "Refer to received messages from neighbors, aggregate/pool useful information from messages.",
                 ):
        super().__init__(operation_description, None, True)
        self.domain = domain
        self.llm = LLMRegistry.get(model_name)
        self.prompt_set = PromptSetRegistry.get(domain)
        self.aggregation_strategy = aggregation_strategy

    @property
    def operation_name(self):
        return self.__class__.__name__

    async def _execute(self, raw_inputs: Message,
                       messages: List[Message],
                       self_messages: List[Message],
                       edge_prompts: Optional[str] = None,
                       **kwargs) -> list[Any]:
        if messages[0].EOF or self.agent_role == 'Critic' or self.aggregation_strategy == "Concat":
            return messages

        elif self.aggregation_strategy == "EdgeSelection":
            role_prompt = self.prompt_set.get_role_prompt(self.agent_role)
            constraint = self.prompt_set.get_edge_selection_constraint(edge_prompts)
            prompt = self.prompt_set.get_message_prompt(raw_inputs=raw_inputs, messages=messages,
                                                        self_messages=self_messages)
            llm_message = [LLM_Message(role="system", content=f"{role_prompt}{constraint}"),
                           LLM_Message(role="user", content=prompt)]
            response = await self.llm.agen(llm_message)
            response = response.strip('[]')
            numbers = response.split(',')
            aggregated_messages = []
            for number in numbers:
                try:
                    num = int(number.strip())
                    if 0 < num <= len(messages):
                        aggregated_messages.append(messages[num - 1])
                except ValueError:
                    continue
            return aggregated_messages if aggregated_messages else [Message(1)]
        
        elif self.aggregation_strategy == 'AttentionPooling':
            role_prompt = self.prompt_set.get_role_prompt(self.agent_role)
            constraint = self.prompt_set.get_attention_pooling_constraint()
            prompt = self.prompt_set.get_message_prompt(raw_inputs=raw_inputs, messages=messages,
                                                        self_messages=self_messages)
            llm_message = [LLM_Message(role="system", content=f"{role_prompt}{constraint}"),
                           LLM_Message(role="user", content=prompt)]
            response = await self.llm.agen(llm_message)
            aggregated_messages = []
            pattern = r"message id: (\d+); (.*)"
            #print("check respond: ", response,"\n")
            for line in response.splitlines():
                match = re.search(pattern, line)
                if match:
                    message_id = int(match.group(1))
                    information = match.group(2)
                    #print("check re: ", message_id, " ", information, "\n")
                    if 0 < message_id <= len(messages):
                        aggregated_message = messages[message_id - 1]
                        aggregated_message.textual_output = information
                        aggregated_messages.append(aggregated_message)
            return aggregated_messages if aggregated_messages else [Message(1)]

        elif self.aggregation_strategy == 'EdgeAttentionPooling':
            role_prompt = self.prompt_set.get_role_prompt(self.agent_role)
            constraint = self.prompt_set.get_edge_attention_pooling_constraint(edge_prompts)
            prompt = self.prompt_set.get_message_prompt(raw_inputs=raw_inputs, messages=messages,
                                                        self_messages=self_messages)
            llm_message = [LLM_Message(role="system", content=f"{role_prompt}{constraint}"),
                           LLM_Message(role="user", content=prompt)]
            response = await self.llm.agen(llm_message)
            aggregated_messages = []
            pattern = r"message id: (\d+); (.*)"
            #print("check respond: ", response,"\n")
            for line in response.splitlines():
                match = re.search(pattern, line)
                if match:
                    message_id = int(match.group(1))
                    information = match.group(2)
                    #print("check re: ", message_id, " ", information, "\n")
                    if 0 < message_id <= len(messages):
                        aggregated_message = messages[message_id - 1]
                        aggregated_message.textual_output = information
                        aggregated_messages.append(aggregated_message)
            return aggregated_messages if aggregated_messages else [Message(1)]

        else:
            raise ValueError(f"No such aggregation_strategy {self.aggregation_strategy}")

    # ------------------------------------------------------------------
    # LLM-as-Graph-Transformer aggregation (system-level, one LLM call per round)
    # ------------------------------------------------------------------
    async def execute_graph_transformer(
        self,
        agents: Dict[str, "Agent"],
        task_id: str,
        raw_inputs: Message,
        messages_by_agent: Dict[str, List[Message]],
        edgelist: Dict[str, List[str]],
        edge_prompts: Optional[List[str]] = None,
    ) -> None:
        """Perform a single global aggregation call across the whole graph.

        This replaces the per-agent 1-hop aggregation loop with ONE aggregator
        LLM call that sees the full collaboration graph and emits an updated
        thought for every participating agent while respecting a hard
        in-neighbor mask. The result is written back into each agent's
        ``message_aggregation_operation.globalmemory[task_id].outputs_buffer``
        so that downstream ``update`` remains unchanged.

        Contract:
          - Critic agents (``agent_role == 'Critic'``) and agents whose own
            generated message is EOF are taken out of the aggregator and have
            their self-message transparently written back — matching the
            short-circuit at the top of ``_execute``.
          - Agents with an empty in-neighbor list (``edgelist[agent_id] == []``)
            are ALSO excluded from the aggregator's output contract (they
            keep their own thought). This both saves aggregator tokens and
            guarantees consistency with the hard-mask policy.
          - If the aggregator response cannot be parsed for some agent, that
            agent falls back to its self-message (zero extra LLM cost).
        """
        agents_view: List[Tuple[str, str, str, str]] = []      # (short_id, role, agent_id, thought)
        agent_id_by_short: Dict[str, str] = {}                 # short_id -> agent_id
        short_by_agent_id: Dict[str, str] = {}                 # agent_id -> short_id
        in_neighbors_by_short: Dict[str, List[str]] = {}       # short_id -> [in-neighbor short_ids]

        participating_ids: List[str] = []                      # agents we let the aggregator update
        transparent_ids: List[str] = []                        # agents that short-circuit (Critic / EOF)

        # 1) Build the view over self.agents deterministically.
        ordered_items = list(agents.items())
        for idx, (agent_id, agent) in enumerate(ordered_items):
            short_id = f"A{idx}"
            agent_id_by_short[short_id] = agent_id
            short_by_agent_id[agent_id] = short_id

            self_msgs = messages_by_agent.get(agent_id) or [Message(1)]
            head = self_msgs[0]
            role = agent.agent_name

            # Decide short-circuit vs participating.
            is_critic = (role == 'Critic')
            is_eof = bool(getattr(head, 'EOF', True))
            if is_critic or is_eof:
                transparent_ids.append(agent_id)
            else:
                participating_ids.append(agent_id)

            # thought for aggregator view: plain textual_output or "None".
            thought = head.textual_output if (not is_eof and head.textual_output) else "None"
            agents_view.append((short_id, role, agent_id, str(thought)))

        # 2) Build the in-neighbor whitelist in short_id terms. Neighbors that
        #    are not in ``self.agents`` (e.g. decision_agent) are filtered out.
        for agent_id, _ in ordered_items:
            short_id = short_by_agent_id[agent_id]
            raw_neighbors = edgelist.get(agent_id, []) or []
            neighbors_short = [short_by_agent_id[n] for n in raw_neighbors if n in short_by_agent_id]
            in_neighbors_by_short[short_id] = neighbors_short

        n_participating = len(participating_ids)
        logger.info(
            "[GraphTransformer] task=%s n_agents=%d participating=%d transparent=%d aggregator_call=%d",
            task_id, len(ordered_items), n_participating, len(transparent_ids),
            1 if n_participating > 0 else 0,
        )

        # Pre-compute per-short_id raw thought + role for code-fence/verdict bypass.
        thought_by_short: Dict[str, str] = {sid: th for (sid, _r, _aid, th) in agents_view}
        role_by_short: Dict[str, str] = {sid: r for (sid, r, _aid, _th) in agents_view}

        def _bypass_payload_for(target_short: str) -> str:
            """Build a verbatim payload from *target_short*'s in-neighbors that
            survives the aggregator's prose-only constraint.

            The aggregator strips fences down to a single prose line, which is
            fatal for downstream code execution (TestAnalyst gets no code) and
            for downstream debugging (BugFixer/ProgrammingExpert lose the
            structured ``[Real execution verdict: ...]`` signal that
            TestAnalyst wrote). We re-attach two kinds of artifacts verbatim:
              1) the most likely implementation fence (def/class) from each
                 in-neighbor, so anyone consuming code can see real Python.
              2) any ``[Real execution verdict: ...]`` block from each
                 in-neighbor, so BugFixer sees the exact verdict + feedback
                 lines TestAnalyst produced (truncated for prompt budget).

            Returns '' if no in-neighbor carries forwardable content.
            """
            neighbors = in_neighbors_by_short.get(target_short, []) or []
            if not neighbors:
                return ''
            chunks: List[str] = []
            seen_codes: set = set()
            seen_verdicts: set = set()
            for nb in neighbors:
                if nb == target_short:
                    continue
                nb_thought = thought_by_short.get(nb, '')
                nb_role = role_by_short.get(nb, nb)

                fence = _pick_primary_fence(_extract_code_fences(nb_thought))
                if fence:
                    key = fence.strip()
                    if key not in seen_codes:
                        seen_codes.add(key)
                        chunks.append(f"\n\n--- code from {nb_role} ({nb}) ---\n{fence}")

                verdict = _extract_verdict_block(nb_thought)
                if verdict:
                    vkey = verdict[:200]
                    if vkey not in seen_verdicts:
                        seen_verdicts.add(vkey)
                        chunks.append(
                            f"\n\n--- execution verdict from {nb_role} ({nb}) ---\n{verdict}"
                        )
            return ''.join(chunks)

        import os as _os
        if _os.environ.get('MPAS_TESTANALYST_DEBUG') == '1':
            print(f"[GraphTransformer] === pre-aggregator agent thoughts (task={task_id}) ===", flush=True)
            for short_id, role, agent_id, thought in agents_view:
                full = thought or ''
                t = full[:200]
                has_fence = '```' in full
                has_def = 'def ' in full
                has_verdict = _VERDICT_MARKER in full
                print(
                    f"[GraphTransformer]   {short_id} {role!r} "
                    f"len={len(full)} fence={has_fence} def={has_def} verdict={has_verdict} | "
                    f"head={t!r}",
                    flush=True,
                )
            print(f"[GraphTransformer] === bypass payloads ===", flush=True)
            for sid, _r, _aid, _th in agents_view:
                pl = _bypass_payload_for(sid)
                if pl:
                    has_v = _VERDICT_MARKER in pl
                    has_d = 'def ' in pl
                    print(
                        f"[GraphTransformer]   bypass→{sid} ({role_by_short.get(sid, sid)}) "
                        f"len={len(pl)} def={has_d} verdict={has_v}",
                        flush=True,
                    )

        # 3) Short-circuit transparently (Critic / EOF agents): reuse self messages.
        for agent_id in transparent_ids:
            agent = agents[agent_id]
            self_msgs = messages_by_agent.get(agent_id) or [Message(1)]
            # For Critic / EOF the aggregator output IS the self message — same
            # semantics as the original ``_execute`` short-circuit (L40).
            self._write_back(
                agent=agent, task_id=task_id, raw_inputs=raw_inputs,
                self_messages=self_msgs, received_messages=self_msgs,
                output_messages=deepcopy(self_msgs),
            )

        # 4) Zero-participant case: nothing to aggregate globally.
        if n_participating == 0:
            return

        # 5) Build and issue the single aggregator LLM call.
        constraint = self.prompt_set.get_graph_transformer_constraint(edge_prompts)
        user_prompt = self.prompt_set.get_graph_transformer_prompt(
            raw_inputs=raw_inputs,
            agents_view=agents_view,
            in_neighbors_view=in_neighbors_by_short,
        )
        llm_message = [
            LLM_Message(role="system", content=constraint),
            LLM_Message(role="user", content=user_prompt),
        ]

        response_text: Optional[str] = None
        try:
            response_text = await self.llm.agen(llm_message)
        except Exception as exc:                             # pragma: no cover - defensive
            logger.warning("[GraphTransformer] aggregator LLM call failed: %s", exc)
            response_text = None

        # 6) Parse per-agent lines: "Agent A<k>: <text>". Missing / malformed
        #    agents fall back to their self-message.
        parsed: Dict[str, str] = {}
        if response_text:
            pattern = re.compile(r'^\s*Agent\s+(A\d+)\s*:\s*(.*)$')
            for raw_line in response_text.splitlines():
                m = pattern.match(raw_line)
                if not m:
                    continue
                short_id = m.group(1)
                text = m.group(2).strip()
                if short_id in agent_id_by_short and text:
                    parsed[short_id] = text
        else:
            logger.warning("[GraphTransformer] empty aggregator response; "
                           "falling back to self messages for all participating agents")

        # 7) Write back for every participating agent — parsed or fallback.
        n_fallback = 0
        n_bypassed = 0
        for agent_id in participating_ids:
            agent = agents[agent_id]
            short_id = short_by_agent_id[agent_id]
            self_msgs = messages_by_agent.get(agent_id) or [Message(1)]
            head = self_msgs[0]

            bypass = _bypass_payload_for(short_id)
            if bypass:
                n_bypassed += 1

            if short_id in parsed:
                textual = parsed[short_id] + bypass
                new_msg = Message(
                    EOF=False,
                    agent_id=head.agent_id,
                    agent_role=head.agent_role,
                    id=head.id,
                    task=head.task,
                    textual_output=textual,
                    confidence=head.confidence,
                )
                output_messages = [new_msg]
            else:
                output_messages = deepcopy(self_msgs)
                n_fallback += 1
                if bypass and output_messages:
                    h = output_messages[0]
                    h.textual_output = (h.textual_output or '') + bypass

            self._write_back(
                agent=agent, task_id=task_id, raw_inputs=raw_inputs,
                self_messages=self_msgs, received_messages=self_msgs,
                output_messages=output_messages,
            )

        if n_fallback:
            logger.warning(
                "[GraphTransformer] parse fallback used for %d/%d participating agents",
                n_fallback, n_participating,
            )
        if n_bypassed:
            logger.info(
                "[GraphTransformer] code-fence bypass: %d/%d participating agents received verbatim neighbor fences",
                n_bypassed, n_participating,
            )

    @staticmethod
    def _write_back(
        agent: "Agent",
        task_id: str,
        raw_inputs: Message,
        self_messages: List[Message],
        received_messages: List[Message],
        output_messages: List[Message],
    ) -> None:
        """Populate an agent's message_aggregation_operation memory as if
        ``_execute`` had just run.

        Mirrors the write path used inside ``Operation.execute`` (process_inputs
        pushes raw/messages/self_messages buffers, then push_outputs appends
        the result) so that consumers reading
        ``message_aggregation_operation.globalmemory[task_id].outputs_buffer[-1]``
        are agnostic to whether the 1-hop or the global path was taken.
        """
        op = agent.message_aggregation_operation
        if op is None:
            logger.warning("[GraphTransformer] agent %s has no message_aggregation_operation; skip write-back",
                           getattr(agent, 'id', '<?>'))
            return

        # Force non-empty lists so process_inputs doesn't silently insert [Message(1)].
        if not output_messages:
            output_messages = [Message(1)]

        op.process_inputs(
            task_id=task_id,
            raw_inputs=raw_inputs,
            messages=received_messages if received_messages else [Message(1)],
            self_messages=self_messages if self_messages else [Message(1)],
        )
        op.globalmemory[task_id].push_outputs(output_messages)
        
        """
        elif self.aggregation_strategy == 'AttentionPooling':
            role_prompt = self.prompt_set.get_role_prompt(self.agent_role)
            constraint = self.prompt_set.get_attention_pooling_constraint()
            prompt = self.prompt_set.get_message_prompt(raw_inputs=raw_inputs, messages=messages,
                                                        self_messages=self_messages)
            llm_message = [LLM_Message(role="system", content=f"{role_prompt}{constraint}"),
                           LLM_Message(role="user", content=prompt)]
            response = await self.llm.agen(llm_message)
            aggregated_messages = []
            pattern = r'message id: (\d+), expert id: (.*), information: (.*)'
            #print("check respond: ", response,"\n")
            for line in response.splitlines():
                match = re.search(pattern, line)
                if match:
                    message_id = int(match.group(1))
                    agent_id = match.group(2)
                    information = match.group(3).strip()
                    #print("check re: ", message_id, " ", agent_id, " ", information, "\n")
                    if 0 < message_id <= len(messages):
                        aggregated_message = messages[message_id - 1]
                        if aggregated_message.agent_id == agent_id:
                            aggregated_message.textual_output = information
                            aggregated_messages.append(aggregated_message)
            return aggregated_messages if aggregated_messages else [Message(1)]
            
        elif self.aggregation_strategy == 'EdgeAttentionPooling':
            role_prompt = self.prompt_set.get_role_prompt(self.agent_role)
            constraint = self.prompt_set.get_edge_attention_pooling_constraint(edge_prompts)
            prompt = self.prompt_set.get_message_prompt(raw_inputs=raw_inputs, messages=messages,
                                                        self_messages=self_messages)
            llm_message = [LLM_Message(role="system", content=f"{role_prompt}{constraint}"),
                           LLM_Message(role="user", content=prompt)]
            response = await self.llm.agen(llm_message)
            aggregated_messages = []
            pattern = r'message id: (\d+), expert id: (.*), information: (.*)'
            if response:
                for line in response.splitlines():
                    match = re.search(pattern, line)
                    if match:
                        message_id = int(match.group(1))
                        agent_id = match.group(2)
                        information = match.group(3).strip()
                        if 0 < message_id <= len(messages):
                            aggregated_message = messages[message_id - 1]
                            if aggregated_message.agent_id == agent_id:
                                aggregated_message.textual_output = information
                                aggregated_messages.append(aggregated_message)
            return aggregated_messages if aggregated_messages else [Message(1)]
        """
        
