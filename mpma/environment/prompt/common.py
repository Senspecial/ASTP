from typing import List, Optional, Dict, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from mpma.system import Message


def get_message_prompt(raw_inputs: "Message", messages: List["Message"], self_messages: List["Message"]):
    question_prompt = "Question: " + raw_inputs.task + "\n"

    if self_messages[0].EOF:
        self_prompt = "Your thoughts: None\n"
    else:
        self_prompt = "Your thoughts:\n" + self_messages[0].message2text(0)

    if messages[0].EOF:
        message_prompt = "Messages: None"
    else:
        message_prompt = "Message:\n"
        for i, message in enumerate(messages):
            message_prompt = message_prompt + message.message2text(i+1)
    return question_prompt + self_prompt + message_prompt


def build_graph_transformer_prompt(
    raw_inputs: "Message",
    agents_view: List[Tuple[str, str, str, str]],
    in_neighbors_view: Dict[str, List[str]],
) -> str:
    """Build the user prompt for the LLM-as-Graph-Transformer aggregator.

    Args:
        raw_inputs: Task message carrying the problem description in ``raw_inputs.task``.
        agents_view: Ordered list of tuples ``(short_id, role, agent_id, thought)`` for
            every agent that participates in the global aggregation round. ``thought``
            may be the string "None" when the agent kept silent.
        in_neighbors_view: Mapping from each ``short_id`` to the list of in-neighbor
            ``short_id`` s (whitelist). Agents with an empty list must keep their
            original thought unchanged.

    Returns:
        A single user-turn prompt string, domain-agnostic, that exposes the full
        collaboration graph (nodes + edges) and asks the aggregator to emit one
        updated thought per agent while respecting the hard in-neighbor mask.
    """
    lines: List[str] = []
    lines.append("(1) Problem:")
    lines.append(raw_inputs.task)
    lines.append("")

    lines.append("(2) Agents (all current thoughts):")
    for short_id, role, agent_id, thought in agents_view:
        header = f"{short_id} [{role}({agent_id})]:"
        if thought is None or thought == "" or thought == "None":
            lines.append(f"{header} None")
        else:
            # keep a single line per agent from the aggregator prompt point of view;
            # the LLM reads multi-line thoughts just fine with indentation.
            lines.append(header)
            for t_line in str(thought).splitlines():
                lines.append("    " + t_line)
    lines.append("")

    lines.append("(3) In-neighbor whitelist (hard mask — when updating agent X you MUST ONLY "
                 "reference thoughts from the agents in X's list; if the list is empty, keep "
                 "X's thought unchanged):")
    for short_id, _, _, _ in agents_view:
        neighbors = in_neighbors_view.get(short_id, [])
        if neighbors:
            lines.append(f"    {short_id} <- [{', '.join(neighbors)}]")
        else:
            lines.append(f"    {short_id} <- []")
    lines.append("")

    lines.append("(4) Output format (STRICT, one line per agent, in the exact order listed in "
                 "section (2); do not add any other text):")
    for short_id, _, _, _ in agents_view:
        lines.append(f"    Agent {short_id}: <updated thought of {short_id}>")

    return "\n".join(lines)


def build_generic_graph_transformer_constraint(
    task_noun: str,
    edge_prompts: Optional[List[str]] = None,
) -> str:
    """Domain-agnostic system prompt for the LLM-as-Graph-Transformer aggregator.

    Non-GSM8K domains (math, svamp, multiarith, aqua, mmlu, humaneval, ...) can
    reuse this generic version by passing a short ``task_noun`` that names the
    problem category (e.g. ``"math problem"``, ``"multiple-choice question"``,
    ``"coding problem"``).

    The returned string encodes the hard in-neighbor mask, the single-line
    per-agent output contract, and (optionally) the edge-prompt reliability
    rubric — mirroring the contract used by ``GSM8KPromptSet
    .get_graph_transformer_constraint``.
    """
    base = (
        f"You are the Graph Aggregator in a multi-agent discussion about a {task_noun}. "
        "You will receive the full collaboration graph in one shot:\n"
        "  - the problem;\n"
        "  - every agent's current thought (section (2));\n"
        "  - an in-neighbor whitelist for every agent (section (3));\n"
        "  - a strict output format (section (4)).\n"
        "Your task: for EACH agent, produce ONE updated thought that integrates ONLY "
        "the thoughts of that agent's listed in-neighbors. You MUST obey the hard mask:\n"
        "  * You may read the whole graph, but when updating agent X you are ONLY allowed "
        "to use information from the agents listed in X's in-neighbor whitelist and from "
        "X's own current thought.\n"
        "  * If an agent's whitelist is empty, you MUST keep that agent's thought "
        "unchanged (copy it verbatim in one line, or write 'None' if it was None).\n"
        "  * Do NOT emit the final answer here; keep the updated thoughts as intermediate "
        "reasoning notes. Final answering is handled by a downstream step.\n"
        "  * Each updated thought MUST fit on ONE single line (no internal newlines). "
        "Keep it concise, under ~60 words.\n"
        "  * Follow exactly the output format in section (4) of the user message. Output "
        "ONLY the 'Agent A<k>: <thought>' lines, in the same order as section (2). "
        "Do not add preambles, explanations, markdown, or extra blank lines."
    )
    if edge_prompts and edge_prompts[0] != 'None':
        textual_edge_prompts = ""
        for i, edge_prompt in enumerate(edge_prompts):
            textual_edge_prompts = textual_edge_prompts + str(i + 1) + ". " + edge_prompt + "\n"
        base = base + (
            "\nWhen judging how much to trust an in-neighbor's thought, consider:\n"
            f"{textual_edge_prompts}"
        )
    return base


