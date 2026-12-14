import re
from typing import List

from mpma.system import Message


def record_to_system_input(record):
    return Message(False, None, None, None, record["task"], None)


def extract_boxed_answer(solution: str) -> str:
    """Extract the final answer from \\boxed{...} in a MATH solution string."""
    idx = solution.rfind("\\boxed")
    if idx < 0:
        return solution.strip().split("\n")[-1].strip()

    rest = solution[idx + len("\\boxed"):]
    if not rest or rest[0] != "{":
        return rest.split("$")[0].strip() if rest else ""

    depth, i = 1, 1
    while i < len(rest) and depth > 0:
        if rest[i] == "{":
            depth += 1
        elif rest[i] == "}":
            depth -= 1
        i += 1
    return rest[1 : i - 1]


def math_data_process(dataset):
    """Process raw MATH dataset records into task/answer dicts."""
    records = []
    for row in dataset:
        problem = row["problem"]
        solution = row.get("solution", "")
        answer = extract_boxed_answer(solution)
        answer = _strip_string(answer)
        records.append({
            "task": problem,
            "answer": answer,
            "solution": solution,
            "level": row.get("level", ""),
            "type": row.get("type", ""),
        })
    return records


def math_get_predict(answers: List[Message]) -> str:
    """Extract the predicted answer from agent messages."""
    pred_str = ""
    for answer in answers:
        if not answer.EOF:
            pred_str = answer.textual_output

    if not pred_str:
        raise Exception("Without any useful textual output")

    if "boxed" in pred_str:
        ans = extract_boxed_answer(pred_str)
        return _strip_string(ans)

    if "The answer is " in pred_str:
        pred = pred_str.split("The answer is ")[-1].strip()
        return _strip_string(pred.rstrip("."))

    if "the answer is " in pred_str:
        pred = pred_str.split("the answer is ")[-1].strip()
        return _strip_string(pred.rstrip("."))

    pattern = r"-?\d*\.?\d+"
    nums = re.findall(pattern, pred_str)
    if nums:
        return _strip_string(nums[-1])

    return _strip_string(pred_str.strip().split("\n")[-1].strip())


def _strip_string(string: str) -> str:
    """Normalise a math answer string for comparison."""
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
    string = string.replace("\\%", "")
    string = string.replace("\\,", "")

    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        if len(splits) == 2:
            string = splits[0]

    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if string and string[0] == ".":
        string = "0" + string

    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]

    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)

    if string == "0.5":
        string = "\\frac{1}{2}"

    string = _fix_a_slash_b(string)
    return string


def _fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split and split[0] != "{":
            new_string += "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_string += "\\sqrt" + split
    return new_string


def _fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        for substr in substrs[1:]:
            new_str += "\\frac"
            if not substr or substr[0] == "{":
                new_str += substr
            else:
                if len(substr) < 2:
                    return string
                a, b = substr[0], substr[1]
                if b != "{":
                    new_str += "{" + a + "}{" + b + "}" + substr[2:]
                else:
                    new_str += "{" + a + "}" + b + substr[2:]
    return new_str


def _fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a, b = string.split("/")
    try:
        a_int, b_int = int(a), int(b)
        assert string == f"{a_int}/{b_int}"
        return "\\frac{" + str(a_int) + "}{" + str(b_int) + "}"
    except (ValueError, AssertionError):
        return string


def math_is_equiv(pred: str, target: str) -> bool:
    """Check if two math answer strings are equivalent after normalisation."""
    pred_norm = _strip_string(pred)
    target_norm = _strip_string(target)
    if pred_norm == target_norm:
        return True
    try:
        return abs(float(pred_norm) - float(target_norm)) < 1e-6
    except (ValueError, TypeError):
        return False
