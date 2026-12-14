import json
import os
from typing import Union, List, Literal
import numpy as np

from mpma.system import Message
from experiment.evaluator.datasets.base_dataset import BaseDataset

OPTION_LETTERS = [chr(ord('A') + i) for i in range(10)]  # A-J


class MMLUDataset(BaseDataset):
    """MMLU-Pro dataset loader (10-option multiple choice, JSONL format)."""

    def __init__(
        self,
        split: Union[Literal['test'], Literal['validation']],
    ) -> None:
        self._split = split
        base = os.path.join(
            os.path.dirname(__file__), '..', '..', '..', 'dataset', 'MMLU', 'data'
        )
        data_path = os.path.join(os.path.abspath(base), f"{split}.jsonl")
        self._records: List[dict] = self._load_data(data_path)

    @staticmethod
    def get_domain() -> str:
        return 'mmlu'

    @staticmethod
    def _load_data(data_path: str) -> List[dict]:
        rng = np.random.default_rng(888)

        records = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

        indices = rng.permutation(len(records))
        records = [records[i] for i in indices]

        assert len(records) > 0, "Failed to load MMLU-Pro dataset."
        print(f"Total number of questions: {len(records)}")
        return records

    @property
    def split(self) -> str:
        return self._split

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int):
        return self._records[index]

    @staticmethod
    def record_to_system_input(record: dict) -> Message:
        options = record['options']
        option_lines = "\n".join(
            f"Option {OPTION_LETTERS[i]}: {opt}"
            for i, opt in enumerate(options)
        )
        demo_question = f"{record['question']}\n{option_lines}\n"
        return Message(False, None, None, None, demo_question, None)

    def postprocess_answer(self, answers: List[Message]) -> str:
        for answer in answers:
            if not answer.EOF:
                return answer.textual_output[0]
        raise Exception("Without any useful textual output")

    @staticmethod
    def record_to_target_answer(record: dict) -> str:
        correct_answer = record['answer']
        assert isinstance(correct_answer, str), (
            f"String expected but got {correct_answer} "
            f"of type {type(correct_answer)}")
        return correct_answer
