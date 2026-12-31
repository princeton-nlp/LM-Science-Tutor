import unittest
from types import SimpleNamespace
from unittest.mock import patch
import sys
import types

# These dependencies are only used by the CLI to download datasets/tokenizers.
# The tokenization function itself can be tested offline with a tiny tokenizer.
with patch.dict(sys.modules, {
    "transformers": types.SimpleNamespace(AutoTokenizer=None),
    "datasets": types.SimpleNamespace(Dataset=None, DatasetDict=None, load_dataset=None),
}):
    from tokenization.tokenize_tutorchat import tokenize


class CharacterTokenizer:
    bos_token = "<B>"
    eos_token = "<E>"

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(map(ord, text))


def _sample(raw, name="studentstart"):
    return {"mode": "singleturn", "name": name, "conversation": ["chapter", raw]}


class TestTutorChatPairRoles(unittest.TestCase):
    def check_valid_openbook(self, raw, expected):
        tokenizer = CharacterTokenizer()
        result = tokenize(_sample(raw), tokenizer, SimpleNamespace())
        prefix = "chapter<E>\n<B>"
        self.assertEqual(result["processed_conversation"], prefix + "".join(t for t, _ in expected))
        self.assertEqual(result["input_ids"], tokenizer.encode(prefix + "".join(t for t, _ in expected)))
        expected_labels = [-100] * len(prefix)
        for turn, teacher in expected:
            expected_labels.extend(tokenizer.encode(turn) if teacher else [-100] * len(turn))
        self.assertEqual(result["labels"], expected_labels)
        self.assertEqual(len(result["attention_mask"]), len(result["input_ids"]))

    def test_empty_teacher_does_not_flip_following_turns(self):
        self.check_valid_openbook(
            "### STUDENT: incomplete\nTEACHER:\nSTUDENT: good question\nTEACHER: good answer ###",
            [("\nuser: good question<E>", False), ("\nassistant: good answer<E>", True)],
        )

    def test_empty_student_does_not_flip_following_turns(self):
        self.check_valid_openbook(
            "### STUDENT:\nTEACHER: orphan\nSTUDENT: good question\nTEACHER: good answer ###",
            [("\nuser: good question<E>", False), ("\nassistant: good answer<E>", True)],
        )

    def test_roles_and_loss_mask_survive_incomplete_pairs(self):
        for idx in range(50):
            for incomplete in ("STUDENT: incomplete\nTEACHER:", "STUDENT:\nTEACHER: orphan"):
                with self.subTest(idx=idx, incomplete=incomplete):
                    self.check_valid_openbook(
                        f"### STUDENT: q0\nTEACHER: a0\n{incomplete}\n"
                        f"STUDENT: q{idx + 1}\nTEACHER: a{idx + 1} ###",
                        [("\nuser: q0<E>", False), ("\nassistant: a0<E>", True),
                         (f"\nuser: q{idx + 1}<E>", False),
                         (f"\nassistant: a{idx + 1}<E>", True)],
                    )

    def test_complete_pairs_unchanged(self):
        self.check_valid_openbook(
            "### STUDENT: q1\nTEACHER: a1\nSTUDENT: q2\nTEACHER: a2 ###",
            [("\nuser: q1<E>", False), ("\nassistant: a1<E>", True),
             ("\nuser: q2<E>", False), ("\nassistant: a2<E>", True)],
        )

    def test_empty_teacherstart_pair_preserves_teacher_first(self):
        result = tokenize(
            _sample("### TEACHER:\nSTUDENT: orphan\nTEACHER: lesson\nSTUDENT: response ###", "teacherstart"),
            CharacterTokenizer(), SimpleNamespace(),
        )
        self.assertEqual(result["processed_conversation"], "<B>\nassistant: lesson<E>\nuser: response<E>")
        self.assertEqual(result["labels"], result["input_ids"])


if __name__ == "__main__":
    unittest.main()
