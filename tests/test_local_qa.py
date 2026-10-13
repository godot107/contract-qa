"""Window labelling with a real fast tokenizer (downloads ~1 MB once; skipped offline)."""
import pytest

from cqa import local_qa


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("deepset/roberta-base-squad2")
    except OSError:
        pytest.skip("tokenizer not available offline")


def test_labels_point_at_the_answer_and_negatives_at_cls(tok):
    filler = " ".join(["boilerplate"] * 300)
    answer = "governed by the laws of the State of Delaware"
    context = f"{filler} This Agreement shall be {answer}. {filler}"
    rec = {"contract": "c", "category": "Governing Law", "question": "Governing Law?",
           "answers": [{"text": answer, "start": context.index(answer)}]}
    feats, stats = local_qa.training_features(tok, [rec], {"c": context}, 128, 32, neg_ratio=1.0)
    assert stats["positive_windows"] >= 1 and stats["negatives_kept"] == min(stats["negative_windows"], stats["positive_windows"])
    pos = [f for f in feats if f["start_positions"] > 0]
    f = pos[0]
    decoded = tok.decode(f["input_ids"][f["start_positions"]:f["end_positions"] + 1]).strip()
    assert decoded == answer
    assert all(f["start_positions"] == f["end_positions"] == 0 for f in feats if f not in pos)
