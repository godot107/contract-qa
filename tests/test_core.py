import json

import pytest

from cqa import baselines, bedrock, data, metrics


# --- metrics -----------------------------------------------------------------------------------

def test_normalize_and_token_f1():
    assert metrics.normalize("The  Governing-Law, of Delaware.") == "governinglaw of delaware"
    # 5 vs 4 tokens after normalising ("the" dropped), 4 shared: P=4/5, R=1 -> F1=8/9
    assert metrics.token_f1("laws of the State of Delaware", "State of Delaware laws") == pytest.approx(8 / 9)
    assert metrics.token_f1("New York", "Delaware") == 0.0


def test_jaccard_threshold_matches_cuad_rule():
    gold = "This Agreement shall be governed by the laws of the State of New York."
    assert metrics.jaccard("governed by the laws of the State of New York", gold) >= 0.5
    assert metrics.jaccard("New York", gold) < 0.5


def test_aggregate_counts():
    scored = [
        metrics.score_item(["governed by laws of Delaware"], ["governed by the laws of Delaware"]),   # TP
        metrics.score_item([], ["some clause text here"]),                                          # FN
        metrics.score_item(["random words"], []),                                                   # FP
        metrics.score_item([], []),                                                                 # TN
    ]
    a = metrics.aggregate(scored)
    assert a["span_precision"] == 0.5 and a["span_recall"] == 0.5
    assert a["presence_precision"] == 0.5 and a["presence_recall"] == 0.5
    assert a["no_clause_accuracy"] == 0.5


def test_paired_bootstrap_identical_systems_is_zero():
    items = [{"contract": f"c{i}", "category": "Governing Law", "answers": [{"text": "laws of Delaware", "start": 0}]}
             for i in range(10)]
    preds = {(f"c{i}", "Governing Law"): (["laws of Delaware"] if i % 2 else []) for i in range(10)}
    _, s = metrics.evaluate(items, preds)
    d = metrics.paired_bootstrap(s, s, n_boot=50)
    assert d["mean"] == 0 and d["ci90"] == [0.0, 0.0]


# --- data --------------------------------------------------------------------------------------

def _cuad(tmp_path):
    q = 'Highlight the parts (if any) of this contract related to "{}" that should be reviewed by a lawyer. Details: x'
    doc = lambda t: {"title": t, "paragraphs": [{"context": f"{t} text governed by Delaware law.", "qas": [
        {"id": f"{t}1", "question": q.format("Governing Law"), "answers": [{"text": "governed by Delaware law", "answer_start": 8}], "is_impossible": False},
        {"id": f"{t}2", "question": q.format("Governing Law"), "answers": [{"text": "Delaware law", "answer_start": 20}], "is_impossible": False},
        {"id": f"{t}3", "question": q.format("Audit Rights"), "answers": [], "is_impossible": True},
        {"id": f"{t}4", "question": q.format("Parties"), "answers": [], "is_impossible": True}]}]}
    p = tmp_path / "cuad.json"
    p.write_text(json.dumps({"data": [doc("A"), doc("B")]}))
    return p


def test_parse_merges_duplicate_questions_and_filters_categories(tmp_path):
    recs, contracts = data.parse(_cuad(tmp_path), {"Governing Law", "Audit Rights"})
    assert len(recs) == 4 and set(contracts) == {"A", "B"}
    gl = [r for r in recs if r["contract"] == "A" and r["category"] == "Governing Law"][0]
    assert [a["text"] for a in gl["answers"]] == ["governed by Delaware law", "Delaware law"]


def test_contract_split_is_disjoint_and_deterministic():
    titles = {f"c{i}" for i in range(50)}
    tr, va = data.contract_split(titles, 0.1, 42)
    assert not tr & va and tr | va == titles and len(va) == 5
    assert data.contract_split(titles, 0.1, 42) == (tr, va)


# --- baselines ---------------------------------------------------------------------------------

def test_keyword_returns_matching_sentence():
    text = "Intro. This Agreement shall be governed by the laws of Texas. Other terms."
    assert baselines.keyword_predict(text, "Governing Law") == ["This Agreement shall be governed by the laws of Texas."]
    assert baselines.keyword_predict("Nothing relevant.", "Audit Rights") == []


# --- bedrock (no AWS calls) ----------------------------------------------------------------------

def test_parse_json_tolerates_fences_and_bad_types():
    reply = 'Here you go:\n```json\n{"Governing Law": ["governed by Texas law"], "Audit Rights": null}\n```'
    assert bedrock.parse_json(reply) == {"Governing Law": ["governed by Texas law"], "Audit Rights": []}
    assert bedrock.parse_json("no json here") == {}


def test_grounding_detects_invented_quotes():
    contract = "This Agreement shall be governed by the laws of the State of Texas."
    assert bedrock.grounded("governed by the laws of the State of Texas", contract)
    assert not bedrock.grounded("Either party may terminate for convenience on 30 days notice", contract)


def test_preflight_refuses_expensive_runs():
    contracts = {"big": "x" * 40_000_000}            # ~10M tokens
    with pytest.raises(SystemExit):
        bedrock.preflight(contracts, ["big"], "nova-pro", max_usd=1.0)
    assert bedrock.preflight({"small": "x" * 4000}, ["small"], "nova-micro", max_usd=1.0) < 0.01
