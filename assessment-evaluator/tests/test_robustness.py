"""Robustness tests for non-Claude model outputs.  python -m tests.test_robustness"""
from types import SimpleNamespace as NS

from evaluator.engine import EvalSettings, Evaluator, normalise_output, parse_score, verify_quote, _norm, _TOKEN
from evaluator.extractors import submission_from_uploads
from evaluator.llm import LLMClient, LLMConfig, to_strict_schema
from evaluator.prompts import EVAL_SCHEMA
from evaluator.rubric import Criterion

CODE = '''import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.read_csv("churn.csv")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)
print(f1_score(y_test, model.predict(X_test)))
'''


def test_parsers():
    assert parse_score("8/10", 10) == 8 and parse_score("8/10", 20) == 16
    assert parse_score("75%", 20) == 15 and parse_score(7, 10) == 7 and parse_score("Score: 6.5", 10) == 6.5
    o = normalise_output({"criteria_scores": {"Correctness": {"score": "8/10"}}, "areas_of_strength": "a\nb",
                          "relevance": {"is_relevant": "false"}})
    assert o["criteria"][0]["criterion"] == "Correctness" and o["strengths"] == ["a", "b"]
    assert o["relevance"]["is_relevant"] is False
    hay = _norm(CODE); toks = {t.lower() for t in _TOKEN.findall(CODE)}
    assert verify_quote("model = RandomForestClassifier(n_estimators=200)", hay, toks)
    assert verify_quote("train_test_split(X, y, test_size=0.2, random_state=42) ... model.fit(X_train, y_train)", hay, toks)
    assert verify_quote('df = pd.read_csv(“churn.csv”)', hay, toks)          # curly quotes
    assert not verify_quote("model = XGBClassifier(max_depth=6, learning_rate=0.1)", hay, toks)
    strict = to_strict_schema(EVAL_SCHEMA)
    assert strict["additionalProperties"] is False
    assert strict["properties"]["criteria"]["items"]["additionalProperties"] is False


class OddClient:
    """Mimics a GPT/Gemini answer with different keys and string scores."""
    def complete_json(self, *a, **k):
        return {"relevance": {"is_relevant": True, "reason": "ok"}, "detected_type": "ML notebook",
                "criteria_scores": [
                    {"criterion": "1. Correctness (40 marks)", "score": "34/40", "max_marks": 40, "level": "Good",
                     "justification": "works", "evidence": [{"file": "s.py", "quote": "model.fit(X_train, y_train)"}]},
                    {"criterion": "Code Quality", "score": "8.5", "max_marks": "10", "level": "Good",
                     "justification": "ok", "evidence": [{"file": "s.py", "quote": "random_state=42"}]}],
                "improvements": ["Add cross-validation"], "strengths": "Uses F1\nSets random_state",
                "small_mistakes": [], "integrity_flags": [], "overall_comment": "Good", "confidence": "High"}


def test_odd_output():
    sub = submission_from_uploads("P1", [("s.py", CODE.encode())])
    crit = [Criterion("Correctness", 40), Criterion("Code quality", 10)]
    r = Evaluator(OddClient(), crit, "churn model", settings=EvalSettings()).evaluate(sub)
    print("odd-output result:", r.final_score, [(c.name, c.raw_score, c.final_score, c.verified) for c in r.criteria])
    assert [c.raw_score for c in r.criteria] == [34, 8.5]
    assert all(c.verified for c in r.criteria)
    assert r.strengths == ["Uses F1", "Sets random_state"] and r.improvements == ["Add cross-validation"]
    assert 70 < r.final_score <= 85


class FakeCompletions:
    def __init__(self): self.calls = []
    def create(self, **kw):
        self.calls.append(kw)
        if "temperature" in kw:
            raise Exception("Unsupported value: 'temperature' does not support 0 with this model.")
        return NS(choices=[NS(finish_reason="stop", message=NS(refusal=None, content='{"criteria": []}'))])


def test_openai_adaptation():
    c = LLMClient.__new__(LLMClient)
    c.cfg = LLMConfig(provider="openai", model="x", api_key="k")
    c._no_temperature = False; c._schema_mode = "json_schema"; c._legacy_max_tokens = False
    comp = FakeCompletions()
    c._client = NS(chat=NS(completions=comp))
    assert c.complete_json("s", "u", EVAL_SCHEMA) == {"criteria": []}
    last = comp.calls[-1]
    assert "temperature" not in last and last["response_format"]["type"] == "json_schema"
    assert "max_completion_tokens" in last
    print("openai calls:", len(comp.calls), "-> adapted, strict json_schema used")


if __name__ == "__main__":
    test_parsers(); test_odd_output(); test_openai_adaptation()
    print("ROBUSTNESS TESTS PASSED")
