"""Offline end-to-end test with a fake LLM (no API key needed).
Run:  python -m tests.test_pipeline    (from the repo root)"""
from __future__ import annotations

import io
import json
import zipfile

import pandas as pd

from evaluator.engine import EvalSettings, Evaluator, apply_cap
from evaluator.extractors import split_bulk_zip
from evaluator.report import build_report
from evaluator.rubric import Criterion, load_rubric_file

NB = {"cells": [
    {"cell_type": "markdown", "source": ["# Churn model"], "metadata": {}},
    {"cell_type": "code", "execution_count": 2, "metadata": {}, "outputs": [],
     "source": ["from sklearn.model_selection import train_test_split\n",
                "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)\n"]},
    {"cell_type": "code", "execution_count": 1, "metadata": {},
     "outputs": [{"output_type": "error", "ename": "NameError", "evalue": "name 'X' is not defined", "traceback": []}],
     "source": ["model.fit(X_train, y_train)\nprint(accuracy_score(y_test, model.predict(X_test)))"]},
], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}

SETTINGS_PY = "DEBUG = True\nSECRET_KEY = 'abcdefghijklmnop'\nALLOWED_HOSTS = ['*']\nINSTALLED_APPS=['django.contrib.admin']\n"
VIEWS_PY = "from django.shortcuts import render\nfrom .models import Book\n\ndef detail(request, pk):\n    b = Book.objects.get(pk=pk)\n    return render(request, 'd.html', {'b': b})\n"


def make_bulk_zip() -> bytes:
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("proj/settings.py", SETTINGS_PY)
        z.writestr("proj/views.py", VIEWS_PY)
        z.writestr("proj/templates/d.html", "<h1>{{ b.title }}</h1>")
    xl = io.BytesIO()
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_excel(xl, index=False)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("submissions/Alice/churn.ipynb", json.dumps(NB))
        z.writestr("submissions/Alice/utils.py", "import os, sys, json\n\ndef f(x):\n    try:\n        return 1/x\n    except:\n        pass\n")
        z.writestr("submissions/Alice/__pycache__/x.pyc", b"\x00\x01")
        z.writestr("submissions/Bob.zip", inner.getvalue())
        z.writestr("submissions/Carol/report.html", "<html><body><h1>Results</h1><p>Accuracy 0.91 with RandomForest</p></body></html>")
        z.writestr("submissions/Carol/results.xlsx", xl.getvalue())
        z.writestr("submissions/Carol/config.json", json.dumps({"model": "rf", "n": 100}))
        z.writestr("submissions/Dave/photo.png", b"\x89PNG\x00\x00")
        z.writestr("submissions/Eve_recipe.txt", "How to bake a chocolate cake: flour, sugar, eggs.")
        z.writestr("submissions/../evil.py", "print('zip slip')")
    return buf.getvalue()


class FakeClient:
    """Returns over-generous scores; one criterion has a fabricated quote."""

    def complete_json(self, system, user, schema, tool_name="submit"):
        content = user.split("### SUBMISSION CONTENT", 1)[1]
        lines = [l.strip() for l in content.splitlines() if len(l.strip()) > 12 and "=====" not in l]
        real = lines[0] if lines else "nothing"
        irrelevant = "chocolate cake" in content
        crit = json.loads(user.split("## RUBRIC (score every criterion; never exceed max_marks)", 1)[1]
                          .split("## DATASET", 1)[0])
        items = []
        for i, c in enumerate(crit):
            quote = "this text is definitely not in the submission xyz" if i == 1 else real
            items.append({"criterion": c["name"], "score": c["max_marks"] * 0.97, "max_marks": c["max_marks"],
                          "level": "Excellent", "justification": "test", "evidence": [{"file": "f", "quote": quote}]})
        return {"relevance": {"is_relevant": not irrelevant, "reason": "test"}, "detected_type": "test",
                "criteria": items, "strengths": ["s1"], "areas_of_improvement": ["i1", "i2"],
                "small_mistakes": [{"file": "a.py", "location": "L1", "issue": "x", "fix": "y"}],
                "integrity_flags": [], "overall_comment": "ok", "confidence": "High"}


def main():
    subs = split_bulk_zip("bulk.zip", make_bulk_zip())
    names = [s.participant for s in subs]
    print("Participants:", names)
    assert names == ["Alice", "Bob", "Carol", "Dave", "Eve_recipe"], names
    assert not any("evil" in f.path for s in subs for f in s.files), "zip-slip not blocked"
    alice = subs[0]
    assert all("__pycache__" not in f.path for f in alice.files)

    rub_df = pd.DataFrame({"Criteria": ["Correctness", "Code quality", "Documentation"],
                           "Max Marks": [50, 30, 20], "Description": ["a", "b", "c"]})
    b = io.BytesIO()
    rub_df.to_excel(b, index=False)
    crit, _ = load_rubric_file("r.xlsx", b.getvalue())
    assert [c.max_marks for c in crit] == [50, 30, 20]

    s = EvalSettings()
    assert apply_cap(100, s) == 85 and apply_cap(50, s) == 50 and apply_cap(80, s) < 85
    ev = Evaluator(FakeClient(), crit, "Build a churn model", settings=s)
    results = [ev.evaluate(x) for x in subs]
    for r in results:
        print(f"{r.participant:12s} final={r.final_score:5.1f} raw={r.raw_total_pct:5.1f} grade={r.grade:18s} "
              f"status={r.status} flags={len(r.review_flags)} static={len(r.static_findings)}")
        assert r.final_score <= 85
    by = {r.participant: r for r in results}
    assert by["Dave"].status == "EMPTY" and by["Dave"].final_score == 0
    assert by["Eve_recipe"].final_score <= 10
    assert any("SECRET_KEY" in f for f in by["Bob"].static_findings)
    assert any("out of order" in f for f in by["Alice"].static_findings)
    assert any("evidence not found" in f for f in by["Alice"].review_flags)
    for f in by["Alice"].static_findings + by["Bob"].static_findings:
        print("   -", f)

    xlsx = build_report(results, crit, s, "fake", "Test")
    open("/tmp/test_report.xlsx", "wb").write(xlsx)
    xl = pd.ExcelFile(io.BytesIO(xlsx))
    print("Sheets:", xl.sheet_names)
    print(pd.read_excel(xl, "Summary").iloc[:, :8].to_string())
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
