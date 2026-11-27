"""Evaluation engine: prompt → LLM → deterministic guardrails → final scores."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from .extractors import Submission
from .llm import LLMClient
from .prompts import (EVAL_SCHEMA, GENERATE_RUBRIC_SYSTEM, RUBRIC_SCHEMA, RUBRIC_SYSTEM,
                      SYSTEM_PROMPT, USER_TEMPLATE)
from .rubric import Criterion
from .static_checks import run_static_checks


@dataclass
class EvalSettings:
    score_cap: float = 85.0            # nobody gets above this (out of 100)
    cap_mode: str = "compress"         # "compress" keeps ranking among top performers | "hard"
    compress_knee: float = 60.0        # scores above the knee are compressed toward the cap
    irrelevant_cap_pct: float = 10.0   # irrelevant submission max (% of total)
    unverified_cap_pct: float = 40.0   # criterion max % when evidence can't be found in the submission
    char_budget: int = 120_000
    runs: int = 1                      # >1 = run multiple times and average (consistency)
    track: str = "Auto-detect"
    extra_instructions: str = ""


@dataclass
class CriterionResult:
    name: str
    max_marks: float
    raw_score: float
    final_score: float = 0.0
    level: str = ""
    justification: str = ""
    evidence: str = ""
    verified: bool = True


@dataclass
class EvalResult:
    participant: str
    criteria: list[CriterionResult] = field(default_factory=list)
    raw_total_pct: float = 0.0
    final_score: float = 0.0
    grade: str = ""
    relevant: bool = True
    relevance_reason: str = ""
    detected_type: str = ""
    strengths: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    small_mistakes: list[dict] = field(default_factory=list)
    integrity_flags: list[str] = field(default_factory=list)
    review_flags: list[str] = field(default_factory=list)
    overall_comment: str = ""
    confidence: str = ""
    static_findings: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    status: str = "OK"
    error: str = ""


def grade_band(score: float) -> str:
    if score >= 80:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 55:
        return "Satisfactory"
    if score >= 40:
        return "Needs Improvement"
    return "Unsatisfactory"


def apply_cap(raw_pct: float, s: EvalSettings) -> float:
    cap = s.score_cap
    if raw_pct <= 0:
        return 0.0
    if s.cap_mode == "hard":
        return min(raw_pct, cap)
    knee = min(s.compress_knee, cap)
    if raw_pct <= knee:
        return raw_pct
    # linear compression: knee -> knee, 100 -> cap
    return knee + (raw_pct - knee) * (cap - knee) / (100 - knee)


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip().lower()


def verify_quote(quote: str, haystack_norm: str) -> bool:
    q = _norm(quote).strip(" .…'\"`")
    if len(q) < 6:
        return False
    if q in haystack_norm:
        return True
    q = q[:200]
    # fuzzy match on a sliding window (LLMs sometimes tweak whitespace/quotes)
    return fuzz.partial_ratio(q, haystack_norm) >= 88 if len(haystack_norm) < 400_000 else False


def _match_criterion(name: str, llm_items: list[dict]) -> dict | None:
    best, best_score = None, 0
    for it in llm_items:
        sc = fuzz.token_set_ratio(name.lower(), str(it.get("criterion", "")).lower())
        if sc > best_score:
            best, best_score = it, sc
    return best if best_score >= 70 else None


class Evaluator:
    def __init__(self, client: LLMClient, criteria: list[Criterion], problem: str,
                 dataset: str = "", solution: str = "", settings: EvalSettings | None = None):
        self.client = client
        self.criteria = criteria
        self.problem = problem
        self.dataset = dataset
        self.solution = solution
        self.s = settings or EvalSettings()

    # ------------------------------------------------------------ prompt
    def _build_prompt(self, sub: Submission, static: list[str]) -> tuple[str, str]:
        content, truncated = sub.build_context(self.s.char_budget)
        rubric = json.dumps([c.to_dict() for c in self.criteria], indent=2)
        user = USER_TEMPLATE.format(
            problem=self.problem.strip() or "(not provided)",
            rubric=rubric,
            dataset=self.dataset.strip()[:15000] or "(not provided)",
            solution=self.solution.strip()[:40000] or "(not provided)",
            track=self.s.track,
            extra=self.s.extra_instructions.strip() or "(none)",
            participant=sub.participant,
            tree=sub.file_tree or "(empty)",
            static="\n".join(f"- {x}" for x in static) or "(none)",
            warnings="\n".join(f"- {w}" for w in sub.warnings) or "(none)",
            trunc_note=" (TRUNCATED – very large submission)" if truncated else "",
            content=content or "(no readable content)",
        )
        return user, content

    # ------------------------------------------------------------ main
    def evaluate(self, sub: Submission) -> EvalResult:
        res = EvalResult(participant=sub.participant, files=[f.path for f in sub.files])
        res.static_findings = run_static_checks(sub)

        if not sub.readable_files():
            res.status = "EMPTY"
            res.relevant = False
            res.relevance_reason = "No readable content in submission."
            res.criteria = [CriterionResult(c.name, c.max_marks, 0, 0, "Missing",
                                            "Nothing could be read from the submission.") for c in self.criteria]
            res.review_flags = sub.warnings + ["Empty/unreadable submission – scored 0. Check manually."]
            res.improvements = ["Submit the actual solution files (.py/.ipynb/.zip) – nothing readable was found."]
            res.grade = grade_band(0)
            return res

        user, content = self._build_prompt(sub, res.static_findings)
        runs = []
        for _ in range(max(1, self.s.runs)):
            runs.append(self.client.complete_json(SYSTEM_PROMPT, user, EVAL_SCHEMA, "submit"))
        primary = runs[0]

        hay = _norm(content)
        crit_results: list[CriterionResult] = []
        for c in self.criteria:
            scores, items = [], []
            for r in runs:
                it = _match_criterion(c.name, r.get("criteria", []) or [])
                if it:
                    items.append(it)
                    try:
                        scores.append(float(it.get("score", 0)))
                    except (TypeError, ValueError):
                        scores.append(0.0)
            if not items:
                crit_results.append(CriterionResult(c.name, c.max_marks, 0, level="Missing",
                                                    justification="Model did not return a score for this criterion.",
                                                    verified=False))
                res.review_flags.append(f"'{c.name}': no score returned – set to 0, review manually.")
                continue
            it = items[0]
            raw = sum(scores) / len(scores)
            if len(scores) > 1 and (max(scores) - min(scores)) > 0.2 * c.max_marks:
                res.review_flags.append(f"'{c.name}': inconsistent across runs ({min(scores)}–{max(scores)}).")
            raw = max(0.0, min(raw, c.max_marks))

            # evidence verification – blocks hallucinated/irrelevant scores
            evid = it.get("evidence") or []
            ev_txt, verified = [], False
            for e in evid[:3]:
                q = str(e.get("quote", ""))
                ok = verify_quote(q, hay)
                verified = verified or ok
                ev_txt.append(f"[{e.get('file', '?')}] {q[:160]}{'' if ok else '  (⚠ not found)'}")
            if raw > 0 and not verified:
                limit = c.max_marks * self.s.unverified_cap_pct / 100
                if raw > limit:
                    res.review_flags.append(
                        f"'{c.name}': evidence not found in submission – score reduced {raw:.1f}→{limit:.1f}.")
                    raw = limit
            crit_results.append(CriterionResult(
                name=c.name, max_marks=c.max_marks, raw_score=round(raw, 2),
                level=str(it.get("level", "")), justification=str(it.get("justification", "")),
                evidence="\n".join(ev_txt), verified=verified or raw == 0))

        total_max = sum(c.max_marks for c in self.criteria) or 1
        raw_pct = sum(c.raw_score for c in crit_results) / total_max * 100

        rel = primary.get("relevance") or {}
        res.relevant = bool(rel.get("is_relevant", True))
        res.relevance_reason = str(rel.get("reason", ""))
        if not res.relevant and raw_pct > self.s.irrelevant_cap_pct:
            factor = self.s.irrelevant_cap_pct / raw_pct
            for cr in crit_results:
                cr.raw_score = round(cr.raw_score * factor, 2)
            raw_pct = self.s.irrelevant_cap_pct
            res.review_flags.append("Submission judged NOT RELEVANT to the problem statement – capped. Verify manually.")

        final_pct = apply_cap(raw_pct, self.s)
        factor = (final_pct / raw_pct) if raw_pct > 0 else 0
        for cr in crit_results:
            cr.final_score = round(cr.raw_score * factor * 2) / 2  # round to 0.5
        # make criterion sum consistent with final (rounding drift)
        res.criteria = crit_results
        res.raw_total_pct = round(raw_pct, 1)
        res.final_score = round(min(sum(c.final_score for c in crit_results) / total_max * 100, self.s.score_cap), 1)
        res.grade = grade_band(res.final_score)

        res.detected_type = str(primary.get("detected_type", ""))
        res.strengths = [str(x) for x in primary.get("strengths", [])][:6]
        res.improvements = [str(x) for x in primary.get("areas_of_improvement", [])][:8]
        res.small_mistakes = [m for m in primary.get("small_mistakes", []) if isinstance(m, dict)][:15]
        res.integrity_flags = [str(x) for x in primary.get("integrity_flags", [])]
        res.overall_comment = str(primary.get("overall_comment", ""))
        res.confidence = str(primary.get("confidence", ""))
        if res.confidence == "Low":
            res.review_flags.append("Model confidence LOW – manual review recommended.")
        for w in sub.warnings:
            if "TRUNCATED" in w.upper() or "scanned" in w.lower():
                res.review_flags.append(w)
        if sub.build_context(self.s.char_budget)[1]:
            res.review_flags.append("Submission larger than context budget – some files truncated.")
        return res


# ------------------------------------------------------------ rubric helpers
def structure_rubric(client: LLMClient, raw_text: str) -> list[Criterion]:
    out = client.complete_json(RUBRIC_SYSTEM, raw_text[:30000], RUBRIC_SCHEMA, "rubric")
    return [Criterion(c["name"], float(c["max_marks"]), c.get("description", "")) for c in out.get("criteria", [])]


def generate_rubric(client: LLMClient, problem: str) -> list[Criterion]:
    out = client.complete_json(GENERATE_RUBRIC_SYSTEM, f"PROBLEM STATEMENT:\n{problem[:30000]}",
                               RUBRIC_SCHEMA, "rubric")
    return [Criterion(c["name"], float(c["max_marks"]), c.get("description", "")) for c in out.get("criteria", [])]
