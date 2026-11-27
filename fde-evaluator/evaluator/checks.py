"""Deterministic evidence: run files offline, diff against starter, duplicates, secrets."""
import difflib
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .ingest import IMAGE_EXT, canonical_name, read_text

SECRET_PATTERNS = [
    re.compile(r"sk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}"),
    re.compile(r"(?i)(api[_-]?key|secret|token)\s*[=:]\s*['\"]?([A-Za-z0-9_\-]{24,})"),
]
FORBIDDEN_NAMES = {".env"}
FORBIDDEN_EXT = {".db", ".sqlite", ".sqlite3"}
FORBIDDEN_DIRS = {"node_modules", ".venv", "venv", "dist"}


def _strip_suffix_noise(name: str, starter_names):
    """Match learner file to a starter file even with date/name suffixes."""
    name = canonical_name(name)
    if name in starter_names:
        return name
    stem = Path(name).stem
    for s in starter_names:
        if stem.startswith(Path(s).stem):
            return s
    return None


def normalise_code(text: str) -> str:
    text = re.sub(r'"""[\s\S]*?"""', "", text)
    text = re.sub(r"#.*", "", text)
    return re.sub(r"\s+", "", text)


def run_python(path: Path, timeout: int, pass_marker: str) -> dict:
    """Run one learner file in a throwaway folder with a minimal environment.

    No API keys or app secrets are passed to the child process.
    """
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / path.name
        shutil.copy(path, target)
        for sib in path.parent.iterdir():  # copy small data files next to it
            if sib.is_file() and sib.suffix.lower() in {".csv", ".json", ".txt"} \
                    and sib.stat().st_size < 5_000_000:
                shutil.copy(sib, Path(tmp) / sib.name)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": tmp,
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
        try:
            proc = subprocess.run([sys.executable, "-I", target.name], cwd=tmp, env=env,
                                  capture_output=True, text=True, timeout=timeout)
            out = (proc.stdout or "") + (proc.stderr or "")
            code = proc.returncode
        except subprocess.TimeoutExpired:
            out, code = f"TIMEOUT after {timeout}s", -1
    lines = [ln for ln in out.strip().splitlines() if ln.strip()]
    ok_text = pass_marker.lower() in out.lower() or re.search(r"all\s+(\d+\s+)?checks\s+passed", out, re.I)
    return {"passed": bool(ok_text) and code == 0,
            "exit_code": code, "last_line": lines[-1][:200] if lines else "",
            "output_tail": "\n".join(lines[-40:])[:4000]}


def diff_against_starter(starter_text: str, learner_text: str, max_lines: int = 160):
    a = starter_text.replace("\r", "").splitlines()
    b = learner_text.replace("\r", "").splitlines()
    diff = [ln for ln in difflib.unified_diff(a, b, "starter", "learner", n=1, lineterm="")]
    changed = sum(1 for ln in diff if ln[:1] in "+-" and not ln.startswith(("+++", "---")))
    return changed, "\n".join(diff[:max_lines])


def scan_security(learner) -> list:
    flags = []
    for p in learner.files:
        rel = p.relative_to(learner.root)
        if p.name in FORBIDDEN_NAMES or p.suffix.lower() in FORBIDDEN_EXT:
            flags.append(f"Forbidden file committed: {rel}")
        if p.suffix.lower() in IMAGE_EXT or p.stat().st_size > 1_000_000:
            continue
        text = read_text(p)
        for pat in SECRET_PATTERNS:
            m = pat.search(text)
            if m:
                val = m.group(m.lastindex or 0)
                if not re.search(r"(?i)replace|your|xxx|example|dummy|test|placeholder", val):
                    # Never store or show the key itself.
                    flags.append(f"Possible real secret in {rel} (length {len(val)}) – ask learner to revoke")
                break
    for d in {part for p in learner.files for part in p.relative_to(learner.root).parts}:
        if d in FORBIDDEN_DIRS:
            flags.append(f"Forbidden folder committed: {d}/")
    return sorted(set(flags))


def collect_evidence(learners, starter, timeout=30, pass_marker="All checks passed",
                     run_code=True, progress=None):
    starter_names = set(starter.files)
    evidence = {}
    norm_hashes = {}  # starter file -> {hash: [learners]}
    for i, lr in enumerate(learners):
        if progress:
            progress(i / max(1, len(learners)), f"Checking {lr.name}")
        ev = {"name": lr.name, "exercises": {}, "other_files": [], "docs": {},
              "screenshots": 0, "security": scan_security(lr)}
        for p in lr.files:
            rel = str(p.relative_to(lr.root))
            if p.suffix.lower() in IMAGE_EXT:
                ev["screenshots"] += 1
                continue
            match = _strip_suffix_noise(p.name, starter_names) if p.suffix == ".py" else None
            if match:
                text = read_text(p)
                changed, diff = diff_against_starter(starter.files[match], text)
                item = {"file": rel, "changed_lines": changed, "unmodified": changed == 0,
                        "diff": diff}
                if run_code:
                    item["run"] = run_python(p, timeout, pass_marker)
                ev["exercises"][match] = item
                h = hashlib.md5(normalise_code(text).encode()).hexdigest()
                norm_hashes.setdefault(match, {}).setdefault(h, []).append(lr.name)
            else:
                ev["other_files"].append(rel)
                if p.suffix.lower() in {".md", ".txt"} and len(ev["docs"]) < 8:
                    ev["docs"][rel] = read_text(p)[:6000]
        evidence[lr.name] = ev
    # Identical normalised code across learners (ignore unmodified starter copies).
    for fname, groups in norm_hashes.items():
        starter_hash = hashlib.md5(normalise_code(starter.files[fname]).encode()).hexdigest()
        for h, names in groups.items():
            if len(names) > 1 and h != starter_hash:
                for n in names:
                    others = ", ".join(x for x in names if x != n)
                    evidence[n]["security"].append(
                        f"{fname}: code identical to {others} (comments/whitespace ignored) – verify originality")
    if progress:
        progress(1.0, "Checks complete")
    return evidence


def evidence_summary_rows(evidence):
    rows = []
    for name, ev in evidence.items():
        ex = ev["exercises"]
        run = " | ".join(
            f"{Path(k).stem.split('_')[0]}{Path(k).stem.split('_')[1] if '_' in Path(k).stem else ''}: "
            + ("UNMODIFIED" if v["unmodified"] else ("PASS" if v.get("run", {}).get("passed") else
               ("FAIL" if "run" in v else "not run")))
            for k, v in sorted(ex.items())) or "no matching exercise files"
        rows.append({"Participant": name, "Exercise files": len(ex), "Run result": run,
                     "Other files": len(ev["other_files"]), "Screenshots": ev["screenshots"],
                     "Flags": "; ".join(ev["security"])})
    return rows
