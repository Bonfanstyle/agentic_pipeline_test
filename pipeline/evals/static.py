"""Static analysis of a generated project: linter, security scanner, dependency audit.

Informational only - it never blocks a candidate and never raises. Each tool reports one of
  ok           - ran, found nothing
  issues       - ran, found something (count + a few examples)
  unavailable  - not installed, no network, timed out... (says why, so a missing tool isn't read
                 as a clean bill of health)
The result is a plain dict so it can live in the checkpointed graph state."""

import json
import subprocess
import sys
from pathlib import Path

TOOL_TIMEOUT_SECONDS = 60
MAX_EXAMPLES = 3


def _run(command: list[str] | str, cwd: Path, shell: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        command, cwd=str(cwd), capture_output=True, text=True, timeout=TOOL_TIMEOUT_SECONDS, shell=shell, encoding="utf-8", errors="replace"
    )


def _result(name: str, status: str, issues: int = 0, detail: str = "") -> dict:
    return {"name": name, "status": status, "issues": issues, "detail": detail}


def _unavailable(name: str, why: str) -> dict:
    return _result(name, "unavailable", detail=why)


def _ruff(workspace_dir: Path, python: str) -> dict:
    try:
        # E9 (syntax/runtime errors) and F (pyflakes: undefined names, unused imports...) only:
        # the default rule set drifts between ruff versions and adds style noise (import sorting).
        proc = _run(
            [python, "-m", "ruff", "check", "--select", "E9,F", "--output-format", "json", "--no-cache", "."], workspace_dir
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _unavailable("ruff", str(exc)[:120])
    if "No module named" in proc.stderr:
        return _unavailable("ruff", "non installe (pip install ruff)")
    try:
        findings = json.loads(proc.stdout or "[]")
    except json.JSONDecodeError:
        return _unavailable("ruff", f"sortie illisible: {proc.stderr.strip()[:120]}")
    if not findings:
        return _result("ruff", "ok")
    examples = [f"{Path(f['filename']).name}:{f['location']['row']} {f['code']} {f['message']}" for f in findings[:MAX_EXAMPLES]]
    return _result("ruff", "issues", len(findings), "; ".join(examples))


def _bandit(workspace_dir: Path, python: str) -> dict:
    try:
        proc = _run(
            [python, "-m", "bandit", "-r", ".", "-f", "json", "-q", "--exclude", "./.venv,./venv,./node_modules,./test,./tests"],
            workspace_dir,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _unavailable("bandit", str(exc)[:120])
    if "No module named" in proc.stderr:
        return _unavailable("bandit", "non installe (pip install bandit)")
    try:
        findings = json.loads(proc.stdout or "{}").get("results", [])
    except json.JSONDecodeError:
        return _unavailable("bandit", f"sortie illisible: {proc.stderr.strip()[:120]}")
    if not findings:
        return _result("bandit", "ok")
    examples = [f"{Path(f['filename']).name}:{f['line_number']} [{f['issue_severity']}] {f['issue_text']}" for f in findings[:MAX_EXAMPLES]]
    return _result("bandit", "issues", len(findings), "; ".join(examples))


def _npm_audit(workspace_dir: Path) -> dict:
    # shell=True: on Windows npm is npm.cmd, which a bare exec can't launch.
    try:
        proc = _run("npm audit --json", workspace_dir, shell=True)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _unavailable("npm audit", str(exc)[:120])
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return _unavailable("npm audit", f"sortie illisible: {proc.stderr.strip()[:120]}")
    if "error" in data:  # no lockfile, no network...
        return _unavailable("npm audit", str(data["error"].get("summary") or data["error"])[:150])
    counts = data.get("metadata", {}).get("vulnerabilities", {})
    total = counts.get("total", sum(counts.get(k, 0) for k in ("info", "low", "moderate", "high", "critical")))
    if not total:
        return _result("npm audit", "ok")
    breakdown = ", ".join(f"{counts[k]} {k}" for k in ("critical", "high", "moderate", "low", "info") if counts.get(k))
    return _result("npm audit", "issues", total, breakdown)


def run_static_analysis(workspace_dir: Path, ecosystem: str, python: str = sys.executable) -> dict:
    """`ecosystem` is graph._detect_ecosystem's output. `python` is the interpreter that has (or
    lacks) ruff/bandit - injectable so it can be tested without touching the pipeline's own env."""
    tools: list[dict] = []
    try:
        if ecosystem == "python":
            tools = [_ruff(workspace_dir, python), _bandit(workspace_dir, python)]
        elif ecosystem == "node":
            tools = [_npm_audit(workspace_dir)]
    except Exception as exc:  # informational: never let this take a candidate down
        tools.append(_unavailable("analyse statique", str(exc)[:150]))
    return {"tools": tools, "total_issues": sum(t["issues"] for t in tools)}
