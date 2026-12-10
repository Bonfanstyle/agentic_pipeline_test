import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from pipeline.agents import (
    DevPlan,
    DOCKERFILE_SYSTEM_PROMPT,
    PLAN_DEV_SYSTEM_PROMPT,
    PLAN_TEST_SYSTEM_PROMPT,
    RAW_CONTENT_SYSTEM_PROMPT,
    REPAIR_SYSTEM_PROMPT,
    SHELL_STEP_SYSTEM_PROMPT,
    TestPlan,
    WRITE_FILE_SYSTEM_PROMPT,
    run_analysis,
    run_llm_json,
    run_llm_text,
    run_review,
    run_single_tool_step,
)
from pipeline.config import (
    ACCEPTANCE_ENABLED,
    ACCEPTANCE_MIN_SCORE,
    ACCEPTANCE_MODE,
    MAX_AUTO_RETRIES,
    MODELS,
    WORKSPACES_DIR,
)
from pipeline.evals.acceptance import load_or_generate_scenarios, run_acceptance
from pipeline.evals.deploy import check_service_health
from pipeline.evals.static import run_static_analysis
from pipeline.state import CandidateResult, PipelineState
from pipeline.tools import list_workspace_files, make_workspace_tools


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "projet"


def analyze_node(state: PipelineState) -> dict:
    summary = run_analysis(state["spec_text"])
    match = re.search(r"PROJECT_SLUG:\s*(\S+)", summary)
    project_name = _slugify(match.group(1)) if match else _slugify(Path(state["spec_path"]).stem)
    return {"requirements_summary": summary, "project_name": project_name}


def acceptance_plan_node(state: PipelineState) -> dict:
    """Turn the spec's acceptance criteria into HTTP scenarios once, here, so every candidate is
    judged by the same checks and none of them ever sees or writes those checks."""
    if not ACCEPTANCE_ENABLED:
        return {"acceptance_scenarios": []}
    scenarios, path = load_or_generate_scenarios(state["spec_path"], state["spec_text"], state["requirements_summary"])
    return {"acceptance_scenarios": scenarios, "acceptance_scenarios_file": str(path)}


def _syntax_check(workspace_dir: Path, paths: list[str]) -> list[str]:
    """Cheap, deterministic sanity check on each written file - no model involved, so it can't be
    fooled the way an LLM asked to grade its own work can. Catches truncated/invalid content
    (e.g. a JSON blob saved as .js, or a file cut off mid-object) with certainty rather than
    judgment."""
    issues = []
    for rel_path in paths:
        path = workspace_dir / rel_path
        if not path.exists():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".json":
                json.loads(path.read_text(encoding="utf-8"))
            elif suffix in (".js", ".mjs", ".cjs"):
                result = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True, timeout=30)
                if result.returncode != 0:
                    issues.append(f"{rel_path}: erreur de syntaxe JS - {result.stderr.strip()[:300]}")
            elif suffix == ".py":
                # Use this interpreter explicitly - a bare "python" can resolve to the Windows
                # Store app-execution-alias stub on machines without a "real" python on PATH,
                # which can hang waiting on an interactive prompt instead of running py_compile.
                result = subprocess.run(
                    [sys.executable, "-m", "py_compile", str(path)], capture_output=True, text=True, timeout=30
                )
                if result.returncode != 0:
                    issues.append(f"{rel_path}: erreur de syntaxe Python - {result.stderr.strip()[:300]}")
        except json.JSONDecodeError as exc:
            issues.append(f"{rel_path}: JSON invalide - {exc}")
        except Exception as exc:
            issues.append(f"{rel_path}: verification de syntaxe impossible - {exc}")
    return issues


_JS_EXTENSIONS = (".js", ".mjs", ".cjs")
_REQUIRE_PATTERN = re.compile(r"require\(\s*(['\"])(\.\.?/[^'\"]+)\1\s*\)")


def _resolve_js_require(from_dir: Path, rel_import: str) -> Path | None:
    """A simplified version of Node's CommonJS resolution for a relative require: try the exact
    path, each known extension, and index files in a matching directory."""
    candidate = from_dir / rel_import
    attempts = [candidate] + [candidate.with_name(candidate.name + ext) for ext in _JS_EXTENSIONS]
    attempts += [candidate / f"index{ext}" for ext in _JS_EXTENSIONS]
    for attempt in attempts:
        if attempt.is_file():
            return attempt
    return None


def _find_js_files_by_basename(workspace_dir: Path, rel_import: str) -> list[Path]:
    # A glob like "authors.*" isn't anchored on the dot: it also matches "authors.test.js" (the
    # very file doing the require), which manufactured a false "ambiguous import" on a real run.
    # Matching on Path.stem (which only strips the LAST extension) avoids that collision.
    stem = Path(rel_import).stem
    return [
        p for p in workspace_dir.rglob("*")
        if p.is_file() and p.stem == stem and p.suffix in _JS_EXTENSIONS and "node_modules" not in p.parts
    ]


def _find_js_dirs_by_basename(workspace_dir: Path, rel_import: str) -> list[Path]:
    basename = Path(rel_import).name
    return [p for p in workspace_dir.rglob(basename) if p.is_dir() and "node_modules" not in p.parts]


def _ensure_barrel_index(dir_path: Path) -> None:
    """Node doesn't auto-generate a barrel for a directory require - if the model requires a
    whole directory (e.g. './models') without ever writing that directory's index.js, it's a
    guaranteed MODULE_NOT_FOUND at runtime even though every individual file inside is fine
    (observed on a real run: 'const models = require(./models)' with no models/index.js).
    Generate the unsurprising, conventional shape instead of guessing at intent: re-export every
    sibling module keyed by its own filename."""
    if any((dir_path / f"index{ext}").exists() for ext in _JS_EXTENSIONS):
        return
    siblings = sorted(p for p in dir_path.glob("*.js") if p.stem.lower() != "index")
    if not siblings:
        return
    lines = ["module.exports = {"] + [f"  {p.stem}: require('./{p.stem}')," for p in siblings] + ["};"]
    (dir_path / "index.js").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _check_and_fix_imports(workspace_dir: Path, rel_path: str) -> list[str]:
    """node --check only parses syntax, it never resolves requires - a well-formed but wrong
    relative path (e.g. a test file importing './routes/authors' when it actually lives one
    directory below the code it imports, so it should be '../routes/authors') passes syntax
    check and only blows up at runtime as MODULE_NOT_FOUND (observed on a real run). Resolve
    every relative require deterministically against the real file tree, and auto-correct it
    when exactly one matching file/directory exists in the workspace, instead of trusting a
    small model to compute '../' by hand or to remember to write a barrel index.js."""
    path = workspace_dir / rel_path
    if path.suffix.lower() not in _JS_EXTENSIONS or not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    issues: list[str] = []
    changed = False

    def _replace(match: re.Match) -> str:
        nonlocal changed
        quote, rel_import = match.group(1), match.group(2)
        if _resolve_js_require(path.parent, rel_import) is not None:
            return match.group(0)

        direct_dir = path.parent / rel_import
        if direct_dir.is_dir():
            _ensure_barrel_index(direct_dir)
            return match.group(0)

        file_candidates = _find_js_files_by_basename(workspace_dir, rel_import)
        dir_candidates = _find_js_dirs_by_basename(workspace_dir, rel_import)
        if len(file_candidates) == 1 and not dir_candidates:
            new_rel = Path(os.path.relpath(file_candidates[0], path.parent)).as_posix()
            new_rel = re.sub(r"\.(js|mjs|cjs)$", "", new_rel)
            if not new_rel.startswith("."):
                new_rel = f"./{new_rel}"
            changed = True
            return f"require({quote}{new_rel}{quote})"
        if len(dir_candidates) == 1 and not file_candidates:
            _ensure_barrel_index(dir_candidates[0])
            new_rel = Path(os.path.relpath(dir_candidates[0], path.parent)).as_posix()
            if not new_rel.startswith("."):
                new_rel = f"./{new_rel}"
            changed = True
            return f"require({quote}{new_rel}{quote})"

        if file_candidates or dir_candidates:
            issues.append(f"{rel_path}: import ambigu '{rel_import}' (plusieurs correspondances trouvees)")
        else:
            issues.append(f"{rel_path}: import introuvable '{rel_import}' (aucun fichier/dossier correspondant dans le projet)")
        return match.group(0)

    new_text = _REQUIRE_PATTERN.sub(_replace, text)
    if changed:
        path.write_text(new_text, encoding="utf-8")
    return issues


def _check_router_pattern(workspace_dir: Path, rel_path: str) -> list[str]:
    """A routes/*.js file that exports plain named functions instead of an express.Router()
    instance passes syntax check AND the import resolver (app.js can require() it just fine) but
    silently can't be mounted with app.use() - Express does nothing useful with a raw object
    there (observed in practice: routes present, wired, and still unreachable at runtime). Catch
    the shape mismatch deterministically instead of relying on the model to remember the
    convention on every route file it writes."""
    path = workspace_dir / rel_path
    if path.suffix.lower() not in _JS_EXTENSIONS or not path.exists() or "routes" not in path.parts:
        return []
    text = path.read_text(encoding="utf-8")
    router_match = re.search(r"(?:const|let|var)\s+(\w+)\s*=\s*express\.Router\(\s*\)", text)
    if not router_match:
        if re.search(r"(?:module\.exports|exports\.\w+)\s*=\s*\{", text):
            return [
                f"{rel_path}: ce fichier de route exporte un objet de fonctions au lieu d'une "
                "instance de express.Router() - app.use() ne peut pas monter un objet brut comme "
                "routeur, ses routes seraient inaccessibles. Utilise 'const router = "
                "express.Router();', definis les routes avec router.get/post/put/delete, et "
                "termine par 'module.exports = router;'."
            ]
        return []
    router_var = router_match.group(1)
    if re.search(rf"module\.exports\s*=\s*{re.escape(router_var)}\b", text):
        return []
    return [
        f"{rel_path}: la variable '{router_var}' (express.Router()) n'est jamais exportee via "
        f"module.exports - ajoute 'module.exports = {router_var};' a la fin du fichier."
    ]


def _run_deterministic_checks(workspace_dir: Path, path: str) -> list[str]:
    """Everything here is code, not model judgment: fix what can be fixed with certainty (import
    paths), then report whatever's left (syntax errors, broken Router exports, ambiguous/missing
    imports) for the model to repair."""
    import_issues = _check_and_fix_imports(workspace_dir, path)
    router_issues = _check_router_pattern(workspace_dir, path)
    syntax_issues = _syntax_check(workspace_dir, [path])
    return import_issues + router_issues + syntax_issues


_ENTRY_POINT_NAMES = {"app.js", "server.js", "index.js", "main.js", "app.py", "main.py", "main.go"}


def _order_files_entry_point_last(files: list[dict]) -> list[dict]:
    """Write dependency-looking files (routes, models, controllers...) before the entry point,
    so the entry point can be given their real content as context and actually wire against it."""
    return sorted(files, key=lambda f: Path(f.get("path", "")).name.lower() in _ENTRY_POINT_NAMES)


_MANIFEST_NAMES = {
    "package.json", "requirements.txt", "pipfile", "pyproject.toml",
    "go.mod", "cargo.toml", "composer.json", "gemfile",
}


def _detect_ecosystem(stack: str) -> str:
    """Classify the stack into a small set of ecosystems we know well enough to bypass the model
    for foundational, highly standardized commands (install/test). Anything else falls back to
    whatever the model plans, so this stays additive rather than limiting what stacks work."""
    stack_lower = stack.lower()
    if any(k in stack_lower for k in ("python", "django", "flask", "fastapi")):
        return "python"
    if any(k in stack_lower for k in ("node", "express", "javascript", "typescript", "npm")):
        return "node"
    return "other"


# A small model asked to "decide" the install/test command at execution time drifts from its own
# plan (observed: "npm install express mongoose" planned, "npm install" run) or invents a command
# assuming scripts/tools that don't exist (assumed "npm test" script, tried a globally-missing
# "mocha" binary). For ecosystems this standardized, there's really only one sane command - so
# stop asking, and use it deterministically instead of trusting the model to reproduce it exactly.
_ECOSYSTEM_COMMANDS = {
    "node": {"install": "npm install", "test": "node --test"},
    # pytest is added on the fly (not left to the model to remember in requirements.txt) because
    # it accepts plain "assert" test functions without extra boilerplate, unlike unittest.
    "python": {"install": "pip install -r requirements.txt pytest", "test": "python -m pytest"},
}


_KNOWN_NODE_PACKAGES = {
    "express": "express", "mongoose": "mongoose", "mongodb": "mongodb", "cors": "cors",
    "body-parser": "body-parser", "dotenv": "dotenv", "sequelize": "sequelize",
    "sqlite3": "sqlite3", "postgres": "pg", "postgresql": "pg", "axios": "axios",
    "jsonwebtoken": "jsonwebtoken", "bcrypt": "bcrypt", "socket.io": "socket.io",
}


def _parse_packages_from_install_command(install_command: str) -> list[str]:
    """Best-effort extraction of package names the model itself named in its planned install
    command (e.g. 'npm install express mongoose'), so the deterministic package.json we generate
    still reflects what the model actually intended to use - we're just not trusting it to also
    hand-serialize valid JSON for it."""
    if not install_command:
        return []
    head = re.split(r"&&|;", install_command)[0]
    tokens = head.split()
    skip_tokens = {"npm", "install", "i", "add", "--save", "-S", "--save-dev", "-D"}
    return [t for t in tokens if t not in skip_tokens and not t.startswith("-")]


def _guess_node_packages(stack: str, original_install_command: str) -> list[str]:
    packages = list(dict.fromkeys(_parse_packages_from_install_command(original_install_command)))
    seen_lower = {p.lower() for p in packages}
    stack_lower = stack.lower()
    for keyword, pkg in _KNOWN_NODE_PACKAGES.items():
        if keyword in stack_lower and pkg.lower() not in seen_lower:
            packages.append(pkg)
            seen_lower.add(pkg.lower())
    return packages


_KNOWN_PYTHON_PACKAGES = {
    "flask": "Flask", "django": "Django", "fastapi": "fastapi", "uvicorn": "uvicorn",
    "sqlalchemy": "SQLAlchemy", "pymongo": "pymongo", "requests": "requests",
}


def _parse_packages_from_pip_command(install_command: str) -> list[str]:
    if not install_command:
        return []
    head = re.split(r"&&|;", install_command)[0]
    tokens = head.split()
    skip_tokens = {"pip", "pip3", "install", "-r", "--upgrade", "-U"}
    return [t for t in tokens if t not in skip_tokens and not t.startswith("-") and not t.endswith(".txt")]


def _guess_python_packages(stack: str, original_install_command: str) -> list[str]:
    packages = list(dict.fromkeys(_parse_packages_from_pip_command(original_install_command)))
    seen_lower = {p.lower() for p in packages}
    stack_lower = stack.lower()
    for keyword, pkg in _KNOWN_PYTHON_PACKAGES.items():
        if keyword in stack_lower and pkg.lower() not in seen_lower:
            packages.append(pkg)
            seen_lower.add(pkg.lower())
    return packages


def _generate_requirements_txt(packages: list[str]) -> str:
    return "".join(f"{p}\n" for p in packages)


def _detect_entry_point(files: list[dict], ecosystem: str) -> str:
    ext = ".js" if ecosystem == "node" else ".py"
    default = "app.js" if ecosystem == "node" else "app.py"
    match = next(
        (
            f.get("path") for f in files
            if Path(f.get("path", "")).suffix == ext and Path(f.get("path", "")).name.lower() in _ENTRY_POINT_NAMES
        ),
        None,
    )
    return match or default


# Dockerfiles for these two ecosystems are highly standardized - the only real bugs seen so far
# (stale base image needing a newer Node ABI, host node_modules overwriting container-installed
# ones) came from letting the model reinvent this file every run. A fixed template per ecosystem
# removes that variance entirely; anything else still falls back to LLM generation below.
_DOCKERFILE_TEMPLATES = {
    "node": (
        "FROM node:20-alpine\n"
        "WORKDIR /app\n"
        "COPY package.json package-lock.json* ./\n"
        "RUN npm install --omit=dev || npm install\n"
        "COPY . .\n"
        "EXPOSE {port}\n"
        'CMD ["node", "{entry_point}"]\n'
    ),
    "python": (
        "FROM python:3.12-slim\n"
        "WORKDIR /app\n"
        "COPY requirements.txt ./\n"
        "RUN pip install --no-cache-dir -r requirements.txt\n"
        "COPY . .\n"
        "EXPOSE {port}\n"
        'CMD ["python", "{entry_point}"]\n'
    ),
}

_DOCKERIGNORE_BY_ECOSYSTEM = {
    "node": "node_modules\nnpm-debug.log\n.git\n",
    "python": "__pycache__/\n*.pyc\n.venv/\n.git\n",
}


def _generate_package_json(project_name: str, packages: list[str], entry_point: str) -> str:
    """A hand-written package.json from a small model is a recurring source of invalid JSON
    (observed: unescaped/malformed content that survives the write step and then breaks not just
    itself but node's module resolution for EVERY .js file in the project, since node consults
    the nearest package.json to decide CommonJS vs ESM). Build it ourselves: guaranteed-valid
    JSON, dependencies matching what the model itself asked to install, nothing left for the
    model to get wrong."""
    data = {
        "name": _slugify(project_name) or "app",
        "version": "1.0.0",
        "private": True,
        "main": entry_point,
        "scripts": {"start": f"node {entry_point}", "test": "node --test"},
        "dependencies": {pkg: "*" for pkg in packages},
    }
    return json.dumps(data, indent=2) + "\n"


def _ensure_manifest_file(files: list[dict], stack: str) -> list[dict]:
    """The dev plan is explicitly told to always include a dependency manifest, but the model
    occasionally drops it anyway (observed: install then fails on a missing package.json before
    anything else can run). Don't rely on the prompt alone for something this foundational -
    inject a manifest deterministically if the plan is missing one."""
    if any(Path(f.get("path", "")).name.lower() in _MANIFEST_NAMES for f in files):
        return files
    manifest_path = "requirements.txt" if _detect_ecosystem(stack) == "python" else "package.json"
    return files + [
        {
            "path": manifest_path,
            "purpose": f"Fichier de dependances pour la stack '{stack}', listant tous les paquets necessaires au bon fonctionnement du projet.",
        }
    ]


def _format_written_context(written_files: list[tuple[str, str]]) -> str:
    """Render already-written files (real content, not just their planned description) so the
    next file-writing step can see exactly what interface to import/mount instead of guessing."""
    if not written_files:
        return ""
    blocks = "\n\n".join(f"--- {p} ---\n{c}" for p, c in written_files)
    return f"\nFichiers deja ecrits dans ce projet (contenu reel, a utiliser tel quel):\n{blocks}\n"


def _write_file_with_fallback(
    model: str,
    tools: dict,
    workspace_dir: Path,
    stack: str,
    path: str,
    purpose: str,
    context: str = "",
    metrics: dict | None = None,
) -> tuple[bool, str]:
    """Write one file. Prefers a real write_file tool call; if the model can't manage a valid
    call for this specific file after retries (observed repeatedly for JSON manifests like
    package.json), fall back to asking for raw text content and writing it ourselves - same
    result, different mechanism, no loss of generality since we still let the model decide the
    content. `context` carries the real content of files already written in this project, so a
    later file (especially the entry point) can wire against what actually exists instead of a
    vague one-line description of it."""
    ok, _output, _text = run_single_tool_step(
        model,
        WRITE_FILE_SYSTEM_PROMPT.format(stack=stack, path=path, purpose=purpose, context=context),
        tools["write_file"],
        f"Cree le fichier {path} maintenant.",
    )
    if ok and (workspace_dir / path).exists():
        _count(metrics, "files_written")
        return True, "OK"

    content = run_llm_text(
        model, RAW_CONTENT_SYSTEM_PROMPT.format(stack=stack, path=path, purpose=purpose, context=context), f"Contenu de {path}:"
    )
    content = re.sub(r"^```[a-zA-Z]*\n?|```\s*$", "", content.strip()).strip()
    if content:
        tools["write_file"].invoke({"relative_path": path, "content": content})
        if (workspace_dir / path).exists():
            _count(metrics, "files_written")
            _count(metrics, "text_fallbacks")
            return True, "OK (fallback texte brut)"
    _count(metrics, "write_failures")
    return False, "ECHEC (tool call et fallback texte ont tous les deux echoue)"


def _count(metrics: dict | None, key: str, amount: int = 1) -> None:
    if metrics is not None:
        metrics[key] = metrics.get(key, 0) + amount


def _check_and_repair_file(
    model: str, tools: dict, workspace_dir: Path, path: str, max_attempts: int = 2, metrics: dict | None = None
) -> tuple[bool, bool, list[str]]:
    """Run the deterministic syntax check right after a file is written, and if it fails, ask the
    model to fix that exact error immediately - cheaper and more targeted than waiting for the
    full test command to fail and burning an entire dev+test retry cycle on a typo.
    Returns (ok, repair_was_needed, remaining_issues). `metrics` records how much of the result
    is the scaffolding's doing rather than the model's."""
    target = workspace_dir / path
    before = target.read_text(encoding="utf-8", errors="replace") if target.exists() else None
    issues = _run_deterministic_checks(workspace_dir, path)
    if before is not None and target.exists() and target.read_text(encoding="utf-8", errors="replace") != before:
        _count(metrics, "imports_autofixed")  # the only thing the checks rewrite is import paths
    repair_needed = bool(issues)
    if repair_needed:
        _count(metrics, "files_needing_repair")
    attempts = 0
    while issues and attempts < max_attempts:
        _count(metrics, "repair_attempts")
        current_content = tools["read_file"].invoke({"relative_path": path})
        run_single_tool_step(
            model,
            REPAIR_SYSTEM_PROMPT.format(path=path, content=current_content, error="; ".join(issues)),
            tools["write_file"],
            f"Corrige et reecris {path} maintenant.",
        )
        issues = _run_deterministic_checks(workspace_dir, path)
        attempts += 1
    if issues:
        _count(metrics, "repairs_unresolved")
    return not issues, repair_needed, issues


def _run_acceptance_checks(workspace_dir: Path, plan: dict, files: list[dict], scenarios: list[dict]) -> dict:
    """Work out how to start the candidate (same defaults as the deploy step), then hand over to
    the acceptance runner. Stacks we can't start without guessing are reported as not applicable
    rather than failed."""
    ecosystem = _detect_ecosystem(plan.get("stack", ""))
    run_command = plan.get("run_command")
    if not run_command and ecosystem != "other":
        run_command = f"{'node' if ecosystem == 'node' else 'python'} {_detect_entry_point(files, ecosystem)}"
    port = plan.get("port") or {"node": 3000, "python": 8000}.get(ecosystem)
    if not run_command or not port:
        skipped = [{**s, "passed": None, "detail": "commande de lancement ou port inconnu", "skipped": True} for s in scenarios]
        return {"applicable": False, "passed": 0, "total": 0, "score": 1.0, "scenarios": skipped, "server_error": None}
    return run_acceptance(workspace_dir, scenarios, run_command, int(port))


def _apply_acceptance_gate(
    result: CandidateResult, workspace_dir: Path, plan: dict, files: list[dict], scenarios: list[dict] | None
) -> None:
    """The candidate's own tests and the reviewer both passed, but neither checked the spec's
    acceptance criteria against the running service. In advisory mode nothing is blocked, so it
    also runs on candidates that failed earlier (a score for every candidate at the human review);
    enforce keeps the strict order and sends a candidate below the threshold back to dev."""
    if not scenarios or not (result["test_passed"] or ACCEPTANCE_MODE == "advisory"):
        return
    acceptance = _run_acceptance_checks(workspace_dir, plan, files, scenarios)
    result["acceptance"] = acceptance
    if ACCEPTANCE_MODE == "enforce" and acceptance["applicable"] and acceptance["score"] < ACCEPTANCE_MIN_SCORE:
        failures = [s for s in acceptance["scenarios"] if s["passed"] is False]
        lines = [f"- {s['criterion']}\n  -> {s['detail']}" for s in failures]
        report = f"criteres d'acceptation non valides ({acceptance['passed']}/{acceptance['total']}):\n" + "\n".join(lines)
        result["test_passed"] = False
        result["error"] = report
        result["failure_kind"] = "acceptance"
        result["test_summary"] += "\n\n--- Criteres d'acceptation (echec) ---\n" + "\n".join(lines)


def _run_one_candidate(
    model: str,
    project_name: str,
    requirements_summary: str,
    feedback: str | None,
    acceptance_scenarios: list[dict] | None = None,
) -> CandidateResult:
    workspace_dir = WORKSPACES_DIR / project_name / _slugify(model)
    # Each attempt regenerates the full plan from scratch, so a stale file from a previous
    # (failed) attempt must not linger - it can silently corrupt this attempt (e.g. an old,
    # mismatched package.json that never gets rewritten if this attempt's write step fails).
    shutil.rmtree(workspace_dir, ignore_errors=True)
    tools = make_workspace_tools(workspace_dir)

    # Filled in as the run goes (same dict, so it survives a crash midway): how much of this
    # candidate's output needed the scaffolding's help - a model that only gets there through
    # fallbacks, repairs and imposed commands is not the same as one that got there unaided.
    metrics: dict = {
        "files_written": 0, "text_fallbacks": 0, "write_failures": 0, "files_needing_repair": 0,
        "repair_attempts": 0, "repairs_unresolved": 0, "imports_autofixed": 0, "manifest_generated": False,
        "install_command_imposed": False, "test_command_imposed": False,
    }
    result: CandidateResult = {"model": model, "workspace_dir": str(workspace_dir), "process_metrics": metrics}
    t0 = time.monotonic()
    try:
        # --- 1. Plan: one non-agentic call, no tools, just JSON out. ---
        plan_input = requirements_summary
        if feedback:
            plan_input += f"\n\nRetours a corriger par rapport a la tentative precedente:\n{feedback}"
        plan = run_llm_json(model, PLAN_DEV_SYSTEM_PROMPT, plan_input, schema=DevPlan)
        stack = plan.get("stack", "non precisee")
        ecosystem = _detect_ecosystem(stack)
        original_install_command = plan.get("install_command", "")
        files = _ensure_manifest_file(plan.get("files", []), stack)
        # For well-known ecosystems, don't trust the model to reproduce its own planned command
        # faithfully at execution time (observed drift: a different install command than planned,
        # or an invented one assuming scripts/tools that don't exist) - there's one standard
        # command anyway, so use it deterministically and keep the plan record consistent with it.
        deterministic_install = _ECOSYSTEM_COMMANDS.get(ecosystem, {}).get("install")
        if deterministic_install:
            metrics["install_command_imposed"] = original_install_command.strip() != deterministic_install
            plan["install_command"] = deterministic_install
        result["plan"] = plan

        dev_tool_calls = 0
        dev_log = [f"Stack: {stack}", f"Fichiers prevus: {[f.get('path') for f in files]}"]

        # --- 1b. For known ecosystems, generate the dependency manifest ourselves instead of
        # asking the model to hand-write valid JSON/requirements syntax (observed: malformed
        # package.json breaks node's module resolution for every single .js file in the
        # project, not just the manifest itself). ---
        manifest_name = "package.json" if ecosystem == "node" else "requirements.txt" if ecosystem == "python" else None
        if manifest_name:
            manifest_entry = next((f for f in files if Path(f.get("path", "")).name.lower() == manifest_name), None)
            if manifest_entry:
                if ecosystem == "node":
                    entry_point = _detect_entry_point(files, ecosystem)
                    packages = _guess_node_packages(stack, original_install_command)
                    content = _generate_package_json(project_name, packages, entry_point)
                else:
                    packages = _guess_python_packages(stack, original_install_command)
                    content = _generate_requirements_txt(packages)
                tools["write_file"].invoke({"relative_path": manifest_entry["path"], "content": content})
                files = [f for f in files if f is not manifest_entry]
                metrics["manifest_generated"] = True
                dev_tool_calls += 1
                dev_log.append(f"- write {manifest_entry['path']}: OK (genere deterministement, deps: {packages})")

        # --- 2. One write per planned file (real tool call, with a text-generation fallback).
        # Entry-point-looking files (app.js, main.py, ...) are written LAST, with the real
        # content of every already-written file as context, so they can actually wire against
        # the routes/modules that exist instead of guessing at their shape. ---
        written_context: list[tuple[str, str]] = []
        for f in _order_files_entry_point_last(files):
            path = f.get("path")
            context = _format_written_context(written_context)
            ok, status = _write_file_with_fallback(model, tools, workspace_dir, stack, path, f.get("purpose", ""), context, metrics)
            if ok:
                dev_tool_calls += 1
                repaired_ok, repair_needed, remaining_issues = _check_and_repair_file(model, tools, workspace_dir, path, metrics=metrics)
                if not repaired_ok:
                    status = f"{status}, mais erreur de syntaxe persistante: {'; '.join(remaining_issues)}"
                elif repair_needed:
                    status = f"{status} (corrige apres detection d'une erreur de syntaxe)"
                try:
                    written_context.append((path, tools["read_file"].invoke({"relative_path": path})))
                except Exception:
                    pass
            dev_log.append(f"- write {path}: {status}")

        # --- 3. One atomic run_shell call to install dependencies. ---
        install_command = plan.get("install_command")
        if install_command:
            ok, output, _text = run_single_tool_step(
                model,
                SHELL_STEP_SYSTEM_PROMPT.format(command=install_command),
                tools["run_shell"],
                f"Execute cette commande maintenant: {install_command}",
            )
            dev_tool_calls += 1 if ok else 0
            dev_log.append(f"- install ({install_command}): {'OK' if ok else 'ECHEC'}\n{output or ''}")

        result["dev_summary"] = "\n".join(dev_log)
        result["dev_tool_calls"] = dev_tool_calls
        result["dev_seconds"] = round(time.monotonic() - t0, 1)

        if dev_tool_calls == 0:
            result["test_summary"] = "Etape ignoree : aucun fichier n'a ete reellement ecrit."
            result["test_tool_calls"] = 0
            result["test_passed"] = False
            result["error"] = "dev: aucun appel d'outil reel execute (le modele a probablement ecrit du JSON en texte au lieu d'appeler les fonctions)."
            return result

        # --- 4. Test plan: one non-agentic call given the requirements + actual file listing. ---
        t0 = time.monotonic()
        listing = tools["list_dir"].invoke({"relative_path": "."})
        test_plan_input = f"Synthese de besoins:\n{requirements_summary}\n\nStack: {stack}\nFichiers presents:\n{listing}"
        test_plan = run_llm_json(model, PLAN_TEST_SYSTEM_PROMPT, test_plan_input, schema=TestPlan)
        test_files = test_plan.get("test_files", [])
        test_command = _ECOSYSTEM_COMMANDS.get(ecosystem, {}).get("test") or test_plan.get("test_command")
        metrics["test_command_imposed"] = (test_plan.get("test_command") or "").strip() != (test_command or "")

        test_tool_calls = 0
        test_log = [f"Fichiers de test prevus: {[t.get('path') for t in test_files]}", f"Commande de test: {test_command}"]

        for t in test_files:
            path = t.get("path")
            context = _format_written_context(written_context)
            ok, status = _write_file_with_fallback(model, tools, workspace_dir, stack, path, t.get("purpose", ""), context, metrics)
            if ok:
                test_tool_calls += 1
                repaired_ok, repair_needed, remaining_issues = _check_and_repair_file(model, tools, workspace_dir, path, metrics=metrics)
                if not repaired_ok:
                    status = f"{status}, mais erreur de syntaxe persistante: {'; '.join(remaining_issues)}"
                elif repair_needed:
                    status = f"{status} (corrige apres detection d'une erreur de syntaxe)"
                try:
                    written_context.append((path, tools["read_file"].invoke({"relative_path": path})))
                except Exception:
                    pass
            test_log.append(f"- write {path}: {status}")

        # --- 5. Run tests: pass/fail comes from the REAL exit code, never from the model's claim. ---
        test_passed = False
        if test_command:
            ok, output, _text = run_single_tool_step(
                model,
                SHELL_STEP_SYSTEM_PROMPT.format(command=test_command),
                tools["run_shell"],
                f"Execute cette commande maintenant: {test_command}",
            )
            test_tool_calls += 1 if ok else 0
            test_log.append(f"- execution ({test_command}): {'OK' if ok else 'ECHEC'}\n{output or ''}")
            if ok and output:
                exit_match = re.search(r"exit code:\s*(-?\d+)", output)
                test_passed = bool(exit_match and exit_match.group(1) == "0")
                mem_match = re.search(r"peak memory:\s*([\d.]+)\s*MB", output)
                if mem_match:
                    result["test_peak_memory_mb"] = float(mem_match.group(1))

        result["test_seconds"] = round(time.monotonic() - t0, 1)
        result["test_summary"] = "\n".join(test_log)
        result["test_tool_calls"] = test_tool_calls

        if test_tool_calls == 0:
            result["test_passed"] = False
            result["error"] = "test: aucun appel d'outil reel execute."
        else:
            result["test_passed"] = test_passed

        # --- 6. Review: a green exit code only proves the test command didn't crash, not that
        # the tests asserted anything real, or that the implementation isn't a stub. Catch that
        # class of false positive before it reaches the human. ---
        if result["test_passed"]:
            all_paths = [f.get("path") for f in files] + [t.get("path") for t in test_files]
            syntax_issues = [issue for p in all_paths for issue in _check_and_fix_imports(workspace_dir, p)]
            syntax_issues += [issue for p in all_paths for issue in _check_router_pattern(workspace_dir, p)]
            syntax_issues += _syntax_check(workspace_dir, all_paths)
            file_contents = {}
            for p in all_paths:
                fp = workspace_dir / p
                if fp.exists():
                    file_contents[p] = tools["read_file"].invoke({"relative_path": p})
            try:
                review = run_review(requirements_summary, stack, file_contents)
            except Exception as exc:
                review = {"passed": True, "issues": [f"revue automatique indisponible ({exc}), ignoree"]}
            review_issues = syntax_issues + list(review.get("issues", []))
            result["review_issues"] = review_issues
            if syntax_issues or not review.get("passed", True):
                result["test_passed"] = False
                result["error"] = "revue de code: " + "; ".join(review_issues[:5])
                result["failure_kind"] = "review"
                result["test_summary"] += "\n\n--- Revue de code (echec) ---\n" + "\n".join(f"- {i}" for i in review_issues)

        # --- 7. Acceptance gate: see _apply_acceptance_gate. ---
        _apply_acceptance_gate(result, workspace_dir, plan, files, acceptance_scenarios)
    except Exception as exc:  # a model failing (crash, timeout, bad JSON...) must not kill the whole run
        result["error"] = str(exc)
        result["test_passed"] = False
    return result


def _feedback_from_failure(result: CandidateResult) -> str:
    error = result.get("error")
    if error and result.get("failure_kind") == "review":
        return f"La revue de code de la tentative precedente a detecte des problemes. Corrige-les precisement:\n{error}"
    if error and result.get("failure_kind") == "acceptance":
        return (
            "Le service de la tentative precedente, lance pour de vrai, ne satisfait pas ces criteres "
            f"d'acceptation du cahier des charges. Corrige l'implementation pour qu'ils passent:\n{error}"
        )
    if error:
        return f"Une erreur technique est survenue lors de la tentative precedente:\n{error}\nCorrige la cause et reessaie."
    return f"Les tests ont echoue lors de la tentative precedente. Corrige precisement ces problemes:\n\n{result.get('test_summary', '')}"


def dev_test_node(state: PipelineState) -> dict:
    human_feedback = state.get("candidates_feedback")
    candidates: dict[str, CandidateResult] = dict(state.get("candidates") or {})
    retry_counts: dict[str, int] = dict(state.get("retry_counts") or {})

    for model in MODELS:
        previous = candidates.get(model)

        if previous and previous.get("test_passed") and not human_feedback:
            continue  # already a working candidate, nothing to redo unless the human asked for it

        if human_feedback:
            feedback = human_feedback
            retry_counts[model] = 0  # fresh budget after explicit human input
        elif previous and not previous.get("test_passed"):
            feedback = _feedback_from_failure(previous)
            retry_counts[model] = retry_counts.get(model, 0) + 1
        else:
            feedback = None
            retry_counts.setdefault(model, 0)

        candidates[model] = _run_one_candidate(
            model, state["project_name"], state["requirements_summary"], feedback, state.get("acceptance_scenarios")
        )
        # Static analysis only on a candidate that won't be retried automatically (it passed, or
        # has no retries left): a retry wipes the workspace, and npm audit needs the network.
        result = candidates[model]
        if result.get("test_passed") or retry_counts.get(model, 0) >= MAX_AUTO_RETRIES:
            stack = result.get("plan", {}).get("stack", "")
            result["static_analysis"] = run_static_analysis(Path(result["workspace_dir"]), _detect_ecosystem(stack))

    return {"candidates": candidates, "candidates_feedback": None, "retry_counts": retry_counts}


def route_after_dev_test(state: PipelineState) -> str:
    retry_counts = state.get("retry_counts") or {}
    for model, result in state["candidates"].items():
        if not result.get("test_passed") and retry_counts.get(model, 0) < MAX_AUTO_RETRIES:
            return "dev_test"  # automatic loopback, no human involved
    return "candidates_review"


def candidates_review_node(state: PipelineState) -> dict:
    candidates = state["candidates"]
    table = []
    retry_counts = state.get("retry_counts") or {}
    for model, result in candidates.items():
        table.append(
            {
                "model": model,
                "test_passed": result.get("test_passed", False),
                "dev_tool_calls": result.get("dev_tool_calls", 0),
                "test_tool_calls": result.get("test_tool_calls", 0),
                "dev_seconds": result.get("dev_seconds"),
                "test_seconds": result.get("test_seconds"),
                "test_peak_memory_mb": result.get("test_peak_memory_mb"),
                "error": result.get("error"),
                "retries_used": retry_counts.get(model, 0),
                "max_retries": MAX_AUTO_RETRIES,
                "dev_summary": result.get("dev_summary", ""),
                "test_summary": result.get("test_summary", ""),
                "review_issues": result.get("review_issues", []),
                "acceptance": result.get("acceptance"),
                "process_metrics": result.get("process_metrics"),
                "static_analysis": result.get("static_analysis"),
                "files": list_workspace_files(Path(result["workspace_dir"])),
            }
        )

    decision = interrupt(
        {
            "stage": "candidates_review",
            "message": "Revue humaine requise : choisir le candidat a deployer (ou rejeter avec feedback).",
            "candidates": table,
            "acceptance_mode": ACCEPTANCE_MODE if state.get("acceptance_scenarios") else None,
            "acceptance_file": state.get("acceptance_scenarios_file"),
        }
    )

    if decision.get("approved"):
        selected_model = decision.get("selected_model") or next(iter(candidates))
        return {
            "candidates_feedback": None,
            "selected_model": selected_model,
            "workspace_dir": candidates[selected_model]["workspace_dir"],
        }
    return {"candidates_feedback": decision.get("feedback") or "Merci de revoir l'implementation."}


def route_after_candidates_review(state: PipelineState) -> str:
    return "dev_test" if state.get("candidates_feedback") else "deploy"


def deploy_node(state: PipelineState) -> dict:
    model = state["selected_model"]
    workspace_dir = Path(state["workspace_dir"])
    tools = make_workspace_tools(workspace_dir)
    plan = state["candidates"][model].get("plan", {})
    image_name = _slugify(state["project_name"])
    ecosystem = _detect_ecosystem(plan.get("stack", ""))
    port = plan.get("port")

    log = []
    tool_calls = 0

    template = _DOCKERFILE_TEMPLATES.get(ecosystem)
    if template:
        port = port or (3000 if ecosystem == "node" else 8000)
        entry_point = _detect_entry_point(plan.get("files", []), ecosystem)
        dockerfile_content = template.format(port=port, entry_point=entry_point)
        dockerignore = _DOCKERIGNORE_BY_ECOSYSTEM.get(ecosystem)
        if dockerignore:
            tools["write_file"].invoke({"relative_path": ".dockerignore", "content": dockerignore})
        log.append(f"- Dockerfile genere deterministement (template {ecosystem}, entry point: {entry_point}, port: {port})")
    else:
        dockerfile_content = run_llm_text(
            model,
            DOCKERFILE_SYSTEM_PROMPT,
            f"Stack: {plan.get('stack')}\nCommande d'installation: {plan.get('install_command')}\n"
            f"Commande de lancement: {plan.get('run_command')}\nPort expose: {port}",
        ).strip()
        dockerfile_content = re.sub(r"^```[a-zA-Z]*\n?|```$", "", dockerfile_content).strip()

    tools["write_file"].invoke({"relative_path": "Dockerfile", "content": dockerfile_content})
    ok = (workspace_dir / "Dockerfile").exists()
    tool_calls += 1 if ok else 0
    log.append(f"- write Dockerfile: {'OK' if ok else 'ECHEC'}")

    build_command = f"docker build -t {image_name} ."
    ok, output, _text = run_single_tool_step(
        model, SHELL_STEP_SYSTEM_PROMPT.format(command=build_command), tools["run_shell"], f"Execute: {build_command}"
    )
    tool_calls += 1 if ok else 0
    log.append(f"- {build_command}: {'OK' if ok else 'ECHEC'}\n{output or ''}")

    port_flag = f"-p {port}:{port}" if port else ""
    run_command = f"docker run -d --rm --name {image_name} {port_flag} {image_name}".replace("  ", " ")
    ok, output, _text = run_single_tool_step(
        model, SHELL_STEP_SYSTEM_PROMPT.format(command=run_command), tools["run_shell"], f"Execute: {run_command}"
    )
    tool_calls += 1 if ok else 0
    log.append(f"- {run_command}: {'OK' if ok else 'ECHEC'}\n{output or ''}")

    # Running the commands isn't deploying: a container that dies right after `docker run -d`
    # (or a `docker run` that exited non-zero) still counts as an executed tool call above.
    # Probe the service; without a known port there's nothing to probe.
    health = check_service_health(int(port), image_name) if port and tool_calls > 0 else None
    if health:
        verdict = "OK" if health["healthy"] else ("JOIGNABLE" if health["reachable"] else "ECHEC")
        log.append(f"- verification du service ({verdict}): {health['detail']}")

    summary = "\n".join(log)
    summary += f"\n\nPour arreter: docker stop {image_name}"
    if tool_calls == 0:
        summary = "ATTENTION: aucun outil n'a ete reellement execute, rien n'a ete deploye.\n\n" + summary
    elif health and not health["reachable"]:
        summary = "ATTENTION: les commandes ont ete executees mais le service ne repond pas, le deploiement a echoue.\n\n" + summary
    deploy_ok = tool_calls > 0 and (health is None or health["reachable"])
    return {"deploy_summary": summary, "deploy_ok": deploy_ok, "deploy_health": health}


def build_pipeline_graph(checkpointer):
    graph = StateGraph(PipelineState)

    graph.add_node("analyze", analyze_node)
    graph.add_node("acceptance_plan", acceptance_plan_node)
    graph.add_node("dev_test", dev_test_node)
    graph.add_node("candidates_review", candidates_review_node)
    graph.add_node("deploy", deploy_node)

    graph.set_entry_point("analyze")
    graph.add_edge("analyze", "acceptance_plan")
    graph.add_edge("acceptance_plan", "dev_test")
    graph.add_conditional_edges(
        "dev_test", route_after_dev_test, {"dev_test": "dev_test", "candidates_review": "candidates_review"}
    )
    graph.add_conditional_edges(
        "candidates_review", route_after_candidates_review, {"dev_test": "dev_test", "deploy": "deploy"}
    )
    graph.add_edge("deploy", END)

    return graph.compile(checkpointer=checkpointer)
