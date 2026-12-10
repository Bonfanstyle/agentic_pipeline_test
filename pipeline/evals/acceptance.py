"""Acceptance gate: check a generated HTTP service against the spec's acceptance criteria, using
scenarios that were NOT written by the model under test.

The circularity this removes: the dev model writes the code, writes its own tests and runs them,
so a green run only proves the model agrees with itself. Here each acceptance criterion of the
spec is turned (once per pipeline run, shared by every candidate) into a small declarative
scenario - a list of HTTP steps with expectations - and a plain Python runner executes it against
the real running service. No model is involved at execution time: a scenario can't be broken by a
syntax error, and a candidate can't influence how it is judged."""

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import psutil
from pydantic import BaseModel, Field, field_validator

from pipeline.agents import run_llm_json
from pipeline.config import ACCEPTANCE_MODEL, ACCEPTANCE_STARTUP_SECONDS

MAX_CRITERIA = 12
MAX_LINT_RETRIES = 2
HTTP_TIMEOUT_SECONDS = 10
_ALLOWED_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}


class ListItemExpect(BaseModel):
    where: dict  # identifies the item in the returned list, e.g. {"id": "{{task_id}}"}
    contains: dict = Field(default_factory=dict)  # fields the matched item must have


class Step(BaseModel):
    method: str = "GET"
    path: str
    query: dict[str, str | int] = Field(default_factory=dict)
    body: dict | list | None = None
    expect_status: list[int] = Field(min_length=1)
    expect_json: dict | None = None  # subset match against the response body
    # Texts that must appear somewhere in the raw response - for when the spec requires a piece
    # of information but doesn't fix the name of the field carrying it.
    expect_body_contains: list[str] = Field(default_factory=list)
    expect_list_item: ListItemExpect | None = None
    expect_no_list_item: dict | None = None  # no item of the returned list matches this
    expect_list_max_length: int | None = None
    save: dict[str, str] = Field(default_factory=dict)  # variable name -> path in the response

    @field_validator("method")
    @classmethod
    def _method_known(cls, value: str) -> str:
        value = value.upper()
        if value not in _ALLOWED_METHODS:
            raise ValueError(f"methode HTTP inconnue: {value}")
        return value

    @field_validator("path")
    @classmethod
    def _path_absolute(cls, value: str) -> str:
        if not value.startswith("/"):
            raise ValueError("path doit commencer par '/'")
        return value

    @field_validator("expect_status", mode="before")
    @classmethod
    def _status_as_list(cls, value):
        return [value] if isinstance(value, int) else value


class AcceptanceScenario(BaseModel):
    """Schema for ACCEPTANCE_SYSTEM_PROMPT's output. Empty steps means: not checkable over HTTP."""

    steps: list[Step] = Field(default_factory=list)


ACCEPTANCE_SYSTEM_PROMPT = """Tu es un ingenieur QA. On te donne le cahier des charges d'une API HTTP \
et UN critere d'acceptation. Traduis ce critere en scenario de test HTTP, sous forme de JSON \
declaratif (un programme externe l'executera contre l'API lancee). Reponds UNIQUEMENT avec un objet \
JSON valide, sans texte autour, sans balises markdown, de la forme:

{
  "steps": [
    {
      "method": "POST",
      "path": "/notes",
      "body": {"title": "courses"},
      "expect_status": [200, 201],
      "expect_json": {"pinned": false},
      "save": {"note_id": "id|_id"}
    },
    {
      "method": "GET",
      "path": "/notes/{{note_id}}",
      "expect_status": [200],
      "expect_json": {"title": "courses"}
    },
    {
      "method": "GET",
      "path": "/notes",
      "expect_status": [200],
      "expect_list_item": {"where": {"id": "{{note_id}}"}, "contains": {"pinned": false}}
    },
    {
      "method": "DELETE",
      "path": "/notes/{{note_id}}",
      "expect_status": [200, 204]
    },
    {
      "method": "GET",
      "path": "/notes",
      "expect_status": [200],
      "expect_no_list_item": {"id": "{{note_id}}"}
    },
    {
      "method": "GET",
      "path": "/notes/999999",
      "expect_status": [404]
    }
  ]
}

Regles:
- Chaque etape est une requete HTTP. Champs: method, path (commence par /), query (objet, optionnel), \
body (objet JSON, optionnel), expect_status (TOUJOURS une liste), et optionnellement expect_json, \
expect_list_item, expect_no_list_item, expect_list_max_length, save.
- Sois tolerant sur ce que le cahier des charges ne fixe pas: une creation reussie peut renvoyer 200 \
ou 201 (mets [200, 201]), une suppression 200 ou 204. Ne fixe un code precis que si le cahier des \
charges l'impose (ex: 404, 400).
- Pour reutiliser un identifiant renvoye par l'API, utilise save {"nom_variable": "chemin"} puis \
{{nom_variable}} dans les etapes suivantes (path, query, body, attentes). Le chemin peut proposer des \
alternatives ("id|_id") et des sous-champs ("author.id").
- expect_body_contains (liste de textes) verifie que ces textes apparaissent dans la reponse brute: \
utile quand le cahier des charges exige une information sans fixer le nom du champ qui la porte.
- expect_json verifie qu'un sous-ensemble de champs de la reponse a ces valeurs. expect_list_item \
verifie que la reponse (une liste, ou un objet contenant une liste) a un element ayant les champs \
"where" et, s'il y en a, ceux de "contains". expect_no_list_item verifie qu'aucun element ne \
correspond. expect_list_max_length borne la taille de la liste.
- Ne teste QUE le critere donne, avec le minimum d'etapes. Chaque scenario est independant: cree \
lui-meme les donnees dont il a besoin. N'invente aucun endpoint absent du cahier des charges.
- Utilise EXACTEMENT les noms de champs du cahier des charges dans les corps de requete. N'affirme (expect_json, contains, where) que des champs dont le cahier des charges fixe le nom; si un nom de champ de reponse n'est pas precise, ne le teste pas plutot que de le deviner. Ne recopie pas de champ de l'exemple ci-dessus: il n'a rien a voir avec ce cahier des charges.
- Pour tester une ressource inexistante, utilise un identifiant qui ne peut pas exister (ex: 999999), JAMAIS l'identifiant d'un element que tu viens de creer. Pour tester une limite (pagination), cree d'abord PLUS d'elements que la limite.
- "id|_id" n'a de sens que comme valeur de save (chemin dans la reponse). Ne l'ecris jamais comme valeur dans un body, un query ou une attente: utilise {{nom_variable}}.
- Si le critere ne peut pas etre verifie par des requetes HTTP, reponds {"steps": []}.
"""


_HEADING = re.compile(r"^\s*(#{1,6}\s|\*\*[^*]+\*\*:?\s*$)")
_CRITERIA_HEADING = re.compile(r"crit.res?\s+d.acceptation", re.IGNORECASE)
_TOP_LEVEL_BULLET = re.compile(r"^(?:[-*+]|\d+[.)])\s+(.*)")


def extract_acceptance_criteria(text: str) -> list[str]:
    """Pull the bullets of the 'Criteres d'acceptation' section out of a markdown text. Purely
    deterministic: the criteria are the spec author's words, not something a model reinterprets.
    Indented lines are treated as continuations of the previous bullet."""
    criteria: list[str] = []
    in_section = False
    for line in text.splitlines():
        if _HEADING.match(line):
            if in_section:
                break
            in_section = bool(_CRITERIA_HEADING.search(line))
            continue
        if not in_section:
            continue
        bullet = _TOP_LEVEL_BULLET.match(line)
        if bullet:
            criteria.append(bullet.group(1).strip())
        elif line.strip() and criteria and line[0] in " \t":
            criteria[-1] += " " + line.strip()
    return criteria


_VARIABLE_USE = re.compile(r"\{\{([^}]*)\}\}")
_PATH_ALTERNATIVES = re.compile(r"^\w+\|\w+$")


def lint_steps(steps: list[dict]) -> str | None:
    """Deterministic sanity check on a generated scenario. A small model does produce scenarios
    that are well-formed but meaningless (a saved-path pasted as a literal value, a variable
    used before anything captured it); run against a correct implementation those fail for
    reasons that aren't the candidate's fault, so they're dropped here instead of being turned
    into feedback the dev agent can't act on. Semantic mistakes (wrong expectation) can't be
    caught this way."""
    known: set[str] = set()
    for number, step in enumerate(steps, start=1):
        used_in = {k: v for k, v in step.items() if k != "save"}
        for name in _VARIABLE_USE.findall(json.dumps(used_in)):
            if name not in known:
                return f"etape {number}: variable {{{{{name}}}}} utilisee sans avoir ete sauvegardee avant"
        for value in _iter_strings(used_in):
            if _PATH_ALTERNATIVES.match(value) and "|" in value:
                return f"etape {number}: '{value}' est un chemin de save, pas une valeur"
        known.update(step.get("save", {}))
    return None


def _iter_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _iter_strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _iter_strings(v)


def generate_scenarios(spec_text: str, requirements_summary: str) -> list[dict]:
    """One atomic, schema-validated model call per criterion (small models are much more reliable
    on one small JSON than on a whole suite at once). A criterion that can't be turned into a
    scenario is kept, marked as skipped with the reason, so the reviewer can see what wasn't
    covered instead of it silently disappearing."""
    criteria = extract_acceptance_criteria(spec_text) or extract_acceptance_criteria(requirements_summary)
    scenarios = []
    for index, criterion in enumerate(criteria[:MAX_CRITERIA], start=1):
        entry = {"id": f"C{index}", "criterion": criterion, "steps": [], "skipped": None}
        try:
            entry["steps"], entry["skipped"] = _scenario_for_criterion(spec_text, criterion)
        except Exception as exc:
            entry["skipped"] = f"generation du scenario impossible ({str(exc)[:150]})"
        scenarios.append(entry)
    return scenarios


def _scenario_for_criterion(spec_text: str, criterion: str) -> tuple[list[dict], str | None]:
    """Returns (steps, skipped_reason). A scenario the lint rejects is not thrown away right
    away: the model is told what is wrong with it and gets another go (a usable scenario is worth
    more than a documented gap), up to MAX_LINT_RETRIES times."""
    user_message = f"Cahier des charges:\n{spec_text}\n\nCritere d'acceptation a traduire:\n{criterion}"
    problem = None
    for _attempt in range(MAX_LINT_RETRIES + 1):
        steps = run_llm_json(ACCEPTANCE_MODEL, ACCEPTANCE_SYSTEM_PROMPT, user_message, schema=AcceptanceScenario)["steps"]
        if not steps:
            return [], "non verifiable par des requetes HTTP"
        problem = lint_steps(steps)
        if problem is None:
            return steps, None
        user_message += (
            f"\n\nTa reponse precedente etait incoherente ({problem}). "
            "Corrige ce probleme et reponds avec le JSON complet corrige."
        )
    return [], f"scenario genere incoherent apres {MAX_LINT_RETRIES + 1} tentatives, ecarte ({problem})"


def scenarios_path_for(spec_path: str) -> Path:
    return Path(spec_path).with_suffix(".acceptance.json")


def load_or_generate_scenarios(spec_path: str, spec_text: str, requirements_summary: str) -> tuple[list[dict], Path]:
    """Reuse <spec>.acceptance.json when it exists (that's where a human corrects what the model
    got wrong - and it keeps the checks identical from one run to the next); otherwise generate
    the scenarios and save them there for review."""
    path = scenarios_path_for(spec_path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")), path
    scenarios = generate_scenarios(spec_text, requirements_summary)
    path.write_text(json.dumps(scenarios, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return scenarios, path


# --- Execution ---------------------------------------------------------------------------------


def _render(value, variables: dict):
    """Substitute {{var}} from values saved by earlier steps. A value that is exactly '{{var}}'
    keeps the saved value's type (an integer id stays an integer); an unknown variable is left
    as-is so the failure message shows what was never captured."""
    if isinstance(value, str):
        whole = re.fullmatch(r"\{\{(\w+)\}\}", value)
        if whole:
            return variables.get(whole.group(1), value)
        return re.sub(r"\{\{(\w+)\}\}", lambda m: str(variables.get(m.group(1), m.group(0))), value)
    if isinstance(value, dict):
        return {k: _render(v, variables) for k, v in value.items()}
    if isinstance(value, list):
        return [_render(v, variables) for v in value]
    return value


def _loose_equal(expected, actual) -> bool:
    """The spec rarely says whether an id is 1 or "1", so compare scalars leniently."""
    if expected == actual:
        return True
    if isinstance(expected, (dict, list)) or isinstance(actual, (dict, list)):
        return False
    return str(expected).strip().lower() == str(actual).strip().lower()


def _subset(expected, actual) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and _subset(v, actual[k]) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(expected) == len(actual) and all(_subset(e, a) for e, a in zip(expected, actual))
    return _loose_equal(expected, actual)


def _get_path(data, path: str):
    """Dotted lookup with '|' alternatives ('id|_id'). Returns None when nothing matches."""
    for alternative in path.split("|"):
        current = data
        for part in alternative.strip().split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
                current = current[int(part)]
            else:
                current = None
                break
        if current is not None:
            return current
    return None


def _extract_list(data) -> list | None:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "items", "results"):
            if isinstance(data.get(key), list):
                return data[key]
        for value in data.values():
            if isinstance(value, list):
                return value
    return None


def _snippet(text: str, limit: int = 200) -> str:
    text = text.strip().replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "..."


def _request(base_url: str, step: Step, variables: dict) -> tuple[int, object, str]:
    query = _render(step.query, variables)
    url = base_url + _render(step.path, variables) + (f"?{urllib.parse.urlencode(query)}" if query else "")
    data = None
    headers = {"Accept": "application/json"}
    if step.body is not None:
        data = json.dumps(_render(step.body, variables)).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=step.method)
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
            status, raw = response.status, response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read().decode("utf-8", errors="replace")
    try:
        parsed = json.loads(raw) if raw.strip() else None
    except json.JSONDecodeError:
        parsed = None
    return status, parsed, raw


def _run_step(base_url: str, step: Step, variables: dict) -> str | None:
    """Execute one step; returns None on success, else a one-line description of what was wrong."""
    label = f"{step.method} {_render(step.path, variables)}"
    try:
        status, parsed, raw = _request(base_url, step, variables)
    except Exception as exc:
        return f"{label}: requete impossible ({exc})"

    if status not in step.expect_status:
        return f"{label}: statut {status} au lieu de {step.expect_status} (reponse: {_snippet(raw)})"

    if step.expect_json is not None and not _subset(_render(step.expect_json, variables), parsed):
        return f"{label}: la reponse ne contient pas {_render(step.expect_json, variables)} (reponse: {_snippet(raw)})"

    missing = [text for text in _render(step.expect_body_contains, variables) if str(text) not in raw]
    if missing:
        return f"{label}: la reponse ne contient pas {missing} (reponse: {_snippet(raw)})"

    needs_list = step.expect_list_item or step.expect_no_list_item is not None or step.expect_list_max_length is not None
    if needs_list:
        items = _extract_list(parsed)
        if items is None:
            return f"{label}: une liste etait attendue dans la reponse (reponse: {_snippet(raw)})"
        if step.expect_list_item:
            where = _render(step.expect_list_item.where, variables)
            contains = _render(step.expect_list_item.contains, variables)
            match = next((i for i in items if _subset(where, i)), None)
            if match is None:
                return f"{label}: aucun element de la liste ne correspond a {where} (reponse: {_snippet(raw)})"
            if not _subset(contains, match):
                return f"{label}: l'element {where} devrait contenir {contains} mais vaut {_snippet(json.dumps(match))}"
        if step.expect_no_list_item is not None:
            absent = _render(step.expect_no_list_item, variables)
            if any(_subset(absent, i) for i in items):
                return f"{label}: un element correspondant a {absent} est encore present dans la liste"
        if step.expect_list_max_length is not None and len(items) > step.expect_list_max_length:
            return f"{label}: {len(items)} elements renvoyes, {step.expect_list_max_length} maximum attendus"

    for name, path in step.save.items():
        value = _get_path(parsed, path)
        if value is None:
            return f"{label}: champ '{path}' introuvable dans la reponse, impossible de continuer (reponse: {_snippet(raw)})"
        variables[name] = value
    return None


def _run_scenario(base_url: str, steps: list[dict]) -> str | None:
    variables: dict = {}
    try:
        parsed_steps = [Step.model_validate(s) for s in steps]
    except Exception as exc:
        return f"scenario invalide ({str(exc)[:150]})"
    for step in parsed_steps:
        problem = _run_step(base_url, step, variables)
        if problem:
            return problem
    return None


def _port_in_use(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _start_server(workspace_dir: Path, command: str, port: int):
    # A bare "python" can resolve to the Windows Store stub on machines without one on PATH.
    # (a lambda, because a Windows path in a plain replacement string is parsed as escapes)
    command = re.sub(r"^python3?\s", lambda _m: f'"{sys.executable}" ', command.strip())
    log = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=str(workspace_dir),
        stdout=log,
        stderr=subprocess.STDOUT,
        env={**os.environ, "PORT": str(port)},
    )
    return proc, log


def _wait_until_up(base_url: str, proc: subprocess.Popen) -> str | None:
    """Any HTTP answer (even a 404) proves something is listening; only a refused connection
    means "not yet"."""
    deadline = time.monotonic() + ACCEPTANCE_STARTUP_SECONDS
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return f"le processus s'est arrete au demarrage (code {proc.returncode})"
        try:
            urllib.request.urlopen(base_url + "/", timeout=2).close()
            return None
        except urllib.error.HTTPError:
            return None
        except (urllib.error.URLError, OSError):
            time.sleep(0.3)
    return f"aucune reponse HTTP apres {ACCEPTANCE_STARTUP_SECONDS}s"


def _stop_server(proc: subprocess.Popen) -> None:
    # shell=True on Windows goes through cmd.exe: killing it alone would leave the real server
    # process running and holding the port (same trap as in tools.run_shell).
    try:
        for child in psutil.Process(proc.pid).children(recursive=True):
            try:
                child.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    proc.kill()
    proc.wait(timeout=10)


def run_acceptance(workspace_dir: Path, scenarios: list[dict], run_command: str, port: int) -> dict:
    """Start the service from the workspace, run every runnable scenario against it, stop it.
    The result is a plain dict (it goes into the checkpointed graph state):
      applicable   - False when there was nothing to run (no criteria, or none checkable)
      passed/total - counts over runnable scenarios only
      score        - passed / total (1.0 when not applicable)
      scenarios    - per criterion: id, criterion, passed, detail (skipped ones carry `skipped`)
      server_error - set when the service never came up (every runnable scenario then fails)"""
    runnable = [s for s in scenarios if s.get("steps")]
    skipped = [
        {"id": s["id"], "criterion": s["criterion"], "passed": None, "detail": s.get("skipped") or "ignore", "skipped": True}
        for s in scenarios
        if not s.get("steps")
    ]
    if not runnable:
        return {"applicable": False, "passed": 0, "total": 0, "score": 1.0, "scenarios": skipped, "server_error": None}

    def _outcome(scenario: dict, problem: str | None) -> dict:
        return {"id": scenario["id"], "criterion": scenario["criterion"], "passed": problem is None, "detail": problem or ""}

    base_url = f"http://127.0.0.1:{port}"
    server_error = None
    outcomes: list[dict] = []

    if _port_in_use(port):
        server_error = f"le port {port} est deja occupe, impossible de lancer le service pour la verification"
    else:
        proc, log = _start_server(workspace_dir, run_command, port)
        try:
            server_error = _wait_until_up(base_url, proc)
            if server_error is None:
                outcomes = [_outcome(s, _run_scenario(base_url, s["steps"])) for s in runnable]
            else:
                log.seek(0)
                server_error += f" (commande: {run_command}; sortie: {_snippet(log.read()[-600:], 400)})"
        finally:
            _stop_server(proc)
            log.close()

    if server_error is not None:
        outcomes = [_outcome(s, f"service non demarre: {server_error}") for s in runnable]

    passed = sum(1 for o in outcomes if o["passed"])
    return {
        "applicable": True,
        "passed": passed,
        "total": len(runnable),
        "score": passed / len(runnable),
        "scenarios": outcomes + skipped,
        "server_error": server_error,
    }
