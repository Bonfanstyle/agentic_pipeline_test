# Project state (baseline)

Last reviewed: **2026-12-09** (repository state at time of review).

## Phase 1 decisions (frozen)

These are the baseline policies for moving to a “proper base”. They should guide Phase 2+ (cleanup, `.gitignore`, untracking generated artifacts).

- **`workspaces/`**: treated as **generated artifacts** (**Decision 1 = A**).  
  - Do **not** rely on committed contents under `workspaces/` as reference examples going forward.  
  - Plan: ignore `workspaces/` (and remove tracked generated junk such as `node_modules/` inside workspaces) in a later phase. Current on-disk examples observed during review may be incomplete/broken and are **not** considered a supported baseline.
- **`pipeline_checkpoints.sqlite`** (root): **ignore/reset per machine** (**Decision 2 = A**).  
  - Treat as local/runtime state (LangGraph SQLite checkpointer). Do **not** version shared/resumable checkpoint DB files in the repo for a clean base.  
  - Reset/restart strategy should be documented (e.g. delete the DB file or manage per-thread state explicitly) when running the pipeline.

## What this repo is (summary)

Agentic **Dev → Test → (optional acceptance gate) → Human review → Deploy** pipeline orchestrated with **LangGraph**, using **local Ollama** models for LLM steps and **Docker** for the deploy stage. Entry point: `python -m pipeline.cli run <spec.md>`.

Key pieces (from source review):

- `pipeline/config.py` — env/config, model lists, timeouts, acceptance gate flags (`ACCEPTANCE_*`), retry limits (`MAX_AUTO_RETRIES`), paths (`WORKSPACES_DIR`, `CHECKPOINT_DB`).
- `pipeline/state.py` — `PipelineState` / `CandidateResult` typed state shapes.
- `pipeline/tools.py` — workspace-scoped tools (`read_file`, `write_file`, `list_dir`, `run_shell`) with safety/UX constraints noted in code (path confinement, truncation, process-tree handling notes).
- `pipeline/agents.py` — prompts, structured schemas, LLM invocation helpers (Ollama via LangChain), review logic.
- `pipeline/graph.py` — nodes: `analyze` → `acceptance_plan` → `dev_test` (with retry loop) → `candidates_review` (interrupt) → `deploy`; includes deterministic helpers (syntax/import checks, ecosystem heuristics, manifests/templates in some cases), acceptance gate application, static analysis hooks.
- `pipeline/evals/acceptance.py` — generate/cache HTTP acceptance scenarios next to spec as `<spec>.acceptance.json`, execute against a running service.
- `pipeline/evals/deploy.py` — service health probing after deploy attempts.
- `pipeline/evals/static.py` — informational static analysis (ruff/bandit/npm audit patterns) never blocking.
- `pipeline/cli.py` — Rich CLI, SQLite checkpointer, interrupt/resume for candidate selection/rejection.

Docs/config present: `README.md`, `requirements.txt`, `.env.example`, `specs/example_todo_api.md`.

## Current observed state (2026-12-09)

### Tracked/working tree artifacts worth noting
- `pipeline_checkpoints.sqlite` exists at repo root (local checkpoint DB). Per Phase 1 decision this is treated as machine-local/runtime state (to be ignored in a proper base).
- `pipeline/__pycache__/` and other `__pycache__` artifacts may exist in the working tree (should generally not be treated as source-of-truth).
- `.venv/` may exist locally (environment directory).

### `workspaces/` (examples observed; **not** a baseline)
Present folders (examples):
- `workspaces/todo-api/llama3-1-8b/` — appears incomplete/odd (e.g. mixed/placeholder routing, `public/*` layout artifacts in that snapshot). Not a correct reference implementation of `specs/example_todo_api.md`.
- `workspaces/todo-api-v1/llama3-1-8b/` — includes `node_modules/` and structurally questionable generated files/tests in the reviewed snapshot.
- `workspaces/api-bibliotheque/llama3-1-8b/` — different domain example; reviewed snapshot shows tangled routes/models patterns and a large `node_modules/` tree.

These are treated as **historical/generated noise** under Decision 1=A (to be ignored/cleaned in Phase 2).

## Known risks / sharp edges (from review)

- Shell execution is workspace-scoped but **not OS-sandboxed** (`run_shell` uses a shell); do not run untrusted specs blindly.
- Multi-model runs are **sequential**; tool-calling reliability depends on Ollama/model/version (README notes examples of unreliable tool callers).
- Acceptance gate is **advisory by default** (`ACCEPTANCE_MODE=advisory`) because generated scenarios can be wrong; `enforce` requires reviewed/corrected scenario JSON.
- Deploy success depends on generated Docker/run behavior plus health probing logic.
- Static analysis is informational and may report tools unavailable.

## Recommended next steps (Phase 2 preview)

1. Update `.gitignore` for: `__pycache__/`, `*.pyc`, local env dirs as appropriate, **`workspaces/`**, **`pipeline_checkpoints.sqlite`**, and ensure `.env` is ignored (keep `.env.example` tracked).
2. Untrack generated artifacts already in Git where appropriate (e.g. `__pycache__`, committed `node_modules/`, and `workspaces/` contents per Decision 1=A) without destroying needed local files unless you choose to.
3. Recreate/verify Python venv (`requirements.txt`, Python 3.11+), confirm `ollama` + (if deploying) `docker` availability.
4. Run a clean baseline: `python -m pipeline.cli run specs/example_todo_api.md` with a known-good tool-calling model, noting checkpoint/thread behavior (`thread_id = spec stem`) and generated artifacts (`workspaces/...`, `<spec>.acceptance.json` when enabled).
5. Document a short “reset run” procedure (delete/reset `pipeline_checkpoints.sqlite` and clear `workspaces/` between clean attempts).

## How to use this document

- Treat this as the **Phase 1 baseline**. Update it if Decisions 1–2 change.
- When Phase 2 starts, record concrete actions taken (files ignored/untracked, commands run) in a short changelog section or in commit messages referencing this doc.

## Phase 2 notes (2026-12-09)

- `.gitignore` already matched Phase 1 decisions: ignores `__pycache__/`, `*.pyc`, `.venv/`, `venv/`, `.env`, `workspaces/`, `pipeline_checkpoints.sqlite`, `*.sqlite`, `.pytest_cache/`. No tracked `pipeline/__pycache__/*`, `workspaces/*`, or `pipeline_checkpoints.sqlite` files found via `git ls-files`.
- `docs/PROJECT_STATE.md` added in this phase (this file).
- **Python/tooling (Decision path C — proceed, adapt if needed):** system `python` was reported as **3.15.2** with `pip` initially missing; `ensurepip` was used, then a Linux virtualenv was created at **`.venv-linux/`** and dependencies from `requirements.txt` were installed there. Quick check: `.venv-linux/bin/python -c "import pipeline"` succeeded.
- **Note:** `README.md` states “Python 3.11+”. Using 3.15 may surface compatibility issues later; if problems appear, prefer a supported 3.11/3.12 interpreter and recreate `.venv-linux` (or a new venv) with it.
- **Still not verified in this phase:** Ollama service/models (tool-calling reliability), Docker availability, and an end-to-end `python -m pipeline.cli run specs/example_todo_api.md` run.
