import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
WORKSPACES_DIR = ROOT_DIR / "workspaces"
CHECKPOINT_DB = ROOT_DIR / "pipeline_checkpoints.sqlite"

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

# Models to run the dev+test stage with, in order. One model = normal run.
# Several models = each one gets its own workspace and is compared on test
# results before the human picks a winner at the candidates_review checkpoint.
# Override with MODELS="model-a,model-b" in .env to compare several.
MODELS = [m.strip() for m in os.environ.get("MODELS", "llama3.1:8b").split(",") if m.strip()]

# Model used for the (lightweight, single-shot) spec analysis step.
ANALYSIS_MODEL = os.environ.get("ANALYSIS_MODEL", MODELS[0])

# Model used for the post-test code review pass (checks for stub/truncated files and vacuous
# tests before trusting a green exit code). Defaults to the same model, but can be pointed at a
# stronger one - the model that wrote the code and tests is not always well placed to catch its
# own shortcuts.
REVIEW_MODEL = os.environ.get("REVIEW_MODEL", MODELS[0])

# Acceptance gate: the spec's acceptance criteria are turned into HTTP scenarios (by a model that
# is NOT the one under test when you point ACCEPTANCE_MODEL elsewhere), saved next to the spec as
# <spec>.acceptance.json, and run against each candidate's live service.
#   advisory (default) - the score is shown at the human review, nothing is blocked. Generated
#                        scenarios from a small model are often wrong (missing steps, invented
#                        fields), so blocking on them would send correct code back to dev.
#   enforce            - a candidate below ACCEPTANCE_MIN_SCORE goes back to dev like a test
#                        failure. Use it once the scenario file has been reviewed/edited, or with a
#                        stronger ACCEPTANCE_MODEL.
# ACCEPTANCE_ENABLED=0 skips the gate entirely.
ACCEPTANCE_ENABLED = os.environ.get("ACCEPTANCE_ENABLED", "1").strip().lower() not in ("0", "false", "no")
ACCEPTANCE_MODE = os.environ.get("ACCEPTANCE_MODE", "advisory").strip().lower()
if ACCEPTANCE_MODE not in ("advisory", "enforce"):
    raise ValueError(f"ACCEPTANCE_MODE doit valoir 'advisory' ou 'enforce', pas '{ACCEPTANCE_MODE}'")
ACCEPTANCE_MODEL = os.environ.get("ACCEPTANCE_MODEL", REVIEW_MODEL)
ACCEPTANCE_MIN_SCORE = float(os.environ.get("ACCEPTANCE_MIN_SCORE", "1.0"))
ACCEPTANCE_STARTUP_SECONDS = 30

# How long to wait for the deployed container to answer over HTTP before calling the deploy failed.
DEPLOY_HEALTH_TIMEOUT_SECONDS = 30

SHELL_TIMEOUT_SECONDS = 180
OLLAMA_REQUEST_TIMEOUT_SECONDS = 300

# How many times a model may be sent back to dev automatically (with the test
# failure details as feedback) before a human is asked to intervene.
MAX_AUTO_RETRIES = int(os.environ.get("MAX_AUTO_RETRIES", "2"))
