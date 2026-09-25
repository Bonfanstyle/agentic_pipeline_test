"""Deploy check: was the service actually deployed, or did the deploy step merely run commands?

`docker build` / `docker run` are executed as tool calls whose success only means "the command
ran", not "it exited 0" and certainly not "something is answering on the port" - a container that
crashes right after `docker run -d` still counts as a run command that executed. Probe the
service instead."""

import subprocess
import time
import urllib.error
import urllib.request

from pipeline.config import DEPLOY_HEALTH_TIMEOUT_SECONDS


def _container_running(name: str) -> bool | None:
    """None when Docker can't tell us (so the caller doesn't turn a docker CLI hiccup into a
    verdict about the service)."""
    try:
        result = subprocess.run(
            ["docker", "ps", "--quiet", "--filter", f"name=^/{name}$"], capture_output=True, text=True, timeout=15
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return bool(result.stdout.strip())


def check_service_health(port: int, container_name: str, timeout_seconds: int = DEPLOY_HEALTH_TIMEOUT_SECONDS) -> dict:
    """Poll the deployed service. Two levels, because the pipeline is spec-agnostic and only some
    specs require /health:
      reachable - anything answered over HTTP on the port (the deploy worked)
      healthy   - GET /health returned 2xx
    Result: {"reachable": bool, "healthy": bool, "detail": str}"""
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_seconds
    last = "aucune reponse"
    while time.monotonic() < deadline:
        if _container_running(container_name) is False:
            return {"reachable": False, "healthy": False, "detail": "le conteneur n'est plus en cours d'execution (il s'est arrete apres le demarrage)"}
        try:
            with urllib.request.urlopen(url, timeout=3):
                return {"reachable": True, "healthy": True, "detail": f"GET /health -> 2xx sur le port {port}"}
        except urllib.error.HTTPError as exc:
            if exc.code < 500:
                # Answered, and a 4xx won't fix itself: the service is up but has no /health.
                return {"reachable": True, "healthy": False, "detail": f"service joignable mais GET /health -> {exc.code}"}
            last = f"GET /health -> {exc.code}"  # 5xx: may still be booting, keep polling
        except (urllib.error.URLError, OSError):
            last = "connexion refusee"
        time.sleep(1)
    return {"reachable": False, "healthy": False, "detail": f"aucune reponse HTTP apres {timeout_seconds}s ({last})"}
