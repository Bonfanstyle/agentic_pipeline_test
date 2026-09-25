import subprocess
import time
from pathlib import Path

import psutil
from langchain_core.tools import tool

from pipeline.config import SHELL_TIMEOUT_SECONDS

MAX_OUTPUT_CHARS = 8000


def _resolve_in_workspace(workspace_dir: Path, relative_path: str) -> Path:
    """Resolve a relative path and make sure it stays inside the workspace."""
    candidate = (workspace_dir / relative_path).resolve()
    if workspace_dir.resolve() not in candidate.parents and candidate != workspace_dir.resolve():
        raise ValueError(f"Path '{relative_path}' escapes the project workspace.")
    return candidate


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n... [truncated, {len(text) - MAX_OUTPUT_CHARS} more chars]"


def make_workspace_tools(workspace_dir: Path) -> list:
    """Build the file/shell tools an agent can use, scoped to one project workspace."""

    workspace_dir.mkdir(parents=True, exist_ok=True)

    @tool
    def read_file(relative_path: str) -> str:
        """Read the text content of a file inside the project workspace."""
        path = _resolve_in_workspace(workspace_dir, relative_path)
        if not path.exists():
            return f"ERROR: file '{relative_path}' does not exist."
        return _truncate(path.read_text(encoding="utf-8", errors="replace"))

    @tool
    def write_file(relative_path: str, content: str) -> str:
        """Create or overwrite a file inside the project workspace with the given content."""
        path = _resolve_in_workspace(workspace_dir, relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {relative_path}."

    @tool
    def list_dir(relative_path: str = ".") -> str:
        """List files and directories (recursively) inside the project workspace."""
        base = _resolve_in_workspace(workspace_dir, relative_path)
        if not base.exists():
            return f"ERROR: '{relative_path}' does not exist."
        entries = sorted(
            str(p.relative_to(workspace_dir)) for p in base.rglob("*") if ".git" not in p.parts
        )
        return "\n".join(entries) if entries else "(empty)"

    @tool
    def run_shell(command: str) -> str:
        """Run a shell command with the project workspace as the current directory.
        Use this to install dependencies, run linters, run test suites, or run docker/build commands."""
        try:
            proc = subprocess.Popen(
                command,
                shell=True,
                cwd=str(workspace_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except OSError as exc:
            return f"ERROR: failed to start command: {exc}"

        # Poll the whole process tree's RSS while it runs to get an approximate peak memory
        # usage. Windows has no getrusage()-style "max RSS since start" API, so this sampling
        # approach (via psutil) is a best-effort measurement, not an exact peak - very short-lived
        # commands may be under-measured if they exit between two samples.
        ps_proc = psutil.Process(proc.pid)
        peak_rss_bytes = 0
        start = time.monotonic()
        timed_out = False
        while True:
            try:
                procs = [ps_proc] + ps_proc.children(recursive=True)
                rss = sum(p.memory_info().rss for p in procs if p.is_running())
                peak_rss_bytes = max(peak_rss_bytes, rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if proc.poll() is not None:
                break
            if time.monotonic() - start > SHELL_TIMEOUT_SECONDS:
                timed_out = True
                # On Windows, shell=True runs the command through cmd.exe: killing that parent
                # does NOT kill the real process it launched (e.g. node.exe) - no process-group
                # signal propagation like POSIX. An unkilled grandchild then keeps running in the
                # background, holding file locks in the workspace (breaking the "wipe workspace
                # between retries" guarantee elsewhere) and keeping the stdout/stderr pipes open,
                # which can make the communicate() call below hang too. Kill the whole tree.
                try:
                    children = ps_proc.children(recursive=True)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    children = []
                for child in children:
                    try:
                        child.kill()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                proc.kill()
                break
            time.sleep(0.05)

        if timed_out:
            try:
                proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            return f"ERROR: command timed out after {SHELL_TIMEOUT_SECONDS}s."

        stdout, stderr = proc.communicate()
        elapsed = time.monotonic() - start

        output = (
            f"$ {command}\n"
            f"exit code: {proc.returncode}\n"
            f"peak memory: {peak_rss_bytes / (1024 * 1024):.1f} MB\n"
            f"duration: {elapsed:.1f}s\n"
            f"--- stdout ---\n{_truncate(stdout)}\n"
            f"--- stderr ---\n{_truncate(stderr)}"
        )
        return output

    return {"read_file": read_file, "write_file": write_file, "list_dir": list_dir, "run_shell": run_shell}


def list_workspace_files(workspace_dir: Path) -> list[str]:
    """Plain filesystem listing used to show the human reviewer what changed (not an agent tool)."""
    if not workspace_dir.exists():
        return []
    return sorted(
        str(p.relative_to(workspace_dir)) for p in workspace_dir.rglob("*") if p.is_file() and ".git" not in p.parts
    )
