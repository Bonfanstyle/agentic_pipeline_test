from typing import Optional, TypedDict


class CandidateResult(TypedDict, total=False):
    model: str
    workspace_dir: str
    plan: dict  # stack/install_command/run_command/port/files, produced by the dev planning step
    dev_summary: str
    dev_tool_calls: int
    test_summary: str
    test_tool_calls: int
    test_passed: bool
    test_peak_memory_mb: float
    review_issues: list[str]
    process_metrics: dict  # how much the scaffolding (fallbacks, repairs, imposed commands) had to do
    static_analysis: dict  # evals.static.run_static_analysis result (informational, never blocks)
    acceptance: dict  # result of evals.acceptance.run_acceptance (score, per-criterion outcomes)
    dev_seconds: float
    test_seconds: float
    error: Optional[str]
    failure_kind: str  # "review" | "acceptance" when `error` comes from that gate; absent = technical


class PipelineState(TypedDict, total=False):
    # Input
    spec_path: str
    spec_text: str

    # Analysis
    project_name: str
    requirements_summary: str

    # Acceptance criteria as HTTP scenarios, generated once and shared by every candidate
    acceptance_scenarios: list[dict]
    acceptance_scenarios_file: str  # where they are saved (and reloaded from) next to the spec

    # Dev+test stage (one candidate per model in config.MODELS)
    candidates: dict[str, CandidateResult]
    candidates_feedback: Optional[str]  # set only by an explicit human rejection
    retry_counts: dict[str, int]  # automatic retries used so far, per model

    # Human pick among candidates
    selected_model: str
    workspace_dir: str

    # Deploy stage
    deploy_summary: str
    deploy_ok: bool  # commands ran AND (when a port is known) the service answered over HTTP
    deploy_health: Optional[dict]  # evals.deploy.check_service_health result, None if not probed
