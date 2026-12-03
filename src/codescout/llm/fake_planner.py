"""Deterministic fake planner implementing PlannerProvider for Phase 3 testing."""

from __future__ import annotations

from typing import Any, Literal

from codescout.llm.base import PlannerProvider
from codescout.models.agent import (
    ExecutionBudget,
    GoalIntake,
    PlannerDecision,
    ReflectionContext,
    ReflectionDecision,
    ReplanContext,
)
from codescout.models.enums import FailurePolicy, ReviewScope
from codescout.models.plan import ExecutionPlan, PlanStep

FakePlanMode = Literal[
    "auto",
    "invalid_tool",
    "invalid_args",
    "exceeds_budget",
    "cycle",
]
FakeReplanMode = Literal["auto", "invalid_plan", "exceeds_budget", "clarify"]


class DeterministicFakePlanner(PlannerProvider):
    """Predictable, offline PlannerProvider supporting normal, security, ambiguous,
    invalid-plan, and typo-replanning scenarios without any network or real LLM calls.
    """

    provider_name = "deterministic_fake"

    def __init__(
        self,
        *,
        mode: FakePlanMode = "auto",
        replan_mode: FakeReplanMode = "auto",
        typo_corrections: dict[str, str] | None = None,
    ) -> None:
        self._mode = mode
        self._replan_mode = replan_mode
        self._typo_corrections = typo_corrections or {
            "Hello-Wrld": "Hello-World",
            "codescout-typo": "codescout",
        }

    def _build_steps_for_goal(
        self,
        goal: GoalIntake,
        repo_url: str,
        *,
        max_retries: int,
    ) -> list[PlanStep]:
        ref_arg: dict[str, Any] = {"repository_url": repo_url}
        if goal.target_ref:
            ref_arg["ref"] = goal.target_ref

        steps: list[PlanStep] = [
            PlanStep(
                id="fetch_metadata",
                title="Fetch GitHub repository metadata",
                purpose="Validate repository accessibility and discover default branch.",
                tool_name="github_metadata",
                arguments={"repository_url": repo_url},
                depends_on=[],
                failure_policy=FailurePolicy.RETRY_AND_REPLAN,
                max_retries=min(1, max_retries),
                critical=True,
            ),
            PlanStep(
                id="acquire_repo",
                title="Acquire repository archive",
                purpose="Download and safely extract repository sources into isolated workspace.",
                tool_name="github_acquire",
                arguments=ref_arg,
                depends_on=["fetch_metadata"],
                failure_policy=FailurePolicy.RETRY_AND_ABORT,
                max_retries=min(1, max_retries),
                critical=True,
            ),
            PlanStep(
                id="list_files",
                title="List repository files",
                purpose="Inspect repository layout and supported files.",
                tool_name="repo_list_files",
                arguments={"max_files": 500},
                depends_on=["acquire_repo"],
                failure_policy=FailurePolicy.RETRY_AND_SKIP,
                max_retries=min(1, max_retries),
                critical=False,
            ),
        ]

        scopes = set(goal.scopes)
        if ReviewScope.DISCOVERY in scopes and len(scopes) == 1:
            return steps

        is_security_only = scopes == {ReviewScope.SECURITY} or (
            scopes <= {ReviewScope.SECURITY, ReviewScope.DEPENDENCIES}
        )

        if not is_security_only and (ReviewScope.FULL in scopes or ReviewScope.QUALITY in scopes):
            steps.append(
                PlanStep(
                    id="analyze_ruff",
                    title="Run Ruff lint analysis",
                    purpose="Detect Python lint and code quality violations.",
                    tool_name="ruff_analyze",
                    arguments={},
                    depends_on=["acquire_repo"],
                    failure_policy=FailurePolicy.RETRY_AND_SKIP,
                    max_retries=min(1, max_retries),
                )
            )

        if not is_security_only and (
            ReviewScope.FULL in scopes or ReviewScope.COMPLEXITY in scopes
        ):
            steps.append(
                PlanStep(
                    id="analyze_radon",
                    title="Run Radon complexity analysis",
                    purpose="Measure cyclomatic complexity and maintainability index.",
                    tool_name="radon_complexity",
                    arguments={},
                    depends_on=["acquire_repo"],
                    failure_policy=FailurePolicy.RETRY_AND_SKIP,
                    max_retries=min(1, max_retries),
                )
            )

        if ReviewScope.FULL in scopes or ReviewScope.SECURITY in scopes:
            steps.append(
                PlanStep(
                    id="analyze_bandit",
                    title="Run Bandit security scan",
                    purpose="Detect static Python security vulnerabilities.",
                    tool_name="bandit_scan",
                    arguments={},
                    depends_on=["acquire_repo"],
                    failure_policy=FailurePolicy.RETRY_AND_SKIP,
                    max_retries=min(1, max_retries),
                )
            )

        if (
            ReviewScope.FULL in scopes
            or ReviewScope.SECURITY in scopes
            or ReviewScope.DEPENDENCIES in scopes
        ):
            steps.append(
                PlanStep(
                    id="scan_dependencies",
                    title="Scan dependencies via OSV.dev",
                    purpose="Check pinned package versions for known CVEs.",
                    tool_name="osv_dependency_scan",
                    arguments={},
                    depends_on=["acquire_repo"],
                    failure_policy=FailurePolicy.RETRY_AND_SKIP,
                    max_retries=min(1, max_retries),
                )
            )

        return steps

    def _build_invalid_plan(self, goal: GoalIntake, mode: FakePlanMode) -> ExecutionPlan:
        if mode == "invalid_tool":
            return ExecutionPlan(
                goal=goal.raw_goal,
                repository_url=goal.repository_url,
                explanation="Intentionally invalid plan using an unregistered tool.",
                expected_output="Should be rejected by PlanValidator.",
                steps=[
                    PlanStep(
                        id="bad_step",
                        title="Invoke unknown tool",
                        purpose="Validation test",
                        tool_name="nonexistent_shell_exec",
                        arguments={},
                    )
                ],
            )
        if mode == "invalid_args":
            return ExecutionPlan(
                goal=goal.raw_goal,
                repository_url=goal.repository_url,
                explanation="Intentionally invalid plan with unsupported tool arguments.",
                expected_output="Should be rejected by PlanValidator.",
                steps=[
                    PlanStep(
                        id="bad_args_step",
                        title="Invoke github_metadata with invalid args",
                        purpose="Validation test",
                        tool_name="github_metadata",
                        arguments={"unsupported_flag": True},
                    )
                ],
            )
        if mode == "exceeds_budget":
            steps = [
                PlanStep(
                    id=f"step_{idx}",
                    title=f"Excess step {idx}",
                    purpose="Exceed max_plan_steps budget",
                    tool_name="repo_list_files",
                    arguments={},
                )
                for idx in range(15)
            ]
            return ExecutionPlan(
                goal=goal.raw_goal,
                repository_url=goal.repository_url,
                explanation="Intentionally exceeds step budget.",
                expected_output="Should be rejected by PlanValidator.",
                steps=steps,
            )
        # cycle constructed bypassing ExecutionPlan model validator so PlanValidator catches it
        s1 = PlanStep(
            id="a", title="Step A", purpose="Cycle A", tool_name="repo_list_files", depends_on=["b"]
        )
        s2 = PlanStep(
            id="b", title="Step B", purpose="Cycle B", tool_name="repo_list_files", depends_on=["a"]
        )
        return ExecutionPlan.model_construct(
            plan_id="invalid-cycle",
            goal=goal.raw_goal,
            repository_url=goal.repository_url,
            explanation="Intentionally cyclic plan.",
            expected_output="Should be rejected by PlanValidator.",
            validation_status="pending",
            validation_errors=[],
            steps=[s1, s2],
        )

    async def create_plan(
        self,
        goal: GoalIntake,
        tool_descriptors: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        _ = tool_descriptors
        effective_mode = self._mode
        if effective_mode == "auto" and "[invalid-plan]" in goal.raw_goal.lower():
            effective_mode = "invalid_tool"

        if effective_mode != "auto":
            return PlannerDecision(
                kind="plan",
                plan=self._build_invalid_plan(goal, effective_mode),
                rationale=f"Deterministic invalid-plan mode '{effective_mode}'.",
            )

        if goal.is_ambiguous or not goal.repository_url:
            reason = goal.clarification_reason or (
                "Please specify the public GitHub repository URL "
                "(https://github.com/<owner>/<repo>) to review."
            )
            return PlannerDecision(
                kind="clarify",
                clarification_question=reason,
                rationale="Goal lacks an unambiguous public GitHub repository target.",
            )

        steps = self._build_steps_for_goal(
            goal,
            goal.repository_url,
            max_retries=budget.max_retries_per_step,
        )
        scope_summary = ", ".join(s.value for s in goal.scopes)
        plan = ExecutionPlan(
            goal=goal.raw_goal,
            repository_url=goal.repository_url,
            explanation=f"Plan-and-execute DAG for scope(s): {scope_summary}.",
            expected_output="Structured findings across selected CodeScout analysis tools.",
            steps=steps,
        )
        return PlannerDecision(
            kind="plan",
            plan=plan,
            rationale=f"Generated {len(steps)}-step DAG for {goal.repository_url}.",
        )

    async def replan(
        self,
        context: ReplanContext,
        tool_descriptors: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        _ = (tool_descriptors, budget)
        if self._replan_mode == "invalid_plan":
            return PlannerDecision(
                kind="plan",
                plan=self._build_invalid_plan(context.original_goal, "invalid_tool"),
                rationale="Deterministic invalid revised plan for validation test.",
            )
        if self._replan_mode == "exceeds_budget":
            oversized_steps = [
                PlanStep(
                    id=f"replan_excess_{idx}",
                    title=f"Excess replan step {idx}",
                    purpose="Exceeds remaining step budget",
                    tool_name="repo_list_files",
                    arguments={},
                )
                for idx in range(context.remaining_step_budget + 2)
            ]
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=context.original_goal.raw_goal,
                    repository_url=context.original_goal.repository_url,
                    explanation="Oversized revised plan.",
                    expected_output="Should be rejected by remaining budget check.",
                    steps=oversized_steps,
                ),
                rationale="Deterministic oversized replan.",
            )
        if self._replan_mode == "clarify":
            return PlannerDecision(
                kind="clarify",
                clarification_question=(
                    f"Step '{context.failed_step.id}' failed ({context.error}). "
                    "Please confirm the target repository URL or branch."
                ),
                rationale="Replanning requested user clarification.",
            )

        # Auto recovery: attempt typo correction when metadata or acquisition failed.
        current_url = context.original_goal.repository_url or ""
        corrected_url = current_url
        for typo, replacement in self._typo_corrections.items():
            if typo in corrected_url:
                corrected_url = corrected_url.replace(typo, replacement)
                break

        if (
            context.failed_step.tool_name in ("github_metadata", "github_acquire")
            and corrected_url
            and corrected_url != current_url
        ):
            revised_steps = self._build_steps_for_goal(
                context.original_goal,
                corrected_url,
                max_retries=min(1, context.remaining_step_budget),
            )
            # Remove already-completed steps while preserving dependencies on completed work.
            completed_ids = set(context.completed_results.keys())
            remaining_steps = [s for s in revised_steps if s.id not in completed_ids]
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=context.original_goal.raw_goal,
                    repository_url=corrected_url,
                    completed_step_ids=sorted(completed_ids),
                    explanation=(
                        f"Recovered repository URL from '{current_url}' to '{corrected_url}' "
                        f"after failure in '{context.failed_step.id}'."
                    ),
                    expected_output="Complete repository review using corrected target URL.",
                    steps=remaining_steps,
                ),
                rationale=f"Corrected repository target to {corrected_url}.",
            )

        # Otherwise, if an optional analysis step failed, omit it and keep remaining unrun steps.
        completed_ids = set(context.completed_results.keys())
        fallback_steps = self._build_steps_for_goal(
            context.original_goal,
            current_url,
            max_retries=0,
        )
        filtered: list[PlanStep] = []
        for step in fallback_steps:
            if step.id in completed_ids or step.id == context.failed_step.id:
                continue
            if context.failed_step.id not in step.depends_on:
                filtered.append(step)

        if not filtered:
            return PlannerDecision(
                kind="clarify",
                clarification_question=(
                    f"Unable to recover from failure in '{context.failed_step.id}': {context.error}"
                ),
                rationale="No alternative steps available after failure.",
            )

        return PlannerDecision(
            kind="plan",
            plan=ExecutionPlan(
                goal=context.original_goal.raw_goal,
                repository_url=current_url or None,
                completed_step_ids=sorted(completed_ids),
                explanation=(
                    f"Skipping failed step '{context.failed_step.id}' and continuing "
                    "remaining independent checks."
                ),
                expected_output="Partial repository review excluding unrecoverable step.",
                steps=filtered,
            ),
            rationale=f"Dropped failed step '{context.failed_step.id}' during replan.",
        )

    async def reflect(
        self,
        context: ReflectionContext,
        tool_descriptors: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> ReflectionDecision:
        """Deterministically propose bounded missing analysis steps if workspace is acquired."""
        max_steps = min(
            context.max_additional_steps,
            budget.max_reflection_steps,
            context.remaining_step_budget,
        )
        if max_steps <= 0:
            return ReflectionDecision(needs_more_analysis=False, rationale="No reflection budget.")

        available_tools = {d.get("name") for d in tool_descriptors if isinstance(d, dict)}
        completed_tools = {res.tool_name for res in context.completed_results.values()}
        if "github_acquire" not in completed_tools:
            return ReflectionDecision(
                needs_more_analysis=False,
                rationale="Repository source was not acquired; no follow-up file scans possible.",
            )

        acquire_step_id = next(
            (
                sid
                for sid, res in context.completed_results.items()
                if res.tool_name == "github_acquire"
            ),
            None,
        )
        completed_ids = set(context.completed_results.keys())
        files_listed: list[str] = []
        for res in context.completed_results.values():
            if res.tool_name == "repo_list_files" and isinstance(res.data.get("files"), list):
                files_listed = [str(f) for f in res.data["files"]]
                break

        has_py = any(f.endswith(".py") for f in files_listed) or not files_listed
        has_manifest = any(
            f.endswith(("requirements.txt", "poetry.lock", "pyproject.toml")) for f in files_listed
        )

        candidates: list[tuple[str, str, str, dict[str, Any]]] = []
        if has_py and "ruff_analyze" in available_tools and "ruff_analyze" not in completed_tools:
            candidates.append(
                ("reflect_ruff", "ruff_analyze", "Run Ruff lint check missed in initial plan", {})
            )
        if (
            has_py
            and "radon_complexity" in available_tools
            and "radon_complexity" not in completed_tools
        ):
            candidates.append(
                (
                    "reflect_radon",
                    "radon_complexity",
                    "Run Radon complexity check missed in initial plan",
                    {},
                )
            )
        if has_py and "bandit_scan" in available_tools and "bandit_scan" not in completed_tools:
            candidates.append(
                (
                    "reflect_bandit",
                    "bandit_scan",
                    "Run Bandit security scan missed in initial plan",
                    {},
                )
            )
        if (
            has_manifest
            and "osv_dependency_scan" in available_tools
            and "osv_dependency_scan" not in completed_tools
        ):
            candidates.append(
                (
                    "reflect_osv",
                    "osv_dependency_scan",
                    "Run OSV dependency CVE scan for detected manifest",
                    {},
                )
            )

        steps: list[PlanStep] = []
        missing_areas: list[str] = []
        for step_id, tool_name, title, args in candidates:
            if len(steps) >= max_steps:
                break
            if step_id in completed_ids:
                continue
            deps = [acquire_step_id] if acquire_step_id else []
            steps.append(
                PlanStep(
                    id=step_id,
                    title=title,
                    purpose=title,
                    tool_name=tool_name,
                    arguments=args,
                    depends_on=deps,
                    failure_policy=FailurePolicy.RETRY_AND_SKIP,
                    max_retries=min(1, budget.max_retries_per_step),
                    critical=False,
                )
            )
            missing_areas.append(tool_name)

        if not steps:
            return ReflectionDecision(
                needs_more_analysis=False,
                rationale="All relevant analysis tools have already executed.",
            )

        return ReflectionDecision(
            needs_more_analysis=True,
            rationale=f"Identified {len(steps)} missing analysis step(s) during reflection.",
            missing_areas=missing_areas,
            additional_steps=steps,
        )
