"""Reusable runner helpers for configured implementation daemons."""

from __future__ import annotations

import argparse
import logging
import math
import os
import hashlib
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from ..objectives.scan_receipts import RefillScanResult
from ..core.wrapper_utils import (
    AgentSupervisorNamespacePaths,
    with_default,
    with_repeated_default,
)
from ..runtime.event_log import append_jsonl_event
from ..runtime.configured_board_live_capsule import (
    ConfiguredBoardLiveCapsuleAdmission,
)


DAEMON_HOOK_TIMEOUT_ENV = "IPFS_ACCELERATE_AGENT_DAEMON_HOOK_TIMEOUT_SECONDS"
DEFAULT_DAEMON_HOOK_TIMEOUT_SECONDS = 60.0
IDLE_DAEMON_PASS_LOG_INTERVAL_SECONDS = 300.0


def daemon_pass_is_idle(result: Mapping[str, Any]) -> bool:
    """Return whether a pass made no durable or implementation progress."""

    return (
        result.get("unchanged") is True
        and int(result.get("write_count", 0) or 0) == 0
        and not result.get("implementation_result")
        and not result.get("merge_reconciliation")
        and not result.get("completion_receipt_writes")
        and not result.get("retry_budget_resets")
    )


def compact_daemon_pass_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Build the bounded operator heartbeat used for an idle daemon pass."""

    keys = (
        "task_count",
        "completed_count",
        "ready_count",
        "blocked_count",
        "active_task_id",
        "selection_idle_reason",
        "source_digest",
        "wake_kinds",
        "requirement_id",
    )
    compact = {key: result[key] for key in keys if key in result}
    wait = result.get("assignment_wait")
    if isinstance(wait, Mapping):
        compact["assignment_wait"] = {
            key: wait[key] for key in (
                "status", "request_id", "generation", "reason", "event_created"
            ) if key in wait
        }
        compact["assignment_wait"]["notification_acknowledged"] = wait.get("delivery") is not None
    return compact


def log_daemon_pass_result(
    logger: logging.Logger,
    pass_complete_message: str,
    result: Mapping[str, Any],
    *,
    emit_idle_info: bool,
) -> None:
    """Log changed passes in full and throttle bounded summaries for idle passes."""

    if not daemon_pass_is_idle(result):
        logger.info(pass_complete_message, result)
        return
    logger.debug("Full idle daemon pass result: %s", result)
    if emit_idle_info:
        logger.info(pass_complete_message, compact_daemon_pass_result(result))


def bounded_daemon_wait_timeout(
    result: Mapping[str, Any],
    *,
    default_timeout: float,
) -> float:
    """Return the configured wait bounded by a daemon's durable retry schedule."""

    timeout = max(0.0, float(default_timeout))
    retry_after = result.get("next_wake_after_seconds")
    if isinstance(retry_after, bool) or not isinstance(retry_after, (int, float)):
        return timeout
    retry_after = float(retry_after)
    if not math.isfinite(retry_after):
        return timeout
    return min(timeout, max(0.0, retry_after))


class DaemonHookTimeoutError(TimeoutError):
    """Raised when a daemon before/after hook exceeds its bounded runtime."""


@dataclass(frozen=True)
class ImplementationDaemonRunContext:
    """Runtime paths and parsed arguments shared with daemon loop hooks."""

    parsed: argparse.Namespace
    state_path: Path
    strategy_path: Path
    events_path: Path
    pass_index: int = 0
    assignment_request: Mapping[str, Any] | None = None

    def for_pass(
        self, pass_index: int, *, assignment_request: Mapping[str, Any] | None = None,
    ) -> "ImplementationDaemonRunContext":
        return ImplementationDaemonRunContext(
            parsed=self.parsed,
            state_path=self.state_path,
            strategy_path=self.strategy_path,
            events_path=self.events_path,
            pass_index=pass_index,
            assignment_request=assignment_request,
        )


DaemonLoopHookCallback = Callable[[ImplementationDaemonRunContext], Any]
DaemonRefillRecordCallback = Callable[..., Any]
DaemonBootstrapPathCallback = Callable[[Mapping[str, Path | str]], Any]
DaemonBootstrapHookFactory = Callable[[Mapping[str, Path | str]], Sequence["DaemonLoopHook"]]
DaemonBootstrapExtraKwargsFactory = Callable[[Mapping[str, Path | str]], Mapping[str, Any] | None]
DaemonMergeResolverCommand = str | Callable[[], str]


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class DaemonLoopHook:
    """One before/after or assignment-needed hook in the existing loop."""

    phase: str
    message: str
    callback: DaemonLoopHookCallback
    log_level: int = logging.WARNING


RefillHookEntry = tuple[str, DaemonLoopHookCallback]


@dataclass(frozen=True)
class ConfiguredImplementationDaemonRunner:
    """Project-bound runner wiring for a configured implementation daemon."""

    repo_root: Path
    logger: logging.Logger
    default_worktree_submodule_paths: Sequence[str] | None = None
    default_implementation_protected_paths: Sequence[str] | None = None
    default_objective_path: Path | None = None
    default_objective_bundle_dir: Path | None = None
    pass_complete_message: str = "Portal implementation daemon pass complete: %s"

    def run_configured(
        self,
        argv: Sequence[str],
        *,
        hooks: Sequence[DaemonLoopHook] = (),
        pass_complete_message: str | None = None,
    ) -> Any:
        """Run a configured implementation daemon using this project binding."""

        return run_configured_portal_implementation_daemon(
            argv,
            repo_root=self.repo_root,
            logger=self.logger,
            default_worktree_submodule_paths=self.default_worktree_submodule_paths,
            default_implementation_protected_paths=self.default_implementation_protected_paths,
            default_objective_path=self.default_objective_path,
            default_objective_bundle_dir=self.default_objective_bundle_dir,
            hooks=hooks,
            pass_complete_message=pass_complete_message or self.pass_complete_message,
        )

    def run_configured_from_paths(
        self,
        argv: Sequence[str],
        paths: Mapping[str, Path | str],
        *,
        task_prefix: str,
        state_prefix: str,
        todo_path_key: str = "todo_path",
        state_dir_key: str = "state_dir",
        worktree_root_key: str = "worktree_root",
        todo_path_flag: str = "--todo-path",
        objective_path_key: str | None = None,
        objective_path: Path | str | None = None,
        objective_bundle_dir_key: str | None = None,
        objective_bundle_dir: Path | str | None = None,
        llm_merge_resolver_command: str = "",
        worktree_submodule_paths: Sequence[str] = (),
        hooks: Sequence[DaemonLoopHook] = (),
        pass_complete_message: str | None = None,
    ) -> Any:
        """Apply path-derived defaults and run this configured daemon."""

        args = apply_portal_implementation_daemon_defaults_from_paths(
            argv,
            paths,
            task_prefix=task_prefix,
            state_prefix=state_prefix,
            todo_path_key=todo_path_key,
            state_dir_key=state_dir_key,
            worktree_root_key=worktree_root_key,
            todo_path_flag=todo_path_flag,
            objective_path_key=objective_path_key,
            objective_path=objective_path,
            objective_bundle_dir_key=objective_bundle_dir_key,
            objective_bundle_dir=objective_bundle_dir,
            llm_merge_resolver_command=llm_merge_resolver_command,
            worktree_submodule_paths=worktree_submodule_paths,
        )
        return self.run_configured(
            args,
            hooks=hooks,
            pass_complete_message=pass_complete_message,
        )

    def run_configured_from_bootstrap(
        self,
        argv: Sequence[str],
        *,
        ensure_paths: Callable[[], Mapping[str, Path | str]],
        task_prefix: str,
        state_prefix: str,
        enter_runtime_environment: Callable[[], Any] | None = None,
        enter_runtime_before_paths: bool = False,
        path_callbacks: Sequence[DaemonBootstrapPathCallback] = (),
        hooks_factory: DaemonBootstrapHookFactory | None = None,
        hooks: Sequence[DaemonLoopHook] = (),
        todo_path_key: str = "todo_path",
        state_dir_key: str = "state_dir",
        worktree_root_key: str = "worktree_root",
        todo_path_flag: str = "--todo-path",
        objective_path_key: str | None = None,
        objective_path: Path | str | None = None,
        objective_bundle_dir_key: str | None = None,
        objective_bundle_dir: Path | str | None = None,
        llm_merge_resolver_command: DaemonMergeResolverCommand = "",
        worktree_submodule_paths: Sequence[str] = (),
        pass_complete_message: str | None = None,
    ) -> Any:
        """Resolve bootstrap paths, run project callbacks, and start the daemon."""

        if enter_runtime_environment is not None and enter_runtime_before_paths:
            enter_runtime_environment()
        paths = ensure_paths()
        if enter_runtime_environment is not None and not enter_runtime_before_paths:
            enter_runtime_environment()
        for callback in path_callbacks:
            callback(paths)
        effective_hooks = hooks_factory(paths) if hooks_factory is not None else hooks
        return self.run_configured_from_paths(
            argv,
            paths,
            task_prefix=task_prefix,
            state_prefix=state_prefix,
            todo_path_key=todo_path_key,
            state_dir_key=state_dir_key,
            worktree_root_key=worktree_root_key,
            todo_path_flag=todo_path_flag,
            objective_path_key=objective_path_key,
            objective_path=objective_path,
            objective_bundle_dir_key=objective_bundle_dir_key,
            objective_bundle_dir=objective_bundle_dir,
            llm_merge_resolver_command=_resolved_daemon_merge_resolver_command(
                llm_merge_resolver_command
            ),
            worktree_submodule_paths=worktree_submodule_paths,
            hooks=effective_hooks,
            pass_complete_message=pass_complete_message,
        )

    def run_namespace_configured_from_bootstrap(
        self,
        argv: Sequence[str],
        *,
        ensure_paths: Callable[[], Mapping[str, Path | str]],
        namespace_paths: AgentSupervisorNamespacePaths,
        task_prefix: str,
        state_prefix: str,
        use_bootstrap_keys: bool = False,
        enter_runtime_environment: Callable[[], Any] | None = None,
        enter_runtime_before_paths: bool = False,
        path_callbacks: Sequence[DaemonBootstrapPathCallback] = (),
        hooks_factory: DaemonBootstrapHookFactory | None = None,
        hooks: Sequence[DaemonLoopHook] = (),
        todo_path_key: str = "todo_path",
        state_dir_key: str = "state_dir",
        worktree_root_key: str = "worktree_root",
        todo_path_flag: str = "--todo-path",
        objective_path_key: str | None = None,
        objective_path: Path | str | None = None,
        objective_bundle_dir_key: str | None = None,
        objective_bundle_dir: Path | str | None = None,
        llm_merge_resolver_command: DaemonMergeResolverCommand = "",
        worktree_submodule_paths: Sequence[str] = (),
        pass_complete_message: str | None = None,
    ) -> Any:
        """Run a configured daemon using standard namespace path defaults."""

        resolved_objective_bundle_dir_key = objective_bundle_dir_key
        resolved_objective_bundle_dir = objective_bundle_dir
        if resolved_objective_bundle_dir_key is None and resolved_objective_bundle_dir is None:
            if use_bootstrap_keys:
                resolved_objective_bundle_dir_key = "objective_bundle_dir"
            else:
                resolved_objective_bundle_dir = namespace_paths.objective_bundle_dir

        return self.run_configured_from_bootstrap(
            argv,
            ensure_paths=ensure_paths,
            enter_runtime_environment=enter_runtime_environment,
            enter_runtime_before_paths=enter_runtime_before_paths,
            path_callbacks=path_callbacks,
            hooks_factory=hooks_factory,
            hooks=hooks,
            todo_path_key=todo_path_key,
            state_dir_key=state_dir_key,
            worktree_root_key=worktree_root_key,
            todo_path_flag=todo_path_flag,
            task_prefix=task_prefix,
            state_prefix=state_prefix,
            objective_path_key=objective_path_key,
            objective_path=objective_path,
            objective_bundle_dir_key=resolved_objective_bundle_dir_key,
            objective_bundle_dir=resolved_objective_bundle_dir,
            llm_merge_resolver_command=llm_merge_resolver_command,
            worktree_submodule_paths=worktree_submodule_paths,
            pass_complete_message=pass_complete_message,
        )


@dataclass(frozen=True)
class ConfiguredDaemonBootstrapRunner:
    """Reusable bootstrap/run wiring for a project implementation daemon wrapper."""

    runner: ConfiguredImplementationDaemonRunner
    ensure_paths: Callable[[], Mapping[str, Path | str]]
    task_prefix: str
    state_prefix: str
    namespace_paths: AgentSupervisorNamespacePaths | None = None
    use_bootstrap_keys: bool = False
    enter_runtime_environment: Callable[[], Any] | None = None
    enter_runtime_before_paths: bool = False
    path_callbacks: Sequence[DaemonBootstrapPathCallback] = ()
    hooks_factory: DaemonBootstrapHookFactory | None = None
    hooks: Sequence[DaemonLoopHook] = ()
    todo_path_key: str = "todo_path"
    state_dir_key: str = "state_dir"
    worktree_root_key: str = "worktree_root"
    todo_path_flag: str = "--todo-path"
    objective_path_key: str | None = None
    objective_path: Path | str | None = None
    objective_bundle_dir_key: str | None = None
    objective_bundle_dir: Path | str | None = None
    llm_merge_resolver_command: DaemonMergeResolverCommand = ""
    worktree_submodule_paths: Sequence[str] = ()
    pass_complete_message: str | None = None

    def run(self, argv: Sequence[str] | None = None) -> Any:
        """Run the configured implementation daemon from bootstrap paths."""

        args = list(sys.argv[1:] if argv is None else argv)
        kwargs: dict[str, Any] = {
            "ensure_paths": self.ensure_paths,
            "enter_runtime_environment": self.enter_runtime_environment,
            "enter_runtime_before_paths": self.enter_runtime_before_paths,
            "path_callbacks": self.path_callbacks,
            "hooks_factory": self.hooks_factory,
            "hooks": self.hooks,
            "todo_path_key": self.todo_path_key,
            "state_dir_key": self.state_dir_key,
            "worktree_root_key": self.worktree_root_key,
            "todo_path_flag": self.todo_path_flag,
            "task_prefix": self.task_prefix,
            "state_prefix": self.state_prefix,
            "objective_path_key": self.objective_path_key,
            "objective_path": self.objective_path,
            "objective_bundle_dir_key": self.objective_bundle_dir_key,
            "objective_bundle_dir": self.objective_bundle_dir,
            "llm_merge_resolver_command": self.llm_merge_resolver_command,
            "worktree_submodule_paths": self.worktree_submodule_paths,
            "pass_complete_message": self.pass_complete_message,
        }
        if self.namespace_paths is not None:
            kwargs["namespace_paths"] = self.namespace_paths
            kwargs["use_bootstrap_keys"] = self.use_bootstrap_keys
            return self.runner.run_namespace_configured_from_bootstrap(args, **kwargs)
        return self.runner.run_configured_from_bootstrap(args, **kwargs)


def build_configured_daemon_bootstrap_runner(
    *,
    runner: ConfiguredImplementationDaemonRunner,
    ensure_paths: Callable[[], Mapping[str, Path | str]],
    task_prefix: str,
    state_prefix: str,
    namespace_paths: AgentSupervisorNamespacePaths | None = None,
    use_bootstrap_keys: bool = False,
    enter_runtime_environment: Callable[[], Any] | None = None,
    enter_runtime_before_paths: bool = False,
    path_callbacks: Sequence[DaemonBootstrapPathCallback] = (),
    hooks_factory: DaemonBootstrapHookFactory | None = None,
    hooks: Sequence[DaemonLoopHook] = (),
    todo_path_key: str = "todo_path",
    state_dir_key: str = "state_dir",
    worktree_root_key: str = "worktree_root",
    todo_path_flag: str = "--todo-path",
    objective_path_key: str | None = None,
    objective_path: Path | str | None = None,
    objective_bundle_dir_key: str | None = None,
    objective_bundle_dir: Path | str | None = None,
    llm_merge_resolver_command: DaemonMergeResolverCommand = "",
    worktree_submodule_paths: Sequence[str] = (),
    pass_complete_message: str | None = None,
) -> ConfiguredDaemonBootstrapRunner:
    """Build reusable daemon bootstrap/run wiring for a project wrapper."""

    return ConfiguredDaemonBootstrapRunner(
        runner=runner,
        ensure_paths=ensure_paths,
        task_prefix=task_prefix,
        state_prefix=state_prefix,
        namespace_paths=namespace_paths,
        use_bootstrap_keys=use_bootstrap_keys,
        enter_runtime_environment=enter_runtime_environment,
        enter_runtime_before_paths=enter_runtime_before_paths,
        path_callbacks=tuple(path_callbacks),
        hooks_factory=hooks_factory,
        hooks=tuple(hooks),
        todo_path_key=todo_path_key,
        state_dir_key=state_dir_key,
        worktree_root_key=worktree_root_key,
        todo_path_flag=todo_path_flag,
        objective_path_key=objective_path_key,
        objective_path=objective_path,
        objective_bundle_dir_key=objective_bundle_dir_key,
        objective_bundle_dir=objective_bundle_dir,
        llm_merge_resolver_command=llm_merge_resolver_command,
        worktree_submodule_paths=tuple(worktree_submodule_paths),
        pass_complete_message=pass_complete_message,
    )


def build_configured_implementation_daemon_runner(
    *,
    repo_root: Path | str,
    logger: logging.Logger,
    default_worktree_submodule_paths: Sequence[str] | None = None,
    default_implementation_protected_paths: Sequence[str] | None = None,
    default_objective_path: Path | str | None = None,
    default_objective_bundle_dir: Path | str | None = None,
    pass_complete_message: str = "Portal implementation daemon pass complete: %s",
) -> ConfiguredImplementationDaemonRunner:
    """Build reusable daemon runner wiring bound to a project repository."""

    return ConfiguredImplementationDaemonRunner(
        repo_root=Path(repo_root),
        logger=logger,
        default_worktree_submodule_paths=(
            tuple(default_worktree_submodule_paths)
            if default_worktree_submodule_paths is not None
            else None
        ),
        default_implementation_protected_paths=(
            tuple(default_implementation_protected_paths)
            if default_implementation_protected_paths is not None
            else None
        ),
        default_objective_path=(
            Path(default_objective_path) if default_objective_path is not None else None
        ),
        default_objective_bundle_dir=(
            Path(default_objective_bundle_dir) if default_objective_bundle_dir is not None else None
        ),
        pass_complete_message=pass_complete_message,
    )


def build_namespace_configured_implementation_daemon_runner(
    *,
    repo_root: Path | str,
    logger: logging.Logger,
    namespace_paths: AgentSupervisorNamespacePaths,
    default_worktree_submodule_paths: Sequence[str] | None = None,
    default_implementation_protected_paths: Sequence[str] | None = None,
    default_objective_path: Path | str | None = None,
    default_objective_bundle_dir: Path | str | None = None,
    pass_complete_message: str = "Portal implementation daemon pass complete: %s",
) -> ConfiguredImplementationDaemonRunner:
    """Build a configured daemon runner using conventional namespace defaults."""

    return build_configured_implementation_daemon_runner(
        repo_root=repo_root,
        logger=logger,
        default_worktree_submodule_paths=default_worktree_submodule_paths,
        default_implementation_protected_paths=default_implementation_protected_paths,
        default_objective_path=default_objective_path,
        default_objective_bundle_dir=(
            default_objective_bundle_dir
            if default_objective_bundle_dir is not None
            else namespace_paths.objective_bundle_dir
        ),
        pass_complete_message=pass_complete_message,
    )


def build_namespace_daemon_bootstrap_runner(
    *,
    repo_root: Path | str,
    logger: logging.Logger,
    namespace_paths: AgentSupervisorNamespacePaths,
    ensure_paths: Callable[[], Mapping[str, Path | str]],
    task_prefix: str,
    state_prefix: str,
    default_worktree_submodule_paths: Sequence[str] | None = None,
    default_implementation_protected_paths: Sequence[str] | None = None,
    default_objective_path: Path | str | None = None,
    default_objective_bundle_dir: Path | str | None = None,
    pass_complete_message: str = "Portal implementation daemon pass complete: %s",
    use_bootstrap_keys: bool = False,
    enter_runtime_environment: Callable[[], Any] | None = None,
    enter_runtime_before_paths: bool = False,
    path_callbacks: Sequence[DaemonBootstrapPathCallback] = (),
    hooks_factory: DaemonBootstrapHookFactory | None = None,
    hooks: Sequence[DaemonLoopHook] = (),
    todo_path_key: str = "todo_path",
    state_dir_key: str = "state_dir",
    worktree_root_key: str = "worktree_root",
    todo_path_flag: str = "--todo-path",
    objective_path_key: str | None = None,
    objective_path: Path | str | None = None,
    objective_bundle_dir_key: str | None = None,
    objective_bundle_dir: Path | str | None = None,
    llm_merge_resolver_command: DaemonMergeResolverCommand = "",
    worktree_submodule_paths: Sequence[str] | None = None,
    run_pass_complete_message: str | None = None,
) -> ConfiguredDaemonBootstrapRunner:
    """Build a namespace-scoped daemon bootstrap runner with reusable defaults."""

    runner = build_namespace_configured_implementation_daemon_runner(
        repo_root=repo_root,
        logger=logger,
        namespace_paths=namespace_paths,
        default_worktree_submodule_paths=default_worktree_submodule_paths,
        default_implementation_protected_paths=default_implementation_protected_paths,
        default_objective_path=default_objective_path,
        default_objective_bundle_dir=default_objective_bundle_dir,
        pass_complete_message=pass_complete_message,
    )
    effective_worktree_submodule_paths = (
        tuple(worktree_submodule_paths)
        if worktree_submodule_paths is not None
        else tuple(default_worktree_submodule_paths or ())
    )
    return build_configured_daemon_bootstrap_runner(
        runner=runner,
        ensure_paths=ensure_paths,
        namespace_paths=namespace_paths,
        use_bootstrap_keys=use_bootstrap_keys,
        enter_runtime_environment=enter_runtime_environment,
        enter_runtime_before_paths=enter_runtime_before_paths,
        path_callbacks=path_callbacks,
        hooks_factory=hooks_factory,
        hooks=hooks,
        todo_path_key=todo_path_key,
        state_dir_key=state_dir_key,
        worktree_root_key=worktree_root_key,
        todo_path_flag=todo_path_flag,
        task_prefix=task_prefix,
        state_prefix=state_prefix,
        objective_path_key=objective_path_key,
        objective_path=objective_path,
        objective_bundle_dir_key=objective_bundle_dir_key,
        objective_bundle_dir=objective_bundle_dir,
        llm_merge_resolver_command=llm_merge_resolver_command,
        worktree_submodule_paths=effective_worktree_submodule_paths,
        pass_complete_message=run_pass_complete_message,
    )


def _with_extra_kwargs(
    kwargs: dict[str, Any],
    extra_kwargs: dict[str, Any] | None,
) -> dict[str, Any]:
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    return kwargs


def _resolved_daemon_merge_resolver_command(command: DaemonMergeResolverCommand) -> str:
    if callable(command):
        command = command()
    return str(command or "").strip()


def _extra_kwargs_from_factory(
    paths: Mapping[str, Path | str],
    *,
    values: Mapping[str, Any] | None = None,
    factory: DaemonBootstrapExtraKwargsFactory | None = None,
) -> dict[str, Any] | None:
    kwargs = dict(values or {})
    if factory is not None:
        kwargs.update(factory(paths) or {})
    return kwargs or None


@dataclass(frozen=True)
class ImplementationDaemonDefaults:
    """Default CLI values for a project-specific implementation daemon wrapper."""

    todo_path: Path
    state_dir: Path
    task_prefix: str
    state_prefix: str
    worktree_root: Path
    todo_path_flag: str = "--todo-path"
    objective_path: Path | None = None
    objective_bundle_dir: Path | None = None
    llm_merge_resolver_command: str = ""
    worktree_submodule_paths: Sequence[str] = ()


def _path_from_mapping(paths: Mapping[str, Path | str], key: str) -> Path:
    return Path(paths[key])


def _optional_path_from_mapping(
    paths: Mapping[str, Path | str],
    *,
    key: str | None = None,
    value: Path | str | None = None,
) -> Path | None:
    if value is not None:
        return Path(value)
    if key is None:
        return None
    return _path_from_mapping(paths, key)


def build_implementation_daemon_defaults_from_paths(
    paths: Mapping[str, Path | str],
    *,
    task_prefix: str,
    state_prefix: str,
    todo_path_key: str = "todo_path",
    state_dir_key: str = "state_dir",
    worktree_root_key: str = "worktree_root",
    todo_path_flag: str = "--todo-path",
    objective_path_key: str | None = None,
    objective_path: Path | str | None = None,
    objective_bundle_dir_key: str | None = None,
    objective_bundle_dir: Path | str | None = None,
    llm_merge_resolver_command: str = "",
    worktree_submodule_paths: Sequence[str] = (),
) -> ImplementationDaemonDefaults:
    """Build reusable implementation-daemon defaults from resolved wrapper paths."""

    return ImplementationDaemonDefaults(
        todo_path=_path_from_mapping(paths, todo_path_key),
        state_dir=_path_from_mapping(paths, state_dir_key),
        task_prefix=task_prefix,
        state_prefix=state_prefix,
        worktree_root=_path_from_mapping(paths, worktree_root_key),
        todo_path_flag=todo_path_flag,
        objective_path=_optional_path_from_mapping(
            paths, key=objective_path_key, value=objective_path
        ),
        objective_bundle_dir=_optional_path_from_mapping(
            paths,
            key=objective_bundle_dir_key,
            value=objective_bundle_dir,
        ),
        llm_merge_resolver_command=str(llm_merge_resolver_command or "").strip(),
        worktree_submodule_paths=worktree_submodule_paths,
    )


def _with_optional_default(args: Sequence[str], flag: str, value: object | None) -> list[str]:
    if value is None:
        return list(args)
    return with_default(args, flag, str(value))


def apply_portal_implementation_daemon_defaults(
    argv: Sequence[str],
    *,
    defaults: ImplementationDaemonDefaults,
) -> list[str]:
    """Apply reusable implementation-daemon CLI defaults to ``argv``."""

    args = list(argv)
    args = with_default(args, defaults.todo_path_flag, str(defaults.todo_path))
    args = with_default(args, "--state-dir", str(defaults.state_dir))
    args = with_default(args, "--task-prefix", defaults.task_prefix)
    args = with_default(args, "--state-prefix", defaults.state_prefix)
    args = with_default(args, "--worktree-root", str(defaults.worktree_root))
    args = _with_optional_default(args, "--objective-path", defaults.objective_path)
    args = _with_optional_default(args, "--objective-bundle-dir", defaults.objective_bundle_dir)
    if defaults.llm_merge_resolver_command:
        args = with_default(
            args, "--llm-merge-resolver-command", defaults.llm_merge_resolver_command
        )
    if defaults.worktree_submodule_paths:
        args = with_repeated_default(
            args, "--worktree-submodule-path", defaults.worktree_submodule_paths
        )
    return args


def apply_portal_implementation_daemon_defaults_from_paths(
    argv: Sequence[str],
    paths: Mapping[str, Path | str],
    *,
    task_prefix: str,
    state_prefix: str,
    todo_path_key: str = "todo_path",
    state_dir_key: str = "state_dir",
    worktree_root_key: str = "worktree_root",
    todo_path_flag: str = "--todo-path",
    objective_path_key: str | None = None,
    objective_path: Path | str | None = None,
    objective_bundle_dir_key: str | None = None,
    objective_bundle_dir: Path | str | None = None,
    llm_merge_resolver_command: str = "",
    worktree_submodule_paths: Sequence[str] = (),
) -> list[str]:
    """Apply implementation-daemon CLI defaults directly from resolved wrapper paths."""

    return apply_portal_implementation_daemon_defaults(
        argv,
        defaults=build_implementation_daemon_defaults_from_paths(
            paths,
            task_prefix=task_prefix,
            state_prefix=state_prefix,
            todo_path_key=todo_path_key,
            state_dir_key=state_dir_key,
            worktree_root_key=worktree_root_key,
            todo_path_flag=todo_path_flag,
            objective_path_key=objective_path_key,
            objective_path=objective_path,
            objective_bundle_dir_key=objective_bundle_dir_key,
            objective_bundle_dir=objective_bundle_dir,
            llm_merge_resolver_command=llm_merge_resolver_command,
            worktree_submodule_paths=worktree_submodule_paths,
        ),
    )


def _ordered_refill_entries(
    entries: Sequence[RefillHookEntry],
    order: Sequence[str] | None,
) -> list[RefillHookEntry]:
    if order is None:
        return list(entries)
    by_name = {name: callback for name, callback in entries}
    ordered: list[RefillHookEntry] = [(name, by_name[name]) for name in order if name in by_name]
    ordered_names = {name for name, _callback in ordered}
    ordered.extend((name, callback) for name, callback in entries if name not in ordered_names)
    return ordered


def _refill_hook_message(
    *,
    scope_label: str,
    finding_label: str,
    phase_label: str,
    runner_label: str,
) -> str:
    label = " ".join(part for part in (scope_label.strip(), finding_label.strip()) if part)
    return f"Recorded {label} findings {phase_label} {runner_label} pass: %s"


def build_daemon_refill_hooks(
    entries: Sequence[RefillHookEntry],
    *,
    scope_label: str = "",
    before: bool = True,
    after: bool = True,
    after_order: Sequence[str] | None = None,
    log_level: int = logging.WARNING,
) -> tuple[DaemonLoopHook, ...]:
    """Build standard before/after refill hooks for a daemon wrapper."""

    hooks: list[DaemonLoopHook] = []
    if before:
        hooks.extend(
            DaemonLoopHook(
                "before",
                _refill_hook_message(
                    scope_label=scope_label,
                    finding_label=finding_label,
                    phase_label="before",
                    runner_label="daemon",
                ),
                callback,
                log_level=log_level,
            )
            for finding_label, callback in entries
        )
    if after:
        hooks.extend(
            DaemonLoopHook(
                "after",
                _refill_hook_message(
                    scope_label=scope_label,
                    finding_label=finding_label,
                    phase_label="after",
                    runner_label="daemon",
                ),
                callback,
                log_level=log_level,
            )
            for finding_label, callback in _ordered_refill_entries(entries, after_order)
        )
    return tuple(hooks)


def build_daemon_objective_refill_callback(
    callback: DaemonRefillRecordCallback,
    *,
    discovery_dir: Path,
    objective_path: Path | None = None,
    repo_root: Path | None = None,
    extra_kwargs: dict[str, Any] | None = None,
) -> DaemonLoopHookCallback:
    """Build a daemon hook that records objective-refill findings."""

    def hook(ctx: ImplementationDaemonRunContext) -> Any:
        kwargs: dict[str, Any] = {
            "todo_path": ctx.parsed.todo_path,
            "state_path": ctx.state_path,
            "strategy_path": ctx.strategy_path,
            "discovery_dir": discovery_dir,
            "task_header_prefix": ctx.parsed.task_prefix,
        }
        resolved_objective_path = getattr(ctx.parsed, "objective_path", None) or objective_path
        if resolved_objective_path is not None:
            kwargs["objective_path"] = resolved_objective_path
        if repo_root is not None:
            kwargs["repo_root"] = repo_root
        bundle_dir = getattr(ctx.parsed, "objective_bundle_dir", None)
        if bundle_dir is not None:
            kwargs["bundle_dir"] = bundle_dir
        for attr, key in (
            ("objective_scan_min_open_tasks", "min_open_tasks"),
            ("objective_scan_max_findings", "max_findings"),
            ("objective_scan_cooldown_seconds", "cooldown_seconds"),
            ("objective_surplus_findings_per_goal", "surplus_findings_per_goal"),
            ("objective_surplus_min_terms_per_todo", "surplus_min_terms_per_todo"),
        ):
            value = getattr(ctx.parsed, attr, None)
            if value is not None:
                kwargs[key] = value
        return callback(**_with_extra_kwargs(kwargs, extra_kwargs))

    return hook


def build_daemon_codebase_scan_refill_callback(
    callback: DaemonRefillRecordCallback,
    *,
    discovery_dir: Path,
    objective_path: Path | None = None,
    repo_root: Path | None = None,
    extra_kwargs: dict[str, Any] | None = None,
) -> DaemonLoopHookCallback:
    """Build a daemon hook that records codebase-scan findings."""

    def hook(ctx: ImplementationDaemonRunContext) -> Any:
        kwargs: dict[str, Any] = {
            "todo_path": ctx.parsed.todo_path,
            "state_path": ctx.state_path,
            "strategy_path": ctx.strategy_path,
            "discovery_dir": discovery_dir,
            "task_header_prefix": ctx.parsed.task_prefix,
        }
        if repo_root is not None:
            kwargs["repo_root"] = repo_root
        resolved_objective_path = getattr(ctx.parsed, "objective_path", None) or objective_path
        if resolved_objective_path is not None:
            kwargs["objective_path"] = resolved_objective_path
        bundle_dir = getattr(ctx.parsed, "objective_bundle_dir", None)
        if bundle_dir is not None:
            kwargs["bundle_dir"] = bundle_dir
        for attr, key in (
            ("codebase_scan_min_open_tasks", "min_open_tasks"),
            ("codebase_scan_max_findings", "max_findings"),
            ("codebase_scan_cooldown_seconds", "cooldown_seconds"),
        ):
            value = getattr(ctx.parsed, attr, None)
            if value is not None:
                kwargs[key] = value
        return callback(**_with_extra_kwargs(kwargs, extra_kwargs))

    return hook


def build_daemon_retry_budget_refill_callback(
    callback: DaemonRefillRecordCallback,
    *,
    discovery_dir: Path,
    extra_kwargs: dict[str, Any] | None = None,
) -> DaemonLoopHookCallback:
    """Build a daemon hook that records retry-budget findings."""

    def hook(ctx: ImplementationDaemonRunContext) -> Any:
        return callback(
            **_with_extra_kwargs(
                {
                    "todo_path": ctx.parsed.todo_path,
                    "events_path": ctx.events_path,
                    "strategy_path": ctx.strategy_path,
                    "discovery_dir": discovery_dir,
                    "task_header_prefix": ctx.parsed.task_prefix,
                },
                extra_kwargs,
            )
        )

    return hook


def build_daemon_refill_hooks_from_recorders(
    *,
    discovery_dir: Path,
    objective_recorder: DaemonRefillRecordCallback | None = None,
    codebase_scan_recorder: DaemonRefillRecordCallback | None = None,
    retry_budget_recorder: DaemonRefillRecordCallback | None = None,
    objective_path: Path | None = None,
    repo_root: Path | None = None,
    objective_extra_kwargs: dict[str, Any] | None = None,
    codebase_scan_extra_kwargs: dict[str, Any] | None = None,
    retry_budget_extra_kwargs: dict[str, Any] | None = None,
    scope_label: str = "",
    before: bool = True,
    after: bool = True,
    after_order: Sequence[str] | None = None,
    log_level: int = logging.WARNING,
) -> tuple[DaemonLoopHook, ...]:
    """Build standard daemon refill hooks from configured recorder callbacks."""

    entries: list[RefillHookEntry] = []
    if objective_recorder is not None:
        entries.append(
            (
                "objective-goal",
                build_daemon_objective_refill_callback(
                    objective_recorder,
                    discovery_dir=discovery_dir,
                    objective_path=objective_path,
                    repo_root=repo_root,
                    extra_kwargs=objective_extra_kwargs,
                ),
            )
        )
    if codebase_scan_recorder is not None:
        entries.append(
            (
                "codebase-scan",
                build_daemon_codebase_scan_refill_callback(
                    codebase_scan_recorder,
                    discovery_dir=discovery_dir,
                    objective_path=objective_path,
                    repo_root=repo_root,
                    extra_kwargs=codebase_scan_extra_kwargs,
                ),
            )
        )
    if retry_budget_recorder is not None:
        entries.append(
            (
                "retry-budget",
                build_daemon_retry_budget_refill_callback(
                    retry_budget_recorder,
                    discovery_dir=discovery_dir,
                    extra_kwargs=retry_budget_extra_kwargs,
                ),
            )
        )
    return build_daemon_refill_hooks(
        tuple(entries),
        scope_label=scope_label,
        before=before,
        after=after,
        after_order=after_order,
        log_level=log_level,
    )


def build_daemon_refill_hooks_factory_from_recorders(
    *,
    discovery_dir_key: str | None = None,
    discovery_dir: Path | str | None = None,
    objective_recorder: DaemonRefillRecordCallback | None = None,
    codebase_scan_recorder: DaemonRefillRecordCallback | None = None,
    retry_budget_recorder: DaemonRefillRecordCallback | None = None,
    objective_path_key: str | None = None,
    objective_path: Path | str | None = None,
    repo_root: Path | None = None,
    objective_extra_kwargs: Mapping[str, Any] | None = None,
    objective_extra_kwargs_factory: DaemonBootstrapExtraKwargsFactory | None = None,
    codebase_scan_extra_kwargs: Mapping[str, Any] | None = None,
    codebase_scan_extra_kwargs_factory: DaemonBootstrapExtraKwargsFactory | None = None,
    retry_budget_extra_kwargs: Mapping[str, Any] | None = None,
    retry_budget_extra_kwargs_factory: DaemonBootstrapExtraKwargsFactory | None = None,
    scope_label: str = "",
    before: bool = True,
    after: bool = True,
    after_order: Sequence[str] | None = None,
    log_level: int = logging.WARNING,
) -> DaemonBootstrapHookFactory:
    """Build a reusable bootstrap factory for daemon refill hooks."""

    def factory(paths: Mapping[str, Path | str]) -> tuple[DaemonLoopHook, ...]:
        resolved_discovery_dir = _optional_path_from_mapping(
            paths,
            key=discovery_dir_key,
            value=discovery_dir,
        )
        if resolved_discovery_dir is None:
            raise ValueError("discovery_dir or discovery_dir_key is required")
        return build_daemon_refill_hooks_from_recorders(
            objective_recorder=objective_recorder,
            codebase_scan_recorder=codebase_scan_recorder,
            retry_budget_recorder=retry_budget_recorder,
            discovery_dir=resolved_discovery_dir,
            objective_path=_optional_path_from_mapping(
                paths,
                key=objective_path_key,
                value=objective_path,
            ),
            repo_root=repo_root,
            objective_extra_kwargs=_extra_kwargs_from_factory(
                paths,
                values=objective_extra_kwargs,
                factory=objective_extra_kwargs_factory,
            ),
            codebase_scan_extra_kwargs=_extra_kwargs_from_factory(
                paths,
                values=codebase_scan_extra_kwargs,
                factory=codebase_scan_extra_kwargs_factory,
            ),
            retry_budget_extra_kwargs=_extra_kwargs_from_factory(
                paths,
                values=retry_budget_extra_kwargs,
                factory=retry_budget_extra_kwargs_factory,
            ),
            scope_label=scope_label,
            before=before,
            after=after,
            after_order=after_order,
            log_level=log_level,
        )

    return factory


def implementation_state_artifact_paths(
    state_dir: Path | str,
    state_prefix: str,
    *,
    supervisor_events: bool = False,
) -> dict[str, Path]:
    """Return standard task-state, strategy, and event-log artifact paths."""

    resolved_state_dir = Path(state_dir)
    resolved_state_prefix = str(state_prefix)
    paths = {
        "state_path": resolved_state_dir / f"{resolved_state_prefix}_task_state.json",
        "strategy_path": resolved_state_dir / f"{resolved_state_prefix}_strategy.json",
        "events_path": resolved_state_dir
        / f"{resolved_state_prefix}_{'supervisor_' if supervisor_events else ''}events.jsonl",
    }
    if supervisor_events:
        paths["daemon_events_path"] = resolved_state_dir / f"{resolved_state_prefix}_events.jsonl"
    return paths


def namespace_implementation_state_artifact_paths(
    namespace_paths: AgentSupervisorNamespacePaths,
    *,
    state_prefix: str | None = None,
    state_dir: Path | str | None = None,
    supervisor_events: bool = False,
) -> dict[str, Path]:
    """Return standard state artifacts for a supervisor namespace."""

    return implementation_state_artifact_paths(
        state_dir or namespace_paths.state_dir,
        state_prefix or namespace_paths.namespace,
        supervisor_events=supervisor_events,
    )


def implementation_state_paths(parsed: argparse.Namespace) -> dict[str, Path]:
    """Return standard task-state, strategy, and event-log paths for parsed daemon args."""

    return implementation_state_artifact_paths(
        Path(parsed.state_dir),
        str(parsed.state_prefix),
    )


def configure_daemon_logging(
    parsed: argparse.Namespace,
    *,
    log_format: str = "%(asctime)s %(levelname)s %(name)s: %(message)s",
) -> None:
    """Configure standard daemon logging from parsed implementation-daemon args."""

    level_name = str(getattr(parsed, "log_level", "INFO")).upper()
    logging.basicConfig(level=getattr(logging, level_name, logging.INFO), format=log_format)


def apply_merge_resolver_environment(parsed: argparse.Namespace) -> None:
    """Apply parsed LLM merge-resolver settings to the shared daemon environment."""

    from .implementation_daemon import (
        LLM_MERGE_RESOLVER_COMMAND_ENV,
        LLM_MERGE_RESOLVER_TIMEOUT_ENV,
    )

    command = str(getattr(parsed, "llm_merge_resolver_command", "") or "").strip()
    if command:
        os.environ[LLM_MERGE_RESOLVER_COMMAND_ENV] = command
    timeout_seconds = getattr(parsed, "llm_merge_resolver_timeout_seconds", None)
    if timeout_seconds is not None:
        os.environ[LLM_MERGE_RESOLVER_TIMEOUT_ENV] = str(timeout_seconds)


def resolve_database_implementation_paths(
    parsed: argparse.Namespace,
) -> dict[str, Path | None]:
    """Resolve control-plane database paths for database-authoritative execution.

    JSON queue/status/events/PID projections are intentionally optional and may
    be absent under database authority.
    """

    database_path = getattr(parsed, "database_path", None)
    if database_path is not None:
        database_path = Path(database_path)
    todo_path = getattr(parsed, "todo_path", None)
    if database_path is None and todo_path is not None:
        candidate = Path(todo_path)
        if candidate.suffix.lower() in {".duckdb", ".ddb"}:
            database_path = candidate
    coordination_path = getattr(parsed, "coordination_path", None)
    if coordination_path is not None:
        coordination_path = Path(coordination_path)
    return {
        "database_path": database_path,
        "coordination_path": coordination_path,
    }


def _mirror_database_portal_execution_binding(admission_cid: str) -> None:
    """Record that portal execution callbacks were bound. Paths are not stored."""

    try:
        from ipfs_accelerate_py.agent_supervisor.runtime.supervisor_meta_index import (
            mirror_work_record,
        )

        record_ref = str(admission_cid or "database-portal-execution")
        mirror_work_record(
            catalog_kind="metadata",
            record_kind="database_portal_execution_binding",
            record_ref=record_ref,
            subject_kind="record_cid",
            subject_ref=record_ref,
        )
    except Exception:
        pass


def bind_database_portal_execution_from_args(
    daemon: object,
    parsed: argparse.Namespace,
    *,
    repo_root: Path,
    portal_daemon_class: type,
    default_worktree_submodule_paths: Sequence[str] | None = None,
    default_implementation_protected_paths: Sequence[str] | None = None,
    default_objective_path: Path | None = None,
    default_objective_bundle_dir: Path | None = None,
    configured_board_live_admission: (
        ConfiguredBoardLiveCapsuleAdmission | None
    ) = None,
    task_repo_root_resolver: Callable[[str], Path] | None = None,
    provider_handoff_binder: Callable[..., Any] | None = None,
    candidate_reconciliation_loader: Callable[..., Any] | None = None,
) -> object | None:
    """Bind real Portal execution to a database daemon in production mode.

    DuckDB remains the task/claim/completion authority.  The Portal daemon is
    given only a private one-task projection beneath this lane's state
    directory, never the configured canonical Markdown board.
    """

    if not bool(getattr(parsed, "implement", False)):
        return None
    if task_repo_root_resolver is not None:
        return _bind_repository_routed_database_portal_execution(
            daemon, parsed, repo_root=repo_root,
            portal_daemon_class=portal_daemon_class,
            task_repo_root_resolver=task_repo_root_resolver,
            default_worktree_submodule_paths=default_worktree_submodule_paths,
            default_implementation_protected_paths=default_implementation_protected_paths,
            default_objective_path=default_objective_path,
            default_objective_bundle_dir=default_objective_bundle_dir,
            configured_board_live_admission=configured_board_live_admission,
            provider_handoff_binder=provider_handoff_binder,
            candidate_reconciliation_loader=candidate_reconciliation_loader,
        )
    from .database_portal_bridge import DatabasePortalExecutionBridge

    binder = getattr(daemon, "bind_execution_callbacks", None)
    task_source = getattr(daemon, "task_source", None)
    if not callable(binder) or task_source is None:
        raise RuntimeError(
            "production database daemon does not expose execution callback binding"
        )

    state_dir = Path(parsed.state_dir).absolute()
    state_dir.mkdir(parents=True, exist_ok=True)
    state_prefix = str(parsed.state_prefix or "database")
    attempt_root = state_dir / f"{state_prefix}_database_portal_attempts"
    worktree_submodule_paths = (
        getattr(parsed, "worktree_submodule_path", None)
        or default_worktree_submodule_paths
        or None
    )
    implementation_protected_paths = (
        getattr(parsed, "implementation_protected_path", None)
        or default_implementation_protected_paths
        or None
    )
    if (
        configured_board_live_admission is not None
        and not isinstance(
            configured_board_live_admission,
            ConfiguredBoardLiveCapsuleAdmission,
        )
    ):
        raise TypeError(
            "configured_board_live_admission must be a verified admission object"
        )
    configured_board_admission_cid = (
        configured_board_live_admission.admission_cid
        if configured_board_live_admission is not None
        else ""
    )

    def portal_factory(paths: Any, task_alias: str) -> object:
        from .portal_task_state_control_plane import bind_task_state_control_plane

        # This projection's execution state has no canonical completion
        # authority. Bind it to its sealed private attempt directory so an
        # ambient canonical Quack endpoint cannot redirect its reads/writes.
        state_database = paths.root / "portal-state.duckdb"
        if (
            paths.state.parent != paths.root
            or state_database.resolve(strict=False) != state_database
        ):
            raise ValueError("Portal state requires the exact private attempt directory")
        bind_task_state_control_plane(paths.state, str(state_database))
        portal = portal_daemon_class(
            todo_path=paths.task_projection,
            state_path=paths.state,
            strategy_path=paths.strategy,
            events_path=paths.events,
            dependency_preflight_artifact_store_path=(
                attempt_root / "dependency-preflight-artifacts"
            ),
            repo_root=repo_root,
            board_namespace=str(
                getattr(parsed, "board_namespace", "") or ""
            ),
            task_header_prefix=f"## {task_alias}",
            implement=True,
            implementation_command=parsed.implementation_command or None,
            production_provider_policy=getattr(parsed, "production_provider_policy", ""),
            production_provider_context_budget_tokens=getattr(
                parsed, "production_provider_context_budget_tokens", None
            ),
            production_provider_timeout_seconds=getattr(
                parsed, "production_provider_timeout_seconds", None
            ),
            production_provider_review_authority_key_path=getattr(
                parsed, "production_provider_review_authority_key_path", None
            ),
            production_provider_launch_authority_receipt_path=getattr(
                parsed, "production_provider_launch_authority_receipt_path", None
            ),
            production_provider_launch_authority_receipt_content_id=getattr(
                parsed, "production_provider_launch_authority_receipt_content_id", ""
            ),
            implementation_timeout=parsed.implementation_timeout,
            max_task_attempts=parsed.max_task_attempts,
            implementation_log_dir=paths.implementation_logs,
            use_ephemeral_worktree=not parsed.no_ephemeral_worktree,
            retain_worktree_artifacts=bool(getattr(parsed, "retain_worktree_artifacts", False)),
            operator_repair_note=getattr(parsed, "operator_repair_note", None),
            operator_repair_note_sha256=str(getattr(parsed, "operator_repair_note_sha256", "") or ""),
            worktree_root=parsed.worktree_root,
            merge_target_branch=getattr(parsed, "merge_target_branch", "") or None,
            merge_queue_dir=getattr(parsed, "merge_queue_dir", None),
            worktree_submodule_paths=worktree_submodule_paths,
            implementation_protected_paths=implementation_protected_paths,
            manual_completion_authority_task_ids=getattr(
                parsed, "manual_completion_authority_task_id", ()
            ),
            manual_completion_authority_required_task_ids=getattr(
                parsed, "manual_completion_authority_required_task_id", ()
            ),
            manual_completion_authority_epoch_id=getattr(
                parsed, "manual_completion_authority_epoch_id", ""
            ),
            manual_completion_authority_revalidation_only=bool(
                getattr(parsed, "manual_completion_authority_revalidation_only", False)
            ),
            objective_path=parsed.objective_path or default_objective_path,
            objective_bundle_dir=(
                parsed.objective_bundle_dir or default_objective_bundle_dir
            ),
            # The database claim already chose the exact task.  Do not expose
            # canonical status projections or a second scheduler population.
            generated_status_paths=(),
            external_reservation_manifest_paths=(),
            assumed_completed_task_ids=(),
            execution_slice_task_ids=(task_alias,),
            execution_slice_task_cids=(),
            llm_merge_resolver_command=parsed.llm_merge_resolver_command or None,
            llm_merge_resolver_timeout_seconds=(
                parsed.llm_merge_resolver_timeout_seconds
            ),
            merge_reconciliation_max_merges=parsed.merge_reconciliation_max_merges,
            merged_worktree_cleanup_max=parsed.merged_worktree_cleanup_max,
            task_shard_count=1,
            task_shard_index=0,
            strict_task_sharding=False,
            validation_max_workers=getattr(parsed, "validation_max_workers", None),
            validation_resource_budget=getattr(
                parsed, "validation_resource_budget", None
            ),
            maintenance_interval_seconds=getattr(
                parsed, "maintenance_interval_seconds", None
            ),
        )
        artifact = str(getattr(parsed, "task_context_bundle_artifact", "") or "")
        digest = str(getattr(parsed, "task_context_bundle_sha256", "") or "")
        if artifact or digest:
            if not artifact or not digest:
                raise ValueError("task context bundle requires artifact and digest")
            portal._task_context_nomination_bundle = {"artifact": artifact, "sha256": digest}
        from ..runtime.candidate_execution import (
            candidate_runner_from_environment, install_portal_candidate_runner,
        )
        candidate_runner = candidate_runner_from_environment()
        if candidate_runner is not None:
            install_portal_candidate_runner(portal, candidate_runner)
        return portal

    bridge = DatabasePortalExecutionBridge(
        task_source=task_source,
        attempt_root=attempt_root,
        portal_factory=portal_factory,
        repo_root=repo_root,
        board_namespace=str(getattr(parsed, "board_namespace", "") or ""),
        configured_board_admission_cid=configured_board_admission_cid,
        configured_board_live_admission=configured_board_live_admission,
        merge_target_branch=str(
            getattr(parsed, "merge_target_branch", "") or ""
        ),
        task_header_prefix=parsed.task_prefix,
        max_task_attempts=getattr(parsed, "max_task_attempts", 0),
        prior_attempt_authority=(
            daemon.authorize_superseded_portal_attempt_binding
        ),
        provider_handoff_binder=provider_handoff_binder,
        candidate_reconciliation_loader=candidate_reconciliation_loader,
    )
    binder(
        provider_fn=bridge.run_provider,
        effect_fn=bridge.apply_effect,
        validation_fn=bridge.validate_effect,
    )
    _mirror_database_portal_execution_binding(configured_board_admission_cid)
    return bridge


class _RepositoryRoutedPortalBridge:
    """Route every execution/effect/validation gate to the admitted task repo.

    Routing only the Portal constructor leaves the outer bridge's merge and
    checkout checks bound to the wrong repository. Keep a complete native
    bridge per root and select the same one for all phases of an attempt.
    """

    def __init__(self, resolver: Callable[[str], Path], factory: Callable[[Path], Any], *, attempt_root: Path, max_task_attempts: int):
        self._resolver, self._factory = resolver, factory
        self._bridges: dict[str, Any] = {}
        self.attempt_root = attempt_root
        self.max_task_attempts = max_task_attempts

    def _for_attempt(self, attempt: Any) -> Any:
        alias = str(getattr(attempt, "task_alias", "") or "")
        if not alias:
            raise ValueError("repository-routed execution needs a stable task alias")
        raw = Path(self._resolver(alias))
        if not raw.is_absolute():
            raise ValueError("task repository resolver must return an absolute root")
        root = raw.resolve(strict=True)
        if not root.is_dir():
            raise ValueError("task repository is not a directory")
        key = str(root)
        if key not in self._bridges:
            self._bridges[key] = self._factory(root)
        return self._bridges[key]

    def run_provider(self, attempt: Any) -> Any:
        return self._for_attempt(attempt).run_provider(attempt)

    def apply_effect(self, attempt: Any, result: Any) -> Any:
        return self._for_attempt(attempt).apply_effect(attempt, result)

    def validate_effect(self, attempt: Any, result: Any) -> Any:
        return self._for_attempt(attempt).validate_effect(attempt, result)

    def _paths(self, attempt: Any) -> Any:
        return self._for_attempt(attempt)._paths(attempt)

    def zero_provider_failure_rearm_ready(self, attempt: Any) -> bool:
        return self._for_attempt(attempt).zero_provider_failure_rearm_ready(attempt)

    def protected_path_failure_rearm_ready(self, attempt: Any) -> bool:
        return self._for_attempt(attempt).protected_path_failure_rearm_ready(attempt)


def _bind_repository_routed_database_portal_execution(
    daemon: Any, parsed: argparse.Namespace, *, repo_root: Path,
    portal_daemon_class: type, task_repo_root_resolver: Callable[[str], Path],
    **defaults: Any,
) -> _RepositoryRoutedPortalBridge:
    from types import SimpleNamespace

    root = repo_root.resolve(strict=True)

    def build(selected_root: Path) -> Any:
        child = argparse.Namespace(**vars(parsed))
        if selected_root != root or not getattr(child, "merge_target_branch", ""):
            branch = subprocess.run(["git", "-C", str(selected_root), "symbolic-ref", "--quiet", "--short", "HEAD"], capture_output=True, text=True, timeout=30, check=False)
            if branch.returncode or not branch.stdout.strip():
                raise ValueError("task repository must have an admitted branch")
            child.merge_target_branch = branch.stdout.strip()
        if selected_root != root:
            namespace = hashlib.sha256(str(selected_root).encode()).hexdigest()[:16]
            for field in ("worktree_root", "merge_queue_dir"):
                value = getattr(child, field, None)
                if value is not None:
                    setattr(child, field, Path(value) / namespace)
            child.implementation_protected_path = [str(path) for path in (getattr(child, "implementation_protected_path", ()) or ()) if (selected_root / str(path)).is_file()]
        proxy = SimpleNamespace(
            task_source=daemon.task_source,
            authorize_superseded_portal_attempt_binding=daemon.authorize_superseded_portal_attempt_binding,
            bind_execution_callbacks=lambda **_callbacks: None,
        )
        return bind_database_portal_execution_from_args(proxy, child, repo_root=selected_root, portal_daemon_class=portal_daemon_class, **defaults)

    routed = _RepositoryRoutedPortalBridge(
        task_repo_root_resolver, build,
        attempt_root=Path(parsed.state_dir).absolute() / f"{parsed.state_prefix or 'database'}_database_portal_attempts",
        max_task_attempts=int(getattr(parsed, "max_task_attempts", 0)),
    )
    daemon.bind_execution_callbacks(provider_fn=routed.run_provider, effect_fn=routed.apply_effect, validation_fn=routed.validate_effect)
    return routed


def build_portal_implementation_daemon_from_args(
    parsed: argparse.Namespace,
    *,
    repo_root: Path,
    default_worktree_submodule_paths: Sequence[str] | None = None,
    default_implementation_protected_paths: Sequence[str] | None = None,
    default_objective_path: Path | None = None,
    default_objective_bundle_dir: Path | None = None,
    configured_board_live_admission: (
        ConfiguredBoardLiveCapsuleAdmission | None
    ) = None,
) -> tuple[object, ImplementationDaemonRunContext]:
    """Build a portal or database implementation daemon from parsed CLI args."""

    from .implementation_daemon import (
        DEFAULT_IMPLEMENTATION_TIMEOUT_SECONDS,
        DatabaseImplementationDaemon,
        PortalImplementationDaemon,
        database_program_from_daemon_namespace,
        is_database_authority_mode,
    )

    apply_merge_resolver_environment(parsed)
    state_paths = implementation_state_paths(parsed)
    program = database_program_from_daemon_namespace(parsed)
    db_paths = resolve_database_implementation_paths(parsed)
    database_path = db_paths["database_path"]
    if database_path is None and program is not None and program.store_id:
        candidate = Path(program.store_id)
        if candidate.suffix.lower() in {".duckdb", ".ddb"}:
            database_path = candidate

    authority_mode = (
        program.authority_mode
        if program is not None
        else str(getattr(parsed, "authority_mode", "") or "")
    )
    task_source_kind = (
        program.task_source_kind
        if program is not None
        else str(getattr(parsed, "task_source_kind", "") or "")
    )
    if (
        database_path is not None
        and is_database_authority_mode(
            authority_mode=authority_mode,
            task_source_kind=task_source_kind,
        )
    ):
        # Database-authoritative cutover: JSON projections may be absent.
        from .native_owner_bootstrap import database_owner_bootstrap_kwargs
        owner_bootstrap = database_owner_bootstrap_kwargs(parsed, program)
        optional_state = state_paths["state_path"]
        optional_strategy = state_paths["strategy_path"]
        optional_events = state_paths["events_path"]
        # Prefer absent projections when state_dir was not explicitly needed.
        use_projections = bool(getattr(parsed, "require_json_projections", False))
        daemon: object = DatabaseImplementationDaemon(
            database_path=database_path,
            coordination_path=db_paths["coordination_path"],
            state_dir=Path(parsed.state_dir),
            state_prefix=str(parsed.state_prefix),
            owner_session_id=str(getattr(parsed, "owner_session_id", "") or ""),
            authority_mode=authority_mode or "quack",
            task_source_kind=task_source_kind or "duckdb",
            quack_uri=str(getattr(parsed, "quack_endpoint", "") or ""),
            # The canonical Markdown board, when configured for export or
            # operator visibility, is never handed to the execution daemon.
            markdown_path=None,
            state_path=optional_state if use_projections else None,
            strategy_path=optional_strategy if use_projections else None,
            events_path=optional_events if use_projections else None,
            pid_path=None,
            queue_path=None,
            require_real_execution=bool(getattr(parsed, "implement", False)),
            max_task_attempts=int(getattr(parsed, "max_task_attempts", 0)),
            execution_slice_task_cids=tuple(getattr(parsed, "execution_slice_task_cid", ()) or ()),
            execution_slice_task_ids=tuple(getattr(parsed, "execution_slice_task_id", ()) or ()),
            task_prefix=str(getattr(parsed, "task_prefix", "") or ""),
            task_shard_count=getattr(parsed, "task_shard_count", 1),
            task_shard_index=getattr(parsed, "task_shard_index", 0),
            strict_task_sharding=getattr(
                parsed, "strict_task_sharding", False
            ),
            **owner_bootstrap,
        )
        bind_database_portal_execution_from_args(
            daemon,
            parsed,
            repo_root=repo_root,
            portal_daemon_class=PortalImplementationDaemon,
            default_worktree_submodule_paths=default_worktree_submodule_paths,
            default_implementation_protected_paths=(
                default_implementation_protected_paths
            ),
            default_objective_path=default_objective_path,
            default_objective_bundle_dir=default_objective_bundle_dir,
            configured_board_live_admission=configured_board_live_admission,
        )
        return daemon, ImplementationDaemonRunContext(
            parsed=parsed,
            state_path=optional_state,
            strategy_path=optional_strategy,
            events_path=optional_events,
        )

    worktree_submodule_paths = (
        getattr(parsed, "worktree_submodule_path", None) or default_worktree_submodule_paths or None
    )
    authority_revalidation_only = bool(
        getattr(
            parsed,
            "manual_completion_authority_revalidation_only",
            False,
        )
    )
    implementation_protected_paths = (
        getattr(parsed, "implementation_protected_path", None)
        or default_implementation_protected_paths
        or None
    )
    daemon = PortalImplementationDaemon(
        todo_path=parsed.todo_path,
        task_source=(
            parsed.todo_path
            if str(getattr(parsed, "task_source_kind", "") or "")
            in {"markdown", "duckdb"}
            else None
        ),
        task_source_kind=(
            str(getattr(parsed, "task_source_kind", "") or "")
            if str(getattr(parsed, "task_source_kind", "") or "")
            in {"markdown", "duckdb"}
            else ""
        ),
        state_path=state_paths["state_path"],
        strategy_path=state_paths["strategy_path"],
        events_path=state_paths["events_path"],
        repo_root=repo_root,
        board_namespace=str(
            getattr(parsed, "board_namespace", "") or ""
        ),
        task_header_prefix=parsed.task_prefix,
        implement=parsed.implement,
        implementation_command=parsed.implementation_command or None,
        implementation_timeout=parsed.implementation_timeout
        or DEFAULT_IMPLEMENTATION_TIMEOUT_SECONDS,
        max_task_attempts=int(getattr(parsed, "max_task_attempts", 0)),
        use_ephemeral_worktree=(
            parsed.implement
            and not parsed.no_ephemeral_worktree
            and not authority_revalidation_only
        ),
        retain_worktree_artifacts=bool(getattr(parsed, "retain_worktree_artifacts", False)),
        operator_repair_note=getattr(parsed, "operator_repair_note", None),
        operator_repair_note_sha256=str(getattr(parsed, "operator_repair_note_sha256", "") or ""),
        worktree_root=parsed.worktree_root,
        merge_target_branch=(
            None
            if authority_revalidation_only
            else getattr(parsed, "merge_target_branch", "") or None
        ),
        merge_queue_dir=getattr(parsed, "merge_queue_dir", None),
        worktree_submodule_paths=worktree_submodule_paths,
        implementation_protected_paths=implementation_protected_paths,
        manual_completion_authority_task_ids=getattr(
            parsed,
            "manual_completion_authority_task_id",
            (),
        ),
        manual_completion_authority_required_task_ids=getattr(
            parsed,
            "manual_completion_authority_required_task_id",
            (),
        ),
        manual_completion_authority_epoch_id=getattr(
            parsed,
            "manual_completion_authority_epoch_id",
            "",
        ),
        manual_completion_authority_revalidation_only=(
            authority_revalidation_only
        ),
        objective_path=parsed.objective_path or default_objective_path,
        objective_bundle_dir=parsed.objective_bundle_dir or default_objective_bundle_dir,
        execution_slice_task_ids=getattr(parsed, "execution_slice_task_id", ()),
        execution_slice_task_cids=getattr(parsed, "execution_slice_task_cid", ()),
        llm_merge_resolver_command=parsed.llm_merge_resolver_command or None,
        llm_merge_resolver_timeout_seconds=parsed.llm_merge_resolver_timeout_seconds,
        merge_reconciliation_max_merges=parsed.merge_reconciliation_max_merges,
        merged_worktree_cleanup_max=parsed.merged_worktree_cleanup_max,
        task_shard_count=parsed.task_shard_count,
        task_shard_index=parsed.task_shard_index,
        strict_task_sharding=bool(getattr(parsed, "strict_task_sharding", False)),
        maintenance_interval_seconds=getattr(parsed, "maintenance_interval_seconds", None),
    )
    return daemon, ImplementationDaemonRunContext(parsed=parsed, **state_paths)


def build_database_implementation_daemon_from_args(
    parsed: argparse.Namespace,
    *,
    database_path: Path | str | None = None,
    owner_session_id: str = "",
    provider_fn: Callable[..., Any] | None = None,
    effect_fn: Callable[..., Any] | None = None,
    validation_fn: Callable[..., Any] | None = None,
) -> object:
    """Build a DatabaseImplementationDaemon@1 from CLI/env authority bindings."""

    from .implementation_daemon import (
        DatabaseImplementationDaemon,
        database_program_from_daemon_namespace,
    )

    program = database_program_from_daemon_namespace(parsed)
    db_paths = resolve_database_implementation_paths(parsed)
    resolved_db = Path(database_path) if database_path is not None else db_paths["database_path"]
    if resolved_db is None:
        raise ValueError(
            "database_path is required for DatabaseImplementationDaemon "
            "(pass --database-path or a .duckdb --todo-path)"
        )
    authority_mode = (
        program.authority_mode if program is not None else "quack"
    )
    task_source_kind = (
        program.task_source_kind if program is not None else "duckdb"
    )
    from .native_owner_bootstrap import database_owner_bootstrap_kwargs
    owner_bootstrap = database_owner_bootstrap_kwargs(parsed, program)
    return DatabaseImplementationDaemon(
        database_path=resolved_db,
        coordination_path=db_paths["coordination_path"],
        state_dir=Path(parsed.state_dir),
        state_prefix=str(parsed.state_prefix),
        owner_session_id=owner_session_id
        or str(getattr(parsed, "owner_session_id", "") or ""),
        authority_mode=authority_mode,
        task_source_kind=task_source_kind,
        quack_uri=str(getattr(parsed, "quack_endpoint", "") or ""),
        provider_fn=provider_fn,
        effect_fn=effect_fn,
        validation_fn=validation_fn,
        require_real_execution=bool(getattr(parsed, "implement", False)),
        state_path=None,
        strategy_path=None,
        events_path=None,
        pid_path=None,
        queue_path=None,
        task_shard_count=getattr(parsed, "task_shard_count", 1),
        task_shard_index=getattr(parsed, "task_shard_index", 0),
        strict_task_sharding=getattr(parsed, "strict_task_sharding", False),
        execution_slice_task_cids=tuple(getattr(parsed, "execution_slice_task_cid", ()) or ()),
        execution_slice_task_ids=tuple(getattr(parsed, "execution_slice_task_id", ()) or ()),
        **owner_bootstrap,
    )


def _immutable_assignment_request(value: Any) -> Any:
    """Detach the journal's JSON data without sharing mutable provider state."""
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ValueError("assignment request keys must be strings")
        return MappingProxyType({key: _immutable_assignment_request(item)
                                 for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_immutable_assignment_request(item) for item in value)
    if value is None or type(value) in (str, int, bool):
        return value
    raise ValueError("assignment request must contain only journal JSON data")


def _deliver_assignment_request(
    daemon: Any, context: ImplementationDaemonRunContext,
    result: dict[str, Any], hook: DaemonLoopHook | None, logger: logging.Logger,
) -> None:
    """Notify a configured status-specific owner until durable ACK.

    The callback receives no execution grant. It must use the request ID for
    idempotence and put any separately authorized work through the existing
    authoritative task source. Its acknowledgement is not task acceptance.
    """
    wait = result.get("assignment_wait")
    if hook is None or not isinstance(wait, Mapping) or wait.get("delivery") is not None:
        return
    if hook.phase == "assignment_needed":
        expected_status = "awaiting_assignment"
    elif hook.phase == "assignment_owner_required":
        expected_status = "awaiting_owner"
    else:
        raise ValueError("assignment notification requires its explicit owner phase")
    if wait.get("status") != expected_status:
        return
    if (expected_status == "awaiting_assignment"
            and (result.get("blocked") is True or result.get("deferred") is True
                 or result.get("retained_attempt_settlement_required") is True)):
        return
    if (wait.get("requires_existing_atomic_claim_and_admission") is not True
            or any(wait.get(flag) is not False for flag in (
                "dispatch_authorized", "retries_authorized", "attempt_budgets_reset",
                "goal_mutation_authorized", "custody_release_authorized"))):
        raise RuntimeError("assignment notification has no valid advisory scope")
    # Keep the existing assignment-only callback API compatible. Only the
    # explicitly configured intervention hook can read/ACK an owner wait.
    status_arguments = ({"expected_status": expected_status}
                        if expected_status == "awaiting_owner" else {})
    pending = daemon.pending_assignment_request(wait.get("request_id"), **status_arguments)
    if pending is None:
        result["assignment_notification_skipped"] = "request_not_current_pending"
        return
    request = _immutable_assignment_request(pending)
    notification_context = context.for_pass(context.pass_index, assignment_request=request)
    timeout = getattr(context.parsed, "daemon_hook_timeout_seconds", None)
    if timeout is None:
        timeout = _env_float(DAEMON_HOOK_TIMEOUT_ENV, DEFAULT_DAEMON_HOOK_TIMEOUT_SECONDS)
    try:
        ack = _run_hook_callback_with_timeout(
            hook.callback, notification_context, timeout_seconds=float(timeout or 0.0),
        )
    except (ConnectionError, TimeoutError) as exc:
        # This catch surrounds only notification, never run_once or a provider.
        result["assignment_notification_error"] = {
            "request_id": request["request_id"], "kind": type(exc).__name__,
        }
        logger.warning("Assignment notification failed for %s", request["request_id"], exc_info=True)
        return
    if (type(ack) is not dict or set(ack) != {"request_id", "disposition"}
            or type(ack.get("request_id")) is not str
            or ack["request_id"] != request["request_id"]
            or type(ack.get("disposition")) is not str
            or ack["disposition"] not in ("recorded", "no_authorized_work")):
        result["assignment_notification_error"] = {
            "request_id": request["request_id"], "kind": "invalid_acknowledgement",
        }
        logger.warning("Assignment notification did not acknowledge %s", request["request_id"])
        raise ValueError("assignment notification requires its exact request acknowledgement")
    # A storage or stale-generation error is not swallowed as a notification
    # failure. The owner must preserve the failed journal transition.
    saved = daemon.acknowledge_assignment_request(
        request["request_id"], disposition=ack["disposition"], **status_arguments,
    )
    # Report the same authenticated request the callback received. An after
    # hook may have changed the earlier pass copy; only its observational
    # event-created flag is retained, never its status, frontier or authority.
    result["assignment_wait"] = {
        **pending, "delivery": saved["delivery"],
        "event_created": wait.get("event_created") is True,
    }
    result["assignment_wait_write_count"] = (
        result.get("assignment_wait_write_count", 0) + int(saved["newly_recorded"])
    )
    logger.log(hook.log_level, hook.message, ack)


def _run_hooks(
    hooks: Sequence[DaemonLoopHook],
    *,
    phase: str,
    context: ImplementationDaemonRunContext,
    logger: logging.Logger,
) -> None:
    timeout_seconds = getattr(context.parsed, "daemon_hook_timeout_seconds", None)
    if timeout_seconds is None:
        timeout_seconds = _env_float(DAEMON_HOOK_TIMEOUT_ENV, DEFAULT_DAEMON_HOOK_TIMEOUT_SECONDS)
    for hook in hooks:
        if hook.phase != phase:
            continue
        try:
            result = _run_hook_callback_with_timeout(
                hook.callback,
                context,
                timeout_seconds=float(timeout_seconds or 0.0),
            )
        except DaemonHookTimeoutError as exc:
            payload = {
                "phase": hook.phase,
                "message": hook.message,
                "timeout_seconds": float(timeout_seconds or 0.0),
                "error": str(exc),
            }
            append_jsonl_event(context.events_path, "daemon_hook_timeout", payload)
            logger.warning("Daemon hook timed out: %s", payload)
            continue
        should_log = (
            result.generated_count > 0 if isinstance(result, RefillScanResult) else bool(result)
        )
        if should_log:
            logger.log(hook.log_level, hook.message, result)


def _run_hook_callback_with_timeout(
    callback: DaemonLoopHookCallback,
    context: ImplementationDaemonRunContext,
    *,
    timeout_seconds: float,
) -> Any:
    if timeout_seconds <= 0.0:
        return callback(context)

    def _handle_timeout(_signum, _frame):
        raise DaemonHookTimeoutError(f"daemon hook exceeded {timeout_seconds:.3f}s")

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    try:
        signal.signal(signal.SIGALRM, _handle_timeout)
        signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
        return callback(context)
    finally:
        signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])
        signal.signal(signal.SIGALRM, previous_handler)


def run_portal_implementation_daemon_loop(
    daemon: object,
    context: ImplementationDaemonRunContext,
    *,
    logger: logging.Logger,
    hooks: Sequence[DaemonLoopHook] = (),
    pass_complete_message: str = "Portal implementation daemon pass complete: %s",
) -> None:
    """Run a configured daemon with optional before/after pass hooks."""

    parsed = context.parsed
    authority_revalidation_only = bool(
        getattr(
            parsed,
            "manual_completion_authority_revalidation_only",
            False,
        )
    )
    effective_hooks = () if authority_revalidation_only else hooks
    notification_hooks = tuple(hook for hook in effective_hooks if hook.phase in (
        "assignment_needed", "assignment_owner_required"))
    notification_owners = {hook.phase: hook for hook in notification_hooks}
    pass_index = 0
    last_idle_info_at: float | None = None
    try:
        if len(notification_owners) != len(notification_hooks):
            raise ValueError("exactly one notification owner per wait phase may be configured")
        if notification_owners and not all(callable(getattr(daemon, name, None)) for name in (
                "pending_assignment_request", "acknowledge_assignment_request")):
            raise RuntimeError("assignment notification requires the existing durable acknowledgement owner")
        while True:
            pass_context = context.for_pass(pass_index)
            _run_hooks(
                effective_hooks,
                phase="before",
                context=pass_context,
                logger=logger,
            )
            result = daemon.run_once()
            _run_hooks(
                effective_hooks,
                phase="after",
                context=pass_context,
                logger=logger,
            )
            wait = result.get("assignment_wait")
            owner_phase = ("assignment_owner_required"
                           if isinstance(wait, Mapping) and wait.get("status") == "awaiting_owner"
                           else "assignment_needed")
            _deliver_assignment_request(
                daemon, pass_context, result, notification_owners.get(owner_phase), logger,
            )
            now = time.monotonic()
            emit_idle_info = (
                bool(parsed.once)
                or last_idle_info_at is None
                or now - last_idle_info_at >= IDLE_DAEMON_PASS_LOG_INTERVAL_SECONDS
            )
            log_daemon_pass_result(
                logger,
                pass_complete_message,
                result,
                emit_idle_info=emit_idle_info,
            )
            if daemon_pass_is_idle(result) and emit_idle_info:
                last_idle_info_at = now
            if parsed.once:
                break
            pass_index += 1
            wait_for_wake = getattr(daemon, "wait_for_wake", None)
            if callable(wait_for_wake):
                wait_for_wake(
                    timeout=bounded_daemon_wait_timeout(
                        result,
                        default_timeout=parsed.interval,
                    )
                )
            else:
                # Preserve compatibility with daemon implementations which
                # have not adopted the event-driven wake contract.
                time.sleep(
                    bounded_daemon_wait_timeout(
                        result,
                        default_timeout=parsed.interval,
                    )
                )
    finally:
        close_event_runtime = getattr(daemon, "close_event_runtime", None)
        if callable(close_event_runtime):
            close_event_runtime()


def run_configured_portal_implementation_daemon(
    argv: Sequence[str],
    *,
    repo_root: Path,
    logger: logging.Logger,
    default_worktree_submodule_paths: Sequence[str] | None = None,
    default_implementation_protected_paths: Sequence[str] | None = None,
    default_objective_path: Path | None = None,
    default_objective_bundle_dir: Path | None = None,
    hooks: Sequence[DaemonLoopHook] = (),
    pass_complete_message: str = "Portal implementation daemon pass complete: %s",
) -> None:
    """Parse, build, and run a configured portal implementation daemon."""

    from .implementation_daemon import parse_args

    parsed = parse_args(list(argv))
    configure_daemon_logging(parsed)
    daemon, context = build_portal_implementation_daemon_from_args(
        parsed,
        repo_root=repo_root,
        default_worktree_submodule_paths=default_worktree_submodule_paths,
        default_implementation_protected_paths=default_implementation_protected_paths,
        default_objective_path=default_objective_path,
        default_objective_bundle_dir=default_objective_bundle_dir,
    )
    run_portal_implementation_daemon_loop(
        daemon,
        context,
        logger=logger,
        hooks=hooks,
        pass_complete_message=pass_complete_message,
    )
