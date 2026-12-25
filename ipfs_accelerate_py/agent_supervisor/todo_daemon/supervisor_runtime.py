"""Reusable child-process runtime helpers for todo-daemon supervisors."""

from __future__ import annotations

import errno
import hashlib
import importlib
import json
import math
import os
import signal
import stat
import subprocess
import sys
import threading
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence
from uuid import UUID

from ..core.wrapper_utils import with_exclusive_flag_default
from ..merge.checkout_lock import serialized_lock_update
from ..runtime.event_log import unique_backup_path
from ..merge.worktree_lifecycle import (
    OwnerLiveness,
    ProcessBirthIdentity,
    owner_liveness,
    read_process_birth,
)
from .core import now_iso, parse_timestamp, pid_alive, process_args, read_json, read_pid_file, remove_runtime_marker, terminate_pid_tree, write_json
from .core import _process_identity_snapshot


SUPERVISED_CHILD_IDENTITY_SCHEMA = (
    "ipfs_accelerate_py.agent_supervisor.supervised-child-identity@1"
)
SUPERVISED_CHILD_IDENTITY_PATH_ENV = (
    "IPFS_ACCELERATE_SUPERVISED_CHILD_IDENTITY_PATH"
)
SUPERVISED_CHILD_OWNER_SCOPE_ENV = (
    "IPFS_ACCELERATE_SUPERVISED_CHILD_OWNER_SCOPE"
)


SUPERVISED_CHILD_LOG_MARKER_MODE_ENV = (
    "IPFS_ACCELERATE_AGENT_SUPERVISOR_LOG_MARKER_MODE"
)
SUPERVISED_CHILD_LOG_MARKER_SCHEMA = (
    "ipfs_accelerate_py.agent_supervisor.supervised-child-log-marker@1"
)
SUPERVISED_CHILD_LOG_MARKER_MAX_BYTES = 4096


@dataclass
class RestartPolicy:
    """Restart delays for a supervised daemon child.

    Supports exponential backoff: each consecutive restart multiplies the delay
    by ``backoff_factor`` up to ``max_backoff_seconds``. The counter resets
    after a successful run longer than ``healthy_run_seconds``.
    """

    restart_backoff_seconds: float = 30.0
    fast_restart_backoff_seconds: float = 2.0
    backoff_factor: float = 1.5
    max_backoff_seconds: float = 600.0  # cap at 10 minutes
    healthy_run_seconds: float = 120.0  # reset backoff after this runtime
    fast_restart_statuses: frozenset[str] = frozenset(
        {
            "dirty_recovery_skipped_clean",
            "repeated_rejection_recovery_skipped_clean",
            "no_change",
        }
    )
    _consecutive_failures: int = 0

    def delay_for_status(self, status: str, *, run_duration: float = 0.0) -> float:
        if run_duration >= self.healthy_run_seconds:
            object.__setattr__(self, "_consecutive_failures", 0)
        else:
            object.__setattr__(
                self, "_consecutive_failures", self._consecutive_failures + 1
            )

        if status in self.fast_restart_statuses:
            return max(0.0, float(self.fast_restart_backoff_seconds))

        base = max(0.0, float(self.restart_backoff_seconds))
        multiplier = self.backoff_factor ** min(max(self._consecutive_failures - 1, 0), 10)
        return min(base * multiplier, self.max_backoff_seconds)

    def reset(self) -> None:
        """Reset backoff state (e.g. after a healthy run)."""
        object.__setattr__(self, "_consecutive_failures", 0)


@dataclass(frozen=True)
class SupervisedChildSpec:
    """Configuration for one supervisor-owned child process."""

    repo_root: Path
    command: tuple[str, ...]
    log_path: Path
    child_pid_path: Path
    latest_log_path: Optional[Path] = None
    env: Mapping[str, str] = field(default_factory=dict)
    pass_fds: tuple[int, ...] = field(default_factory=tuple)
    worker_credential_handoff: bool = False
    stdin_devnull: bool = True
    start_new_session: bool = True

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else self.repo_root / path


@dataclass(frozen=True)
class SupervisedChild:
    """A launched supervisor child process and its resolved artifacts."""

    pid: int
    command: tuple[str, ...]
    log_path: Path
    child_pid_path: Path
    latest_log_path: Optional[Path] = None
    started_at: str = ""
    identity_path: Optional[Path] = None
    identity_record_id: str = ""
    identity_process_birth: Optional[ProcessBirthIdentity] = None
    owned_process_group_id: Optional[int] = None


@dataclass(frozen=True)
class SupervisedChildIdentity:
    """Durable PID-reuse-resistant identity for one supervisor-owned child."""

    process_birth: ProcessBirthIdentity
    command: tuple[str, ...]
    owner_scope: Mapping[str, str]
    created_at: str
    record_id: str = ""

    def to_dict(self, *, include_record_id: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": SUPERVISED_CHILD_IDENTITY_SCHEMA,
            "process_birth": self.process_birth.to_dict(),
            "command": list(self.command),
            "command_id": _supervised_child_content_identity(
                {"command": list(self.command)}
            ),
            "owner_scope": {
                str(key): str(value)
                for key, value in sorted(self.owner_scope.items())
            },
            "created_at": str(self.created_at),
        }
        if include_record_id:
            payload["record_id"] = self.record_id or (
                _supervised_child_content_identity(payload)
            )
        return payload

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any] | None,
    ) -> "SupervisedChildIdentity | None":
        data = dict(payload or {})
        expected_fields = {
            "schema",
            "process_birth",
            "command",
            "command_id",
            "owner_scope",
            "created_at",
            "record_id",
        }
        if set(data) != expected_fields:
            return None
        if data.get("schema") != SUPERVISED_CHILD_IDENTITY_SCHEMA:
            return None
        raw_birth = data.get("process_birth")
        raw_command = data.get("command")
        raw_scope = data.get("owner_scope")
        if (
            not isinstance(raw_birth, Mapping)
            or not isinstance(raw_command, list)
            or not raw_command
            or not all(isinstance(item, str) and item for item in raw_command)
            or not isinstance(raw_scope, Mapping)
            or not all(
                isinstance(key, str)
                and key
                and isinstance(value, str)
                and value
                for key, value in raw_scope.items()
            )
            or not isinstance(data.get("created_at"), str)
            or not data.get("created_at")
            or not isinstance(data.get("record_id"), str)
        ):
            return None
        try:
            birth = ProcessBirthIdentity.from_dict(raw_birth)
        except (TypeError, ValueError):
            return None
        if (
            birth.pid <= 1
            or birth.start_time_ticks <= 0
            or not birth.boot_id
        ):
            return None
        command = tuple(raw_command)
        if data.get("command_id") != _supervised_child_content_identity(
            {"command": list(command)}
        ):
            return None
        normalized = dict(data)
        record_id = str(normalized.pop("record_id") or "")
        if record_id != _supervised_child_content_identity(normalized):
            return None
        return cls(
            process_birth=birth,
            command=command,
            owner_scope={
                str(key): str(value)
                for key, value in raw_scope.items()
            },
            created_at=str(data["created_at"]),
            record_id=record_id,
        )


@dataclass(frozen=True)
class ProcessTerminationResult:
    """Result from terminating a supervisor-owned child process group."""

    pid: int
    initial_exit_code: Optional[int]
    final_exit_code: Optional[int]
    terminate_sent: bool = False
    kill_sent: bool = False
    timed_out: bool = False


@dataclass(frozen=True)
class ChildSummaryHealthSpec:
    """Field mapping for summarizing supervisor child status files."""

    active_ids_field: str = "active_packet_claimed_todo_ids"
    active_phase_field: str = "active_packet_phase"
    active_phases: frozenset[str] = frozenset(
        {"claimed_program_synthesis_todos", "executing_codex_packet"}
    )
    latest_reason_field: str = "latest_stop_reason"
    numeric_total_fields: tuple[str, ...] = ()
    scope_field: str = "scope"
    timestamp_fields: tuple[str, ...] = (
        "heartbeat_at",
        "updated_at",
        "active_packet_last_heartbeat_at",
        "finished_at",
        "created_at",
        "started_at",
    )
    waiting_reasons: frozenset[str] = frozenset({"waiting_for_todos"})
    worker_id_field: str = "worker_id"


@dataclass
class StopSignalState:
    """Mutable stop request state installed by reusable signal handlers."""

    previous_signal_handlers: dict[int, Any] = field(default_factory=dict)
    received_at: Optional[str] = None
    signal_count: int = 0
    stop_requested: bool = False
    stop_signal: Optional[int] = None

    def mark_requested(self, signum: int) -> None:
        self.stop_requested = True
        self.stop_signal = int(signum)
        self.signal_count += 1
        self.received_at = now_iso()

    def restore(self) -> None:
        """Restore signal handlers captured during installation."""

        for signum, handler in self.previous_signal_handlers.items():
            signal.signal(signum, handler)


DEFAULT_SUPERVISOR_RUNNING_STATES = frozenset({"running", "starting", "recycling", "restarting"})


def _rewind_inherited_pass_fds(pass_fds: Sequence[int]) -> None:
    """Reset shared sealed-memfd offsets before a child inherits them.

    Zipimport and extension loaders may consume the inherited file offset.
    A later sibling or restart then fail-closes with exit 78. Seeking the
    parent's copy back to zero makes the next spawn start at the payload.
    """

    for descriptor in pass_fds:
        try:
            os.lseek(int(descriptor), 0, os.SEEK_SET)
        except (OSError, TypeError, ValueError):
            continue


def launch_process_child(
    command: Sequence[str],
    *,
    cwd: Path | str,
    env: Optional[Mapping[str, object]] = None,
    inherit_environment: bool = True,
    replace_env: bool = False,
    stdin: Any = subprocess.DEVNULL,
    stdout: Any = None,
    stderr: Any = None,
    start_new_session: bool = True,
    text: bool = False,
    pass_fds: Sequence[int] = (),
    dispatch_binding: Mapping[str, object] | None = None,
    absolute_deadline: float | None = None,
) -> subprocess.Popen[Any]:
    """Launch a supervisor-owned child process with normalized runtime defaults."""

    if replace_env:
        inherit_environment = False
    child_env = dict(os.environ) if inherit_environment else {}
    if env:
        child_env.update({str(key): str(value) for key, value in env.items()})
    kwargs = {
        "cwd": cwd,
        "env": child_env,
        "stdin": stdin,
        "stdout": stdout,
        "stderr": stderr,
        "start_new_session": start_new_session,
    }
    normalized_pass_fds = tuple(int(item) for item in pass_fds)
    if normalized_pass_fds:
        # Preserve compatibility with injected/fake ``Popen`` callables and
        # non-POSIX launchers when no descriptor inheritance was requested.
        kwargs["pass_fds"] = normalized_pass_fds
        _rewind_inherited_pass_fds(normalized_pass_fds)
    if text:
        kwargs["text"] = True
    literal = [str(part) for part in command]
    deadline_handoff = nullcontext(None)
    if absolute_deadline is not None:
        from ..runtime.owner_provider_deadline import (
            DEADLINE_FD_ENV, DEADLINE_SHA256_ENV, owner_provider_deadline_selected,
            prepare_owner_provider_deadline_handoff,
        )
        if owner_provider_deadline_selected(literal):
            if any(name in child_env for name in (DEADLINE_FD_ENV, DEADLINE_SHA256_ENV)):
                raise ValueError("owner provider deadline environment is created by the launcher")
            deadline_handoff = prepare_owner_provider_deadline_handoff(
                command=literal, workspace=cwd, absolute_deadline=absolute_deadline)
    proof_flags = ("--finite-proof-query-context", "--finite-proof-query-sha256", "--finite-proof-query-context-cid")
    with deadline_handoff as handoff:
        if handoff is not None:
            kwargs["env"] = {**child_env, **handoff.environment}
            kwargs["pass_fds"] = (*normalized_pass_fds, *handoff.pass_fds)
        return _launch_bound_process_child(literal, kwargs, child_env=kwargs["env"],
            proof_flags=proof_flags, cwd=cwd, dispatch_binding=dispatch_binding,
            start_new_session=start_new_session)


def _launch_bound_process_child(literal, kwargs, *, child_env, proof_flags, cwd,
        dispatch_binding, start_new_session):
    if not any(part == flag or part.startswith(flag + "=") for part in literal for flag in proof_flags):
        return subprocess.Popen(literal, **kwargs)
    from ..runtime.finite_proof_query_worker_dispatch import require_finite_proof_query_worker_dispatch
    guard = require_finite_proof_query_worker_dispatch(command=literal, worktree=cwd,
        environment=child_env, dispatch_binding=dispatch_binding)
    # The owner grants one exact wrapper birth, then a separate isolated-worker
    # fence. A missing broker must fail before the native provider is spawned.
    kwargs["env"] = {**child_env, **guard.child_environment()}
    process = None
    try:
        process = subprocess.Popen(literal, **kwargs)
        guard.note_spawned(process)
        return process
    except BaseException:
        if process is not None:
            # Birth succeeded: fence and reap this actual group even when ACK
            # fails before the caller can install its on_started callback.
            birth = read_process_birth(process.pid)
            fenced = terminate_pid_tree(process.pid, grace_seconds=5.0,
                freeze_first=True, require_gone=True,
                owned_process_group_id=process.pid if start_new_session else None,
                expected_root_start_time_ticks=birth.start_time_ticks if birth is not None else None)
            process.wait(timeout=5.0)
            if not fenced:
                raise RuntimeError("proof-query dispatch ACK failure could not be fenced")
        guard.abort()
        raise


class SupervisorRuntimeEnsureCallback(Protocol):
    """Callable signature for launching a project-bound supervisor wrapper."""

    def __call__(self, argv: Sequence[str], *, state_dir: Path, state_prefix: str) -> dict[str, Any]:
        ...


@dataclass(frozen=True)
class SupervisorRuntimeOperations:
    """Project-bound runtime operations for a reusable supervisor wrapper."""

    repair_runtime: Callable[[Path, str], dict[str, Any]]
    is_running: Callable[[Path, str], bool]
    ensure_running: SupervisorRuntimeEnsureCallback


def pop_bool_flag(argv: list[str], flag: str) -> bool:
    """Remove a boolean flag from argv in place and return whether it was present."""

    found = False
    kept: list[str] = []
    for item in argv:
        if item == flag:
            found = True
            continue
        kept.append(item)
    argv[:] = kept
    return found


def supervisor_runtime_paths(
    state_dir: Path,
    state_prefix: str,
    *,
    implementation_lock_name: str = "implementation.lock",
) -> dict[str, Path]:
    """Return the conventional runtime marker paths for an implementation supervisor."""

    return {
        "supervisor_status": state_dir / f"{state_prefix}_supervisor_status.json",
        "managed_daemon_pid": state_dir / f"{state_prefix}_managed_daemon.pid",
        "wrapper_pid": state_dir / f"{state_prefix}_supervisor_wrapper.pid",
        "wrapper_out": state_dir / f"{state_prefix}_supervisor_wrapper.out",
        "implementation_lock": state_dir / implementation_lock_name,
    }


def runtime_lock_owner_is_alive(path: Path) -> bool:
    """Return whether an implementation lock still belongs to a live owner process."""

    metadata = read_json(path)
    try:
        pid = int(metadata.get("pid") or 0)
    except (TypeError, ValueError):
        return False
    if not pid_alive(pid):
        return False
    owner_script = str(metadata.get("owner_script") or "")
    command_line = process_args(pid)
    if owner_script and command_line and owner_script not in command_line:
        owner_module_stem = Path(owner_script).stem
        if not owner_module_stem or owner_module_stem not in command_line:
            return False
    return True


def repair_supervisor_runtime(
    state_dir: Path,
    state_prefix: str,
    *,
    running_states: frozenset[str] = DEFAULT_SUPERVISOR_RUNNING_STATES,
    implementation_lock_name: str = "implementation.lock",
) -> dict[str, Any]:
    """Clear stale supervisor pid files, daemon pid files, locks, and running status."""

    paths = supervisor_runtime_paths(
        state_dir,
        state_prefix,
        implementation_lock_name=implementation_lock_name,
    )
    repairs: dict[str, Any] = {"removed": [], "updated_status": False}
    for key in ("managed_daemon_pid", "wrapper_pid"):
        path = paths[key]
        pid = read_pid_file(path)
        if not path.exists():
            continue
        if pid and pid_alive(pid):
            continue
        if remove_runtime_marker(path):
            repairs["removed"].append(str(path))

    lock_path = paths["implementation_lock"]
    try:
        with serialized_lock_update(lock_path):
            if lock_path.exists() and not runtime_lock_owner_is_alive(lock_path):
                if remove_runtime_marker(lock_path):
                    repairs["removed"].append(str(lock_path))
    except (OSError, RuntimeError) as exc:
        # Runtime repair is a recovery convenience, never authority to mutate
        # a lease whose ownership could not be inspected atomically.
        repairs["implementation_lock_repair_error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    status_path = paths["supervisor_status"]
    status = read_json(status_path)
    try:
        supervisor_pid = int(status.get("supervisor_pid") or 0)
    except (TypeError, ValueError):
        supervisor_pid = 0
    try:
        daemon_pid = int(status.get("daemon_pid") or 0)
    except (TypeError, ValueError):
        daemon_pid = 0
    status_value = str(status.get("status") or "")
    supervisor_alive = pid_alive(supervisor_pid)
    daemon_alive = pid_alive(daemon_pid)
    if status and status_value in running_states and not supervisor_alive:
        status.update(
            {
                "status": "stale",
                "repaired_at": now_iso(),
                "repair_reason": "supervisor_pid_not_running",
                "supervisor_pid_alive": False,
                "daemon_pid_alive": daemon_alive,
            }
        )
        write_json(status_path, status)
        repairs["updated_status"] = True
    return repairs


def supervisor_pid_matches(
    pid: int,
    *,
    process_match_any: Sequence[str] = (),
    process_predicate: Callable[[int], bool] | None = None,
) -> bool:
    """Return whether a live pid looks like the expected supervisor process."""

    if not pid_alive(pid):
        return False
    if process_predicate is not None and process_predicate(pid):
        return True
    if not process_match_any:
        return True
    command_line = process_args(pid)
    return any(marker and marker in command_line for marker in process_match_any)


def supervisor_is_running(
    state_dir: Path,
    state_prefix: str,
    *,
    process_match_any: Sequence[str] = (),
    process_predicate: Callable[[int], bool] | None = None,
    implementation_lock_name: str = "implementation.lock",
) -> bool:
    """Return whether the conventional wrapper/status markers point to a live supervisor."""

    paths = supervisor_runtime_paths(
        state_dir,
        state_prefix,
        implementation_lock_name=implementation_lock_name,
    )
    supervisor_status = read_json(paths["supervisor_status"])
    candidates = [
        read_pid_file(paths["wrapper_pid"]),
        supervisor_status.get("supervisor_pid"),
    ]
    for candidate in candidates:
        try:
            pid = int(candidate or 0)
        except (TypeError, ValueError):
            continue
        if supervisor_pid_matches(pid, process_match_any=process_match_any, process_predicate=process_predicate):
            return True
    return False


def background_supervisor_args(
    argv: Sequence[str],
    *,
    once_flag: str = "--once",
    implement_flag: str = "--implement",
    no_implement_flag: str = "--no-implement",
) -> list[str]:
    """Return argv suitable for background execution of a supervisor."""

    args = [item for item in argv if item != once_flag]
    return implementation_supervisor_args(
        args,
        implement_flag=implement_flag,
        no_implement_flag=no_implement_flag,
    )


def implementation_supervisor_args(
    argv: Sequence[str],
    *,
    implement_flag: str = "--implement",
    no_implement_flag: str = "--no-implement",
) -> list[str]:
    """Return supervisor argv with implementation mode enabled unless explicitly disabled."""

    return with_exclusive_flag_default(argv, implement_flag, (no_implement_flag,))


@dataclass(frozen=True)
class ConfiguredSupervisorEntrypoint:
    """Project-bound entrypoint that applies supervisor argv defaults before dispatch."""

    supervisor_main: Callable[[list[str]], Any]
    default_args: Callable[[Sequence[str]], list[str]] = implementation_supervisor_args

    def with_defaults(self, argv: Sequence[str]) -> list[str]:
        """Return argv with the configured supervisor defaults applied."""

        return self.default_args(list(argv))

    def run(self, argv: Sequence[str] | None = None) -> Any:
        """Run the bound supervisor main after applying defaults."""

        return self.supervisor_main(self.with_defaults(sys.argv[1:] if argv is None else argv))


def build_configured_implementation_supervisor_entrypoint(
    supervisor_main: Callable[[list[str]], Any],
    *,
    default_args: Callable[[Sequence[str]], list[str]] = implementation_supervisor_args,
) -> ConfiguredSupervisorEntrypoint:
    """Build reusable implementation-supervisor entrypoint wiring."""

    return ConfiguredSupervisorEntrypoint(
        supervisor_main=supervisor_main,
        default_args=default_args,
    )


def build_module_implementation_supervisor_entrypoint(
    module_name: str,
    *,
    main_name: str = "main",
    default_args: Callable[[Sequence[str]], list[str]] = implementation_supervisor_args,
) -> ConfiguredSupervisorEntrypoint:
    """Build an implementation-supervisor entrypoint from an importable module main."""

    def supervisor_main(argv: list[str]) -> Any:
        module = importlib.import_module(module_name)
        main = getattr(module, main_name)
        if not callable(main):
            raise TypeError(f"{module_name}.{main_name} is not callable")
        return main(argv)

    return build_configured_implementation_supervisor_entrypoint(
        supervisor_main,
        default_args=default_args,
    )


def ensure_supervisor_running(
    argv: Sequence[str],
    *,
    state_dir: Path,
    state_prefix: str,
    repo_root: Path,
    script_path: Path,
    process_match_any: Sequence[str] = (),
    process_predicate: Callable[[int], bool] | None = None,
    prepare_environment: Callable[[], None] | None = None,
    implementation_lock_name: str = "implementation.lock",
    startup_delay_seconds: float = 1.0,
) -> dict[str, Any]:
    """Repair stale markers and launch a background supervisor when none is live."""

    repairs = repair_supervisor_runtime(
        state_dir,
        state_prefix,
        implementation_lock_name=implementation_lock_name,
    )
    if supervisor_is_running(
        state_dir,
        state_prefix,
        process_match_any=process_match_any,
        process_predicate=process_predicate,
        implementation_lock_name=implementation_lock_name,
    ):
        return {"started": False, "reason": "already_running", "repairs": repairs}

    paths = supervisor_runtime_paths(
        state_dir,
        state_prefix,
        implementation_lock_name=implementation_lock_name,
    )
    launch_args = background_supervisor_args(argv)
    command = [sys.executable, str(script_path), *launch_args]
    if prepare_environment is not None:
        prepare_environment()
    paths["wrapper_out"].parent.mkdir(parents=True, exist_ok=True)
    out_handle = paths["wrapper_out"].open("ab")
    try:
        process = launch_process_child(
            command,
            cwd=repo_root,
            stdin=subprocess.DEVNULL,
            stdout=out_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        out_handle.close()
    paths["wrapper_pid"].write_text(f"{process.pid}\n", encoding="utf-8")
    time.sleep(max(0.0, float(startup_delay_seconds)))
    return {
        "started": pid_alive(process.pid),
        "pid": process.pid,
        "command": command,
        "wrapper_out": str(paths["wrapper_out"]),
        "repairs": repairs,
    }


def build_supervisor_runtime_operations(
    *,
    repo_root: Path,
    script_path: Path,
    process_match_any: Sequence[str] = (),
    process_predicate: Callable[[int], bool] | None = None,
    prepare_environment: Callable[[], None] | None = None,
    implementation_lock_name: str = "implementation.lock",
    startup_delay_seconds: float = 1.0,
) -> SupervisorRuntimeOperations:
    """Bind generic supervisor runtime helpers to a project wrapper."""

    def repair_runtime(state_dir: Path, state_prefix: str) -> dict[str, Any]:
        return repair_supervisor_runtime(
            state_dir,
            state_prefix,
            implementation_lock_name=implementation_lock_name,
        )

    def is_running(state_dir: Path, state_prefix: str) -> bool:
        return supervisor_is_running(
            state_dir,
            state_prefix,
            process_match_any=process_match_any,
            process_predicate=process_predicate,
            implementation_lock_name=implementation_lock_name,
        )

    def ensure_running(argv: Sequence[str], *, state_dir: Path, state_prefix: str) -> dict[str, Any]:
        return ensure_supervisor_running(
            argv,
            state_dir=state_dir,
            state_prefix=state_prefix,
            repo_root=repo_root,
            script_path=script_path,
            process_match_any=process_match_any,
            process_predicate=process_predicate,
            prepare_environment=prepare_environment,
            implementation_lock_name=implementation_lock_name,
            startup_delay_seconds=startup_delay_seconds,
        )

    return SupervisorRuntimeOperations(
        repair_runtime=repair_runtime,
        is_running=is_running,
        ensure_running=ensure_running,
    )


def supervisor_run_id(now: Optional[datetime] = None) -> str:
    """Return the stable UTC run id format used by unattended supervisors."""

    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def supervised_log_path(
    daemon_dir: Path,
    *,
    prefix: str,
    run_id: str,
    suffix: str = ".log",
) -> Path:
    """Return a supervisor child log path under ``daemon_dir``."""

    return daemon_dir / f"{prefix}_{run_id}{suffix}"


def build_python_module_command(
    module: str,
    args: Sequence[str] = (),
    *,
    python_executable: str = "python3",
    unbuffered: bool = True,
) -> tuple[str, ...]:
    """Build a ``python -m`` command tuple for a reusable daemon module."""

    command = [python_executable]
    if unbuffered:
        command.append("-u")
    command.extend(["-m", module])
    command.extend(str(arg) for arg in args)
    return tuple(command)


TYPED_FAIL_CLOSED_EXIT_CODE = 78
TYPED_CHILD_BLOCKER_STATUS = "typed_child_blocker"
TYPED_FAIL_CLOSED_RECYCLE_REASON = "typed_fail_closed_exit"


def child_exit_should_restart(
    *,
    exit_code: Optional[int],
    restart_count: int,
    restart_limit: int,
    stop_requested: bool = False,
    restart_on_clean_exit: bool = False,
) -> bool:
    """Return whether a supervised child should be replaced after exit."""

    if exit_code is None or stop_requested:
        return False
    try:
        count = int(restart_count)
    except (TypeError, ValueError):
        count = 0
    try:
        limit = int(restart_limit)
    except (TypeError, ValueError):
        limit = 0
    if count >= limit:
        return False
    if int(exit_code) == TYPED_FAIL_CLOSED_EXIT_CODE:
        # Sealed-capsule bootstrap maps uncaught failures to 78. Relaunching
        # the same child command repeats that fail-closed exit instead of
        # recovering the lane.
        return False
    if int(exit_code) == 0 and not restart_on_clean_exit:
        return False
    return True


def install_stop_signal_handlers(
    signals: Sequence[int] = (signal.SIGINT, signal.SIGTERM),
    *,
    on_signal: Optional[Callable[[int, Any], None]] = None,
) -> StopSignalState:
    """Install reusable stop-request signal handlers and return mutable state."""

    state = StopSignalState()

    def request_stop(signum: int, frame: Any) -> None:
        state.mark_requested(signum)
        if on_signal is not None:
            on_signal(signum, frame)

    for signum in signals:
        signum_int = int(signum)
        state.previous_signal_handlers[signum_int] = signal.getsignal(signum_int)
        signal.signal(signum_int, request_stop)
    return state


def supervised_child_succeeded(
    *,
    child_id: str,
    exit_code: Optional[int],
    runner_terminated_child_ids: Sequence[str] = (),
    stop_requested: bool = False,
    allow_runner_terminated: bool = False,
    runner_terminated_success_codes: frozenset[int] = frozenset(
        {-signal.SIGTERM, -signal.SIGKILL}
    ),
) -> bool:
    """Return whether one supervised child should count as successful."""

    terminated_ids = {str(item) for item in runner_terminated_child_ids}
    if exit_code == 0:
        return allow_runner_terminated or str(child_id) not in terminated_ids
    if not allow_runner_terminated or stop_requested:
        return False
    return bool(
        str(child_id) in terminated_ids
        and exit_code in runner_terminated_success_codes
    )


def supervised_child_group_succeeded(
    exit_codes: Mapping[str, Optional[int]],
    *,
    runner_terminated_child_ids: Sequence[str] = (),
    stop_requested: bool = False,
    allow_runner_terminated: bool = False,
    require_children: bool = True,
) -> bool:
    """Return whether all supervised children reached acceptable exits."""

    if require_children and not exit_codes:
        return False
    return all(
        supervised_child_succeeded(
            child_id=child_id,
            exit_code=exit_code,
            runner_terminated_child_ids=runner_terminated_child_ids,
            stop_requested=stop_requested,
            allow_runner_terminated=allow_runner_terminated,
        )
        for child_id, exit_code in exit_codes.items()
    )


def child_summary_age_seconds(
    path: Path,
    data: Mapping[str, Any],
    *,
    timestamp_fields: Sequence[str] = (
        "heartbeat_at",
        "updated_at",
        "active_packet_last_heartbeat_at",
        "finished_at",
        "created_at",
        "started_at",
    ),
    now: Optional[float] = None,
    ) -> Optional[float]:
    """Return the age of a child summary from known timestamps or mtime."""

    now_epoch = time.time() if now is None else float(now)
    ages: list[float] = []
    for key in timestamp_fields:
        age_seconds = timestamp_age_seconds(data.get(key), now=now_epoch)
        if age_seconds is not None:
            ages.append(age_seconds)
    if ages:
        return min(ages)
    try:
        return max(0.0, now_epoch - path.stat().st_mtime)
    except OSError:
        return None


def timestamp_age_seconds(value: Any, *, now: Optional[float] = None) -> Optional[float]:
    """Return the age in seconds for an ISO timestamp-like value."""

    parsed = parse_timestamp(value)
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    now_epoch = time.time() if now is None else float(now)
    return max(0.0, now_epoch - parsed.timestamp())


def summarize_child_summary_files(
    paths: Sequence[Path],
    *,
    spec: ChildSummaryHealthSpec,
    stale_seconds: float = 0.0,
    now: Optional[float] = None,
) -> dict[str, Any]:
    """Summarize reusable health signals from supervisor child JSON files."""

    summary_count = 0
    active_count = 0
    waiting_count = 0
    scope_counts: Counter[str] = Counter()
    latest_reasons: Counter[str] = Counter()
    summary_age_seconds: dict[str, float] = {}
    stale_child_ids: set[str] = set()
    numeric_totals: dict[str, int] = {field: 0 for field in spec.numeric_total_fields}
    threshold = max(0.0, float(stale_seconds))
    for path in paths:
        if not path.exists():
            continue
        data = read_json(path)
        if not data:
            continue
        summary_count += 1
        worker_id = str(data.get(spec.worker_id_field) or path.stem)
        scope = str(data.get(spec.scope_field) or "unscoped")
        scope_counts[scope] += 1
        age_seconds = child_summary_age_seconds(
            path,
            data,
            timestamp_fields=spec.timestamp_fields,
            now=now,
        )
        if age_seconds is not None:
            summary_age_seconds[worker_id] = round(float(age_seconds), 3)
            if threshold > 0.0 and age_seconds >= threshold:
                stale_child_ids.add(worker_id)
        latest_reason = str(data.get(spec.latest_reason_field) or "")
        if latest_reason:
            latest_reasons[latest_reason] += 1
        active_phase = str(data.get(spec.active_phase_field) or "")
        active_ids = data.get(spec.active_ids_field) or []
        has_active_work = bool(
            active_phase in spec.active_phases
            and isinstance(active_ids, list)
            and active_ids
        )
        if has_active_work:
            active_count += 1
        if latest_reason in spec.waiting_reasons and not has_active_work:
            waiting_count += 1
        for field in spec.numeric_total_fields:
            try:
                numeric_totals[field] += int(data.get(field, 0) or 0)
            except (TypeError, ValueError):
                pass

    return {
        "active_count": active_count,
        "latest_stop_reasons": dict(sorted(latest_reasons.items())),
        "numeric_totals": dict(sorted(numeric_totals.items())),
        "scope_counts": dict(sorted(scope_counts.items())),
        "stale_child_ids": sorted(stale_child_ids),
        "stale_count": len(stale_child_ids),
        "summary_age_seconds": dict(sorted(summary_age_seconds.items())),
        "summary_count": summary_count,
        "waiting_count": waiting_count,
    }


def terminate_process_group(process: subprocess.Popen[Any], signum: int) -> bool:
    """Signal a child process group, falling back to the child process itself."""

    if process.poll() is not None:
        return False
    try:
        os.killpg(process.pid, signum)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        try:
            process.send_signal(signum)
            return True
        except OSError:
            return False


def _captured_process_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


class ProcessGroupCancelled(RuntimeError):
    """Raised after a cancellation predicate fences an owned process group."""

    def __init__(self, reason: str = "cancellation_requested") -> None:
        self.reason = str(reason or "cancellation_requested")
        super().__init__(self.reason)


class ProcessGroupCleanupUnverified(RuntimeError):
    """The owned process group has not been proved absent after cleanup."""

    def __init__(self, reason: str = "process_group_cleanup_unverified") -> None:
        self.reason = reason if isinstance(reason, str) and reason.isidentifier() else "process_group_cleanup_unverified"
        super().__init__("process group cleanup unverified")


def run_process_group_capture(
    command: Sequence[str],
    *,
    cwd: Path | str,
    env: Optional[Mapping[str, object]] = None,
    input_text: Optional[str] = None,
    timeout_seconds: float,
    kill_wait_seconds: float = 5.0,
    start_new_session: bool = True,
    text: bool = True,
) -> dict[str, Any]:
    """Run a child process group, capturing output and killing leaks on timeout."""

    started = time.time()
    process: Optional[subprocess.Popen[Any]] = None
    try:
        input_value: Any = input_text
        if input_text is not None and not text:
            input_value = input_text.encode("utf-8")
        process = launch_process_child(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE if input_text is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=start_new_session,
            text=text,
        )
        stdout, stderr = process.communicate(
            input=input_value,
            timeout=max(1.0, float(timeout_seconds)),
        )
        return {
            "duration_seconds": round(time.time() - started, 3),
            "exit_code": process.returncode,
            "status": "completed",
            "stderr": _captured_process_text(stderr),
            "stdout": _captured_process_text(stdout),
        }
    except OSError as exc:
        return {
            "duration_seconds": round(time.time() - started, 3),
            "exit_code": None,
            "status": "failed",
            "stderr": str(exc),
            "stdout": "",
        }
    except subprocess.TimeoutExpired as exc:
        stdout: Any = exc.stdout
        stderr: Any = exc.stderr
        if process is not None:
            terminate_process_group(process, signal.SIGTERM)
            try:
                stdout, stderr = process.communicate(
                    timeout=max(0.0, float(kill_wait_seconds))
                )
            except subprocess.TimeoutExpired as term_exc:
                stdout = term_exc.stdout if term_exc.stdout is not None else stdout
                stderr = term_exc.stderr if term_exc.stderr is not None else stderr
                terminate_process_group(process, signal.SIGKILL)
                try:
                    stdout, stderr = process.communicate(
                        timeout=max(0.0, float(kill_wait_seconds))
                    )
                except subprocess.TimeoutExpired as kill_exc:
                    stdout = kill_exc.stdout if kill_exc.stdout is not None else stdout
                    stderr = kill_exc.stderr if kill_exc.stderr is not None else stderr
        return {
            "duration_seconds": round(time.time() - started, 3),
            "exit_code": process.returncode if process is not None else None,
            "status": "timeout",
            "stderr": _captured_process_text(stderr),
            "stdout": _captured_process_text(stdout),
            "timeout_seconds": float(timeout_seconds),
        }


def run_process_group_stream(
    command: Sequence[str],
    *,
    cwd: Path | str,
    stdout: Any,
    stderr: Any = subprocess.STDOUT,
    input_text: Optional[str] = None,
    env: Optional[Mapping[str, object]] = None,
    inherit_environment: bool = True,
    replace_env: bool = False,
    timeout_seconds: float,
    absolute_deadline: float | None = None,
    progress_timeout_seconds: float | None = None,
    max_timeout_seconds: float | None = None,
    progress_paths: Sequence[Path | str] = (),
    on_started: Callable[[subprocess.Popen[Any]], None] | None = None,
    on_progress: Callable[[Mapping[str, Any]], None] | None = None,
    cancel_requested: Callable[[], bool | str] | None = None,
    cancellation_reason: str = "cancellation_requested",
    progress_poll_seconds: float = 1.0,
    termination_grace_seconds: float = 5.0,
    text: bool = True,
    pass_fds: Sequence[int] = (),
    dispatch_binding: Mapping[str, object] | None = None,
) -> subprocess.CompletedProcess[Any]:
    """Run a streamed child in an owned process group and fence it on timeout.

    ``timeout_seconds`` retains the historical absolute-deadline behaviour.
    Supplying ``progress_timeout_seconds`` enables an idle-progress deadline:
    output-file or ``progress_paths`` mutations renew that deadline until the
    independent ``max_timeout_seconds`` hard cap.  The hard cap prevents a
    noisy or malicious child from extending its lease forever. Supplying only
    ``on_progress`` retains the absolute deadline while polling the same
    progress marker for telemetry.

    ``absolute_deadline`` is an optional monotonic deadline shared with earlier
    provider work. Launch and birth-callback time consume that lease; an expired
    lease cannot start a child or become a fresh relative timeout after birth.
    Elapsed telemetry includes launch and callbacks, and is captured before
    timeout cleanup; cleanup grace does not become provider execution time.
    """

    if absolute_deadline is not None and (
        type(absolute_deadline) not in (int, float)
        or not -sys.float_info.max <= absolute_deadline <= sys.float_info.max
    ):
        raise ValueError("absolute_deadline must be a finite monotonic timestamp")

    invocation_started = time.monotonic()
    progress_events = 0
    idle_timeout: float | None = None
    hard_timeout: float | None = None

    def annotate_timeout(exc: subprocess.TimeoutExpired, observed_at: float) -> None:
        # All expiry paths share these observations, including expiry before
        # monitoring starts and subprocess.communicate's own TimeoutExpired.
        setattr(exc, "elapsed_seconds", max(0.0, observed_at - invocation_started))
        setattr(exc, "progress_events", progress_events)
        setattr(exc, "progress_timeout_seconds", idle_timeout)
        setattr(exc, "max_timeout_seconds", (
            hard_timeout if hard_timeout is not None
            else max(0.0, float(timeout_seconds))
        ))

    def remaining_absolute_budget() -> float | None:
        if absolute_deadline is None:
            return None
        observed_at = time.monotonic()
        remaining = absolute_deadline - observed_at
        if remaining <= 0:
            exc = subprocess.TimeoutExpired(cmd=list(command), timeout=0.0)
            setattr(exc, "timeout_reason", "absolute_deadline")
            setattr(exc, "absolute_deadline", absolute_deadline)
            annotate_timeout(exc, observed_at)
            raise exc
        return remaining

    input_value: Any = input_text
    if input_text is not None and not text:
        input_value = input_text.encode("utf-8")
    poll_seconds: float | None = None
    monitor_progress = (
        progress_timeout_seconds is not None
        or on_progress is not None
        or cancel_requested is not None
    )
    if progress_timeout_seconds is not None:
        idle_timeout = float(progress_timeout_seconds)
        hard_timeout = float(
            timeout_seconds
            if max_timeout_seconds is None
            else max_timeout_seconds
        )
        if (
            not math.isfinite(idle_timeout)
            or not math.isfinite(hard_timeout)
            or idle_timeout <= 0
            or hard_timeout <= 0
        ):
            raise ValueError(
                "progress and maximum timeouts must be finite and positive"
            )
        if hard_timeout < idle_timeout:
            raise ValueError(
                "max_timeout_seconds cannot be shorter than "
                "progress_timeout_seconds"
            )
        requested_poll_seconds = float(progress_poll_seconds)
        if (
            not math.isfinite(requested_poll_seconds)
            or requested_poll_seconds <= 0
        ):
            raise ValueError(
                "progress_poll_seconds must be finite and positive"
            )
        poll_seconds = max(
            0.01,
            min(requested_poll_seconds, idle_timeout),
        )
    elif monitor_progress:
        hard_timeout = max(0.0, float(timeout_seconds))
        requested_poll_seconds = float(progress_poll_seconds)
        if (
            not math.isfinite(requested_poll_seconds)
            or requested_poll_seconds <= 0
        ):
            raise ValueError(
                "progress_poll_seconds must be finite and positive"
            )
        poll_seconds = max(0.01, requested_poll_seconds)
    remaining_absolute_budget()
    deadline_options = {}
    if absolute_deadline is not None:
        from ..runtime.owner_provider_deadline import owner_provider_deadline_selected
        if owner_provider_deadline_selected(command):
            deadline_options["absolute_deadline"] = absolute_deadline
    process = launch_process_child(
        command,
        cwd=cwd,
        env=env,
        inherit_environment=inherit_environment,
        replace_env=replace_env,
        stdin=subprocess.PIPE if input_text is not None else None,
        stdout=stdout,
        stderr=stderr,
        start_new_session=True,
        text=text,
        pass_fds=pass_fds,
        **deadline_options,
        **({"dispatch_binding": dispatch_binding} if dispatch_binding is not None else {}),
    )
    callback_failure_cleaned = False
    deferred_deadline_failure: subprocess.TimeoutExpired | None = None
    try:
        if on_started is not None:
            try:
                on_started(process)
            except BaseException as callback_error:
                # A caller that requires durable birth evidence must never
                # leave an unaccounted child or daemonized group running when
                # persistence fails.  Fence before poll/wait can reap the
                # leader and make its dedicated group undiscoverable.
                try:
                    birth = read_process_birth(process.pid)
                except OSError:
                    birth = None
                fenced = terminate_pid_tree(
                    process.pid,
                    grace_seconds=max(
                        0.1,
                        float(termination_grace_seconds),
                    ),
                    freeze_first=True,
                    require_gone=True,
                    owned_process_group_id=process.pid,
                    expected_root_start_time_ticks=(
                        birth.start_time_ticks if birth is not None else None
                    ),
                )
                try:
                    process.wait(
                        timeout=max(0.1, float(termination_grace_seconds))
                    )
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError(
                        "provider runner callback failure could not be reaped"
                    ) from exc
                # The leader is now reaped and its numeric PID may be reused.
                # Prevent the generic exception cleanup below from acting on
                # that unbound number a second time.
                callback_failure_cleaned = True
                if not fenced:
                    raise RuntimeError(
                        "provider runner callback failure could not be fenced"
                    ) from callback_error
                raise
        remaining = remaining_absolute_budget()
        if not monitor_progress:
            process.communicate(
                input=input_value,
                timeout=(max(0.0, float(timeout_seconds)) if remaining is None
                         else min(max(0.0, float(timeout_seconds)), remaining)),
            )
        else:
            assert hard_timeout is not None
            assert poll_seconds is not None
            started = time.monotonic()
            hard_deadline = started + hard_timeout
            if absolute_deadline is not None:
                hard_deadline = min(hard_deadline, absolute_deadline)
            idle_deadline = (
                started + idle_timeout
                if idle_timeout is not None
                else None
            )
            progress_marker = _stream_progress_marker(
                stdout,
                stderr=stderr,
                progress_paths=progress_paths,
            )
            input_thread: threading.Thread | None = None
            if process.stdin is not None:
                stdin_stream = process.stdin
                # ``communicate`` must not race the bounded writer during
                # timeout cleanup.
                process.stdin = None

                def write_input() -> None:
                    try:
                        if input_value is not None:
                            stdin_stream.write(input_value)
                            stdin_stream.flush()
                    except (BrokenPipeError, OSError, ValueError):
                        pass
                    finally:
                        try:
                            stdin_stream.close()
                        except OSError:
                            pass

                input_thread = threading.Thread(
                    target=write_input,
                    name="supervisor-stream-input",
                    daemon=True,
                )
                input_thread.start()

            while True:
                # Check before poll can reap a completed leader: a slow
                # progress callback must not turn an expired lease into success.
                remaining_absolute_budget()
                if process.poll() is not None:
                    break
                now = time.monotonic()
                if cancel_requested is not None:
                    cancellation = cancel_requested()
                    if cancellation:
                        reason = (
                            cancellation
                            if isinstance(cancellation, str)
                            else cancellation_reason
                        )
                        raise ProcessGroupCancelled(str(reason))
                timeout_reason = ""
                if now >= hard_deadline:
                    timeout_reason = "hard_timeout" if idle_timeout is not None else "absolute_timeout"
                    if absolute_deadline is not None and hard_deadline == absolute_deadline:
                        timeout_reason = "absolute_deadline"
                elif idle_deadline is not None and now >= idle_deadline:
                    timeout_reason = "progress_idle_timeout"
                if timeout_reason:
                    timeout_value = hard_timeout
                    if timeout_reason == "progress_idle_timeout":
                        assert idle_timeout is not None
                        timeout_value = idle_timeout
                    exc = subprocess.TimeoutExpired(
                        cmd=list(command),
                        timeout=timeout_value,
                    )
                    setattr(exc, "timeout_reason", timeout_reason)
                    annotate_timeout(exc, now)
                    if timeout_reason == "absolute_deadline":
                        setattr(exc, "absolute_deadline", absolute_deadline)
                    raise exc

                wait_deadlines = [
                    poll_seconds,
                    max(0.001, hard_deadline - now),
                ]
                if idle_deadline is not None:
                    wait_deadlines.append(
                        max(0.001, idle_deadline - now)
                    )
                wait_seconds = min(wait_deadlines)
                try:
                    process.wait(timeout=wait_seconds)
                except subprocess.TimeoutExpired:
                    pass
                next_marker = _stream_progress_marker(
                    stdout,
                    stderr=stderr,
                    progress_paths=progress_paths,
                )
                if next_marker != progress_marker:
                    progress_marker = next_marker
                    progress_events += 1
                    observed_at = time.monotonic()
                    if idle_timeout is not None:
                        idle_deadline = observed_at + idle_timeout
                    if on_progress is not None:
                        try:
                            on_progress(
                                {
                                    "elapsed_seconds": max(
                                        0.0, observed_at - invocation_started
                                    ),
                                    "progress_events": progress_events,
                                    "progress_timeout_seconds": idle_timeout,
                                    "max_timeout_seconds": hard_timeout,
                                }
                            )
                        except Exception:
                            # Progress telemetry must never change child
                            # execution semantics.
                            pass
            if input_thread is not None:
                input_thread.join(timeout=0.1)
        # Waiting or a callback can finish after the shared lease, including
        # when the leader has already exited. Cleanup retains its own grace.
        remaining_absolute_budget()
    except ProcessGroupCancelled:
        # A canonical-board cancellation is an authority hand-off, so the
        # provider tree must be unable to execute before the caller can release
        # its task/resource claims. Freeze first to close TERM-handler fork
        # races, include the stable process group owned by the session leader,
        # and do not return until the strict fence proves every member gone.
        terminate_pid_tree(
            process.pid,
            grace_seconds=max(0.0, float(termination_grace_seconds)),
            freeze_first=True,
            require_gone=True,
            owned_process_group_id=process.pid,
        )
        # The strict fence treats zombies as non-executable; reap the direct
        # child before propagating cancellation so no process resource leaks.
        process.wait()
        raise
    except subprocess.TimeoutExpired as exc:
        timeout_observed_at = time.monotonic()
        if absolute_deadline is not None and timeout_observed_at >= absolute_deadline:
            setattr(exc, "timeout_reason", "absolute_deadline")
            setattr(exc, "absolute_deadline", absolute_deadline)
        annotate_timeout(exc, timeout_observed_at)
        timeout_exc = subprocess.TimeoutExpired(
            cmd=list(command),
            timeout=float(getattr(exc, "timeout", timeout_seconds)),
            output=exc.output,
            stderr=exc.stderr,
        )
        for attribute in (
            "timeout_reason",
            "elapsed_seconds",
            "progress_events",
            "progress_timeout_seconds",
            "max_timeout_seconds",
            "absolute_deadline",
        ):
            if hasattr(exc, attribute):
                setattr(timeout_exc, attribute, getattr(exc, attribute))
        if absolute_deadline is not None and process.returncode is not None:
            # A callback may run after wait has reaped the leader. Its numeric
            # PID is no longer ours to walk/kill; quiesce the owned group below
            # before reporting the late deadline observation.
            deferred_deadline_failure = timeout_exc
        else:
            terminate_pid_tree(
                process.pid,
                grace_seconds=max(0.0, float(termination_grace_seconds)),
            )
            try:
                process.communicate(timeout=max(0.1, float(termination_grace_seconds)))
            except subprocess.TimeoutExpired:
                terminate_process_group(process, signal.SIGKILL)
                process.communicate()
            raise timeout_exc from exc
    # A successful CLI process may have daemonized descendants that closed
    # their inherited output descriptors.  They remain in the owned session
    # and could mutate the checkout after the implementation fence's final
    # check, so quiesce the complete group before returning to validation.
    def group_alive() -> bool:
        try:
            os.killpg(process.pid, 0)
            if sys.platform == "linux":
                # killpg(..., 0) also succeeds for an unreaped orphan zombie.
                # Reuse the strict native identity census: only an observed,
                # nonempty all-zombie group proves no member can execute.
                # Unavailable/empty observations retain the existing fence.
                snapshot = _process_identity_snapshot()
                if snapshot.available:
                    members = [record for record in dict(snapshot.processes).values() if record[2] == process.pid]
                    if members and all(record[0] == "Z" for record in members):
                        return False
            return True
        except OSError as error:
            if error.errno == errno.ESRCH:
                return False
            raise ProcessGroupCleanupUnverified() from None

    def signal_group(signum: int) -> bool:
        try:
            os.killpg(process.pid, signum)
            return True
        except OSError as error:
            if error.errno == errno.ESRCH:
                return False
            raise ProcessGroupCleanupUnverified() from None

    def wait_for_group_absence(wait_seconds: float) -> bool:
        deadline = time.monotonic() + wait_seconds
        while group_alive():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.02, remaining))
        return True

    if group_alive():
        grace = max(0.0, float(termination_grace_seconds))
        if signal_group(signal.SIGTERM) and not wait_for_group_absence(grace):
            if signal_group(signal.SIGKILL) and not wait_for_group_absence(max(0.1, grace)):
                raise ProcessGroupCleanupUnverified()
    if deferred_deadline_failure is not None:
        raise deferred_deadline_failure
    return subprocess.CompletedProcess(
        args=list(command),
        returncode=int(process.returncode or 0),
    )


def _stream_progress_marker(
    stdout: Any,
    *,
    stderr: Any = None,
    progress_paths: Sequence[Path | str],
    max_entries: int = 512,
) -> tuple[tuple[str, int, int], ...]:
    """Return a bounded metadata marker for streamed output and checkpoints."""

    marker: list[tuple[str, int, int]] = []
    try:
        stat = os.fstat(stdout.fileno())
        marker.append(("<stdout>", int(stat.st_size), int(stat.st_mtime_ns)))
    except (AttributeError, OSError, ValueError):
        pass
    if not any(
        stderr is sentinel
        for sentinel in (
            None,
            subprocess.STDOUT,
            subprocess.PIPE,
            subprocess.DEVNULL,
        )
    ):
        try:
            stat = os.fstat(stderr.fileno())
            marker.append(("<stderr>", int(stat.st_size), int(stat.st_mtime_ns)))
        except (AttributeError, OSError, ValueError):
            pass

    remaining = max(0, int(max_entries))
    for raw_path in progress_paths:
        if remaining <= 0:
            break
        root = Path(raw_path)
        try:
            root_stat = root.lstat()
        except OSError:
            marker.append((str(root), -1, -1))
            remaining -= 1
            continue
        marker.append(
            (str(root), int(root_stat.st_size), int(root_stat.st_mtime_ns))
        )
        remaining -= 1
        if not root.is_dir() or root.is_symlink():
            continue
        try:
            descendants = sorted(root.rglob("*"), key=lambda item: str(item))
        except OSError:
            continue
        for descendant in descendants:
            if remaining <= 0:
                break
            try:
                stat = descendant.lstat()
            except OSError:
                continue
            marker.append(
                (
                    str(descendant),
                    int(stat.st_size),
                    int(stat.st_mtime_ns),
                )
            )
            remaining -= 1
    return tuple(marker)


def terminate_process_with_grace(
    process: subprocess.Popen[Any],
    *,
    grace_seconds: float = 10.0,
    kill_wait_seconds: float = 5.0,
    terminate_signal: int = signal.SIGTERM,
    kill_signal: int = signal.SIGKILL,
) -> ProcessTerminationResult:
    """Terminate a child process group, escalating to kill after a grace period."""

    pid = int(process.pid)
    initial_exit_code = process.poll()
    if initial_exit_code is not None:
        return ProcessTerminationResult(
            pid=pid,
            initial_exit_code=int(initial_exit_code),
            final_exit_code=int(initial_exit_code),
        )

    terminate_sent = terminate_process_group(process, terminate_signal)
    kill_sent = False
    timed_out = False
    try:
        process.wait(timeout=max(0.0, float(grace_seconds)))
    except subprocess.TimeoutExpired:
        kill_sent = terminate_process_group(process, kill_signal)
        try:
            process.wait(timeout=max(0.0, float(kill_wait_seconds)))
        except subprocess.TimeoutExpired:
            timed_out = True

    final_exit_code = process.poll()
    return ProcessTerminationResult(
        pid=pid,
        initial_exit_code=initial_exit_code,
        final_exit_code=int(final_exit_code) if final_exit_code is not None else None,
        terminate_sent=terminate_sent,
        kill_sent=kill_sent,
        timed_out=timed_out,
    )


def terminate_processes_with_grace(
    processes: (
        Mapping[str, Optional[subprocess.Popen[Any]]]
        | Sequence[tuple[str, Optional[subprocess.Popen[Any]]]]
    ),
    *,
    grace_seconds: float = 10.0,
    kill_wait_seconds: float = 5.0,
    terminate_signal: int = signal.SIGTERM,
    kill_signal: int = signal.SIGKILL,
) -> dict[str, ProcessTerminationResult]:
    """Terminate many child process groups after signaling all active children first."""

    items = processes.items() if isinstance(processes, Mapping) else processes
    active: list[tuple[str, subprocess.Popen[Any], Optional[int], bool]] = []
    results: dict[str, ProcessTerminationResult] = {}
    for child_id, process in items:
        if process is None:
            continue
        child_key = str(child_id)
        initial_exit_code = process.poll()
        if initial_exit_code is not None:
            results[child_key] = ProcessTerminationResult(
                pid=int(process.pid),
                initial_exit_code=int(initial_exit_code),
                final_exit_code=int(initial_exit_code),
            )
            continue
        terminate_sent = terminate_process_group(process, terminate_signal)
        active.append((child_key, process, initial_exit_code, terminate_sent))

    deadline = time.time() + max(0.0, float(grace_seconds))
    kill_candidates: list[tuple[str, subprocess.Popen[Any], Optional[int], bool]] = []
    for child_key, process, initial_exit_code, terminate_sent in active:
        try:
            process.wait(timeout=max(0.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            pass
        final_exit_code = process.poll()
        if final_exit_code is None:
            kill_candidates.append(
                (child_key, process, initial_exit_code, terminate_sent)
            )
            continue
        results[child_key] = ProcessTerminationResult(
            pid=int(process.pid),
            initial_exit_code=initial_exit_code,
            final_exit_code=int(final_exit_code) if final_exit_code is not None else None,
            terminate_sent=terminate_sent,
            kill_sent=False,
            timed_out=False,
        )

    kill_results: list[
        tuple[str, subprocess.Popen[Any], Optional[int], bool, bool]
    ] = []
    for child_key, process, initial_exit_code, terminate_sent in kill_candidates:
        kill_results.append(
            (
                child_key,
                process,
                initial_exit_code,
                terminate_sent,
                terminate_process_group(process, kill_signal),
            )
        )

    kill_deadline = time.time() + max(0.0, float(kill_wait_seconds))
    for child_key, process, initial_exit_code, terminate_sent, kill_sent in kill_results:
        timed_out = False
        try:
            process.wait(timeout=max(0.0, kill_deadline - time.time()))
        except subprocess.TimeoutExpired:
            timed_out = True
        final_exit_code = process.poll()
        results[child_key] = ProcessTerminationResult(
            pid=int(process.pid),
            initial_exit_code=initial_exit_code,
            final_exit_code=int(final_exit_code) if final_exit_code is not None else None,
            terminate_sent=terminate_sent,
            kill_sent=kill_sent,
            timed_out=timed_out,
        )
    return results


def _supervised_child_content_identity(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def supervised_child_identity_path(child_pid_path: Path) -> Path:
    """Return the sidecar path paired with a legacy raw PID marker."""

    suffix = child_pid_path.suffix
    stem = child_pid_path.name[: -len(suffix)] if suffix else child_pid_path.name
    return child_pid_path.with_name(f"{stem}.identity.json")


def _configured_child_identity_path(spec: SupervisedChildSpec) -> Path | None:
    raw_path = str(
        spec.env.get(SUPERVISED_CHILD_IDENTITY_PATH_ENV, "") or ""
    ).strip()
    if not raw_path:
        return None
    path = Path(raw_path)
    return path if path.is_absolute() else spec.repo_root / path


def _configured_child_owner_scope(
    spec: SupervisedChildSpec,
) -> dict[str, str] | None:
    raw_scope = str(
        spec.env.get(SUPERVISED_CHILD_OWNER_SCOPE_ENV, "") or ""
    ).strip()
    if not raw_scope:
        return None
    try:
        payload = json.loads(raw_scope)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or not payload:
        return None
    if not all(
        isinstance(key, str)
        and key
        and isinstance(value, str)
        and value
        for key, value in payload.items()
    ):
        return None
    return {str(key): str(value) for key, value in payload.items()}


def _write_bytes_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    try:
        with temporary.open("xb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _supervised_child_log_marker_mode(spec: SupervisedChildSpec) -> str:
    mode = spec.env.get(
        SUPERVISED_CHILD_LOG_MARKER_MODE_ENV,
        os.environ.get(SUPERVISED_CHILD_LOG_MARKER_MODE_ENV, "symlink"),
    )
    if mode not in ("symlink", "regular-json"):
        raise RuntimeError("invalid supervised child log marker mode")
    if mode == "regular-json" and spec.latest_log_path is None:
        raise RuntimeError("regular child log marker requires a latest-log path")
    return mode


def _open_child_log_directory(path: Path, *, create: bool = False) -> int:
    """Open a directory without traversing symlinks, including ancestors."""

    absolute = path.absolute()
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    descriptor = os.open(absolute.anchor, flags)
    try:
        for component in absolute.parts[1:]:
            if component in ("", ".", ".."):
                raise RuntimeError("invalid supervised child log directory")
            try:
                child_descriptor = os.open(component, flags, dir_fd=descriptor)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(component, 0o700, dir_fd=descriptor)
                except FileExistsError:
                    pass
                child_descriptor = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child_descriptor
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _child_log_marker_basename(value: Any) -> str:
    if (not isinstance(value, str) or value in ("", ".", "..")
            or Path(value).name != value or "/" in value or "\\" in value
            or any(ord(character) < 32 or ord(character) == 127 for character in value)):
        raise RuntimeError("invalid supervised child log basename")
    return value


def _regular_child_log_paths(spec: SupervisedChildSpec) -> tuple[Path, Path]:
    marker = spec.resolve(spec.latest_log_path).absolute()
    log = spec.resolve(spec.log_path).absolute()
    _child_log_marker_basename(marker.name)
    _child_log_marker_basename(log.name)
    if marker.parent != log.parent or marker.name == log.name:
        raise RuntimeError("regular child log marker must share its distinct log directory")
    return marker, log


def _open_regular_child_run_log(spec: SupervisedChildSpec) -> Any:
    marker, log = _regular_child_log_paths(spec)
    directory = _open_child_log_directory(marker.parent)
    descriptor = None
    try:
        descriptor = os.open(
            log.name, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW
            | os.O_CLOEXEC | os.O_NONBLOCK, 0o600, dir_fd=directory,
        )
        metadata = os.fstat(descriptor)
        if (not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.geteuid()
                or metadata.st_nlink != 1 or stat.S_IMODE(metadata.st_mode) & 0o022):
            raise RuntimeError("untrusted supervised child run log")
        handle = os.fdopen(descriptor, "ab")
        descriptor = None
        return handle
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(directory)


def _write_regular_child_log_marker(spec: SupervisedChildSpec) -> None:
    marker, log = _regular_child_log_paths(spec)
    payload = {
        "schema": SUPERVISED_CHILD_LOG_MARKER_SCHEMA,
        "command_id": _supervised_child_content_identity({"command": list(spec.command)}),
        "log_basename": log.name,
    }
    content = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
    if len(content) > SUPERVISED_CHILD_LOG_MARKER_MAX_BYTES:
        raise RuntimeError("supervised child log marker is too large")
    directory = _open_child_log_directory(marker.parent)
    temporary = f".{marker.name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        try:
            existing = os.stat(marker.name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            existing = None
        if existing is not None and (
                existing.st_uid != os.geteuid() or existing.st_nlink != 1
                or not (stat.S_ISREG(existing.st_mode) or stat.S_ISLNK(existing.st_mode))):
            raise RuntimeError("untrusted existing supervised child log marker")
        descriptor = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600, dir_fd=directory,
        )
        with os.fdopen(descriptor, "wb") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, marker.name, src_dir_fd=directory, dst_dir_fd=directory)
        os.fsync(directory)
    finally:
        try:
            os.unlink(temporary, dir_fd=directory)
        except FileNotFoundError:
            pass
        os.close(directory)


def _read_regular_child_log_marker(spec: SupervisedChildSpec) -> Path:
    """Resolve bounded, owned regular-file provenance; never fall back on adoption."""

    marker, _new_log = _regular_child_log_paths(spec)
    try:
        directory = _open_child_log_directory(marker.parent)
    except OSError as error:
        raise RuntimeError("invalid supervised child regular log directory") from error
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
    try:
        descriptor = os.open(marker.name, flags, dir_fd=directory)
        try:
            before = os.fstat(descriptor)
            if (not stat.S_ISREG(before.st_mode) or before.st_uid != os.geteuid()
                    or before.st_nlink != 1 or stat.S_IMODE(before.st_mode) != 0o600
                    or before.st_size > SUPERVISED_CHILD_LOG_MARKER_MAX_BYTES):
                raise RuntimeError("untrusted supervised child log marker")
            raw = os.read(descriptor, SUPERVISED_CHILD_LOG_MARKER_MAX_BYTES + 1)
            after = os.fstat(descriptor)
            current = os.stat(marker.name, dir_fd=directory, follow_symlinks=False)
            signature = lambda item: (item.st_dev, item.st_ino, item.st_size,
                                      item.st_mtime_ns, item.st_ctime_ns)
            if (len(raw) > SUPERVISED_CHILD_LOG_MARKER_MAX_BYTES
                    or signature(before) != signature(after)
                    or signature(after) != signature(current)):
                raise RuntimeError("supervised child log marker changed during read")
        finally:
            os.close(descriptor)
        def closed_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ValueError("duplicate child log marker field")
            return result
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=closed_pairs)
        if (not isinstance(payload, dict)
                or set(payload) != {"schema", "command_id", "log_basename"}
                or payload["schema"] != SUPERVISED_CHILD_LOG_MARKER_SCHEMA
                or payload["command_id"] != _supervised_child_content_identity(
                    {"command": list(spec.command)})):
            raise RuntimeError("foreign supervised child log marker")
        name = _child_log_marker_basename(payload["log_basename"])
        if name == marker.name:
            raise RuntimeError("supervised child log marker points to itself")
        descriptor = os.open(name, flags, dir_fd=directory)
        try:
            target = os.fstat(descriptor)
            current_target = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if (not stat.S_ISREG(target.st_mode) or target.st_uid != os.geteuid()
                    or target.st_nlink != 1 or stat.S_IMODE(target.st_mode) & 0o022
                    or not stat.S_ISREG(current_target.st_mode)
                    or (target.st_dev, target.st_ino) != (current_target.st_dev, current_target.st_ino)):
                raise RuntimeError("untrusted supervised child run log")
        finally:
            os.close(descriptor)
        return marker.parent / name
    except (OSError, UnicodeError, ValueError, TypeError) as error:
        raise RuntimeError("invalid supervised child regular log marker") from error
    finally:
        os.close(directory)


def load_supervised_child_identity(
    path: Path,
) -> SupervisedChildIdentity | None:
    """Load one closed, content-addressed child identity record."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    if not isinstance(payload, Mapping):
        return None
    return SupervisedChildIdentity.from_dict(payload)


def write_supervised_child_identity(
    path: Path,
    *,
    pid: int,
    command: Sequence[str],
    owner_scope: Mapping[str, str],
    require_direct_child: bool = False,
    expected_process_birth: ProcessBirthIdentity | None = None,
) -> SupervisedChildIdentity:
    """Capture and atomically persist the exact birth identity of ``pid``."""

    try:
        process_birth = read_process_birth(int(pid))
    except OSError as exc:
        raise RuntimeError("supervised child process identity unavailable") from exc
    if (
        process_birth is None
        or process_birth.start_time_ticks <= 0
        or not process_birth.boot_id
    ):
        raise RuntimeError("supervised child process identity unavailable")
    if require_direct_child and process_birth.parent_pid != os.getpid():
        raise RuntimeError("supervised child is not owned by this launcher")
    if expected_process_birth is not None and (
        process_birth.pid, process_birth.start_time_ticks, process_birth.boot_id
    ) != (
        expected_process_birth.pid, expected_process_birth.start_time_ticks,
        expected_process_birth.boot_id,
    ):
        raise RuntimeError("supervised child birth changed before identity capture")
    identity = SupervisedChildIdentity(
        process_birth=process_birth,
        command=tuple(str(part) for part in command),
        owner_scope={str(key): str(value) for key, value in owner_scope.items()},
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    payload = identity.to_dict()
    persisted = SupervisedChildIdentity.from_dict(payload)
    if persisted is None:
        raise RuntimeError("could not construct supervised child identity")
    _write_bytes_atomic(
        path,
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return persisted


def supervised_child_identity_liveness(
    identity: SupervisedChildIdentity,
) -> OwnerLiveness:
    """Evaluate an identity without treating a reused numeric PID as alive."""

    return owner_liveness(identity.process_birth)


def read_process_command_argv(pid: int) -> tuple[str, ...] | None:
    """Read exact argv from procfs, returning None when it cannot be proven."""

    try:
        raw = (Path("/proc") / str(int(pid)) / "cmdline").read_bytes()
    except (OSError, ValueError):
        return None
    if not raw:
        return None
    try:
        return tuple(
            part.decode("utf-8")
            for part in raw.split(b"\0")
            if part
        )
    except UnicodeError:
        return None


def terminate_direct_child_process(
    process: subprocess.Popen[Any],
    *,
    grace_seconds: float = 1.0,
) -> bool:
    """Reap a just-launched direct child without relying on procfs identity."""

    try:
        if process.poll() is not None:
            process.wait(timeout=0)
            return True
        process.terminate()
        try:
            process.wait(timeout=max(0.0, float(grace_seconds)))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=max(1.0, float(grace_seconds)))
        return process.poll() is not None
    except (OSError, ProcessLookupError, subprocess.TimeoutExpired):
        return False


def _prepare_marker_path(path: Path, *, remove_existing_file: bool) -> Optional[Path]:
    if path.is_symlink():
        path.unlink()
        return None
    if path.is_dir():
        backup_path = unique_backup_path(path, "directory-backup")
        path.rename(backup_path)
        return backup_path
    if remove_existing_file:
        path.unlink(missing_ok=True)
    return None


def launch_supervised_child(spec: SupervisedChildSpec) -> SupervisedChild:
    """Launch a supervisor-owned child process and write its marker files."""

    log_marker_mode = _supervised_child_log_marker_mode(spec)
    log_path = spec.resolve(spec.log_path)
    child_pid_path = spec.resolve(spec.child_pid_path)
    identity_path = _configured_child_identity_path(spec)
    owner_scope = _configured_child_owner_scope(spec)
    if (identity_path is None) != (owner_scope is None):
        raise RuntimeError(
            "supervised child identity path and owner scope must be configured together"
        )
    if identity_path is not None and not spec.start_new_session:
        raise RuntimeError(
            "identity-protected child requires a dedicated process session"
        )
    latest_log_path = spec.resolve(spec.latest_log_path) if spec.latest_log_path is not None else None
    if log_marker_mode == "regular-json":
        _regular_child_log_paths(spec)
        directory = _open_child_log_directory(log_path.parent, create=True)
        os.close(directory)
    else:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    child_pid_path.parent.mkdir(parents=True, exist_ok=True)
    _prepare_marker_path(log_path, remove_existing_file=False)
    _prepare_marker_path(child_pid_path, remove_existing_file=False)
    if identity_path is not None:
        identity_path.parent.mkdir(parents=True, exist_ok=True)
        if identity_path.exists() or identity_path.is_symlink():
            raise RuntimeError(
                "supervised child identity marker was not reconciled"
            )
    if log_marker_mode == "regular-json":
        _write_regular_child_log_marker(spec)
        # Watch the actual child output, never the regular JSON pointer's mtime.
        latest_log_path = log_path
    elif latest_log_path is not None:
        latest_log_path.parent.mkdir(parents=True, exist_ok=True)
        _prepare_marker_path(latest_log_path, remove_existing_file=True)
        latest_log_path.symlink_to(log_path.name)

    env = {key: str(value) for key, value in spec.env.items()}
    env.pop(SUPERVISED_CHILD_IDENTITY_PATH_ENV, None)
    env.pop(SUPERVISED_CHILD_OWNER_SCOPE_ENV, None)
    out_handle = (
        _open_regular_child_run_log(spec)
        if log_marker_mode == "regular-json" else log_path.open("ab")
    )
    handoff = None
    executable_fd = None
    process = None
    try:
        launch_fds = spec.pass_fds
        if spec.worker_credential_handoff:
            from ..runtime.process_security import (
                prepare_state_authority_child_handoff, STATE_AUTHORITY_PARENT_LOSS_TERMINATE,
                state_authority_pass_fds,
            )
            env = {**os.environ, **env}
            source_fds = state_authority_pass_fds(env)
            if len(source_fds) != 1:
                raise RuntimeError("managed worker requires a sealed broker bootstrap")
            handoff = prepare_state_authority_child_handoff(
                env, parent_loss_policy=STATE_AUTHORITY_PARENT_LOSS_TERMINATE,
                bind_execution_identity=True,
            )
            executable_fd = os.open(spec.command[0], os.O_RDONLY | os.O_CLOEXEC)
            launch_fds = tuple(fd for fd in launch_fds if fd not in source_fds) + handoff.pass_fds
        process = launch_process_child(
            spec.command,
            cwd=str(spec.repo_root),
            env=env,
            stdin=subprocess.DEVNULL if spec.stdin_devnull else None,
            stdout=out_handle,
            stderr=subprocess.STDOUT,
            start_new_session=spec.start_new_session,
            pass_fds=launch_fds,
            **({"replace_env": True} if spec.worker_credential_handoff else {}),
        )
        if handoff is not None:
            handoff.deliver(process, expected_executable_descriptor=executable_fd,
                            expected_argv=spec.command, timeout_seconds=45)
    except BaseException:
        if process is not None and process.poll() is None:
            terminate_direct_child_process(process, grace_seconds=1.0)
        raise
    finally:
        out_handle.close()
        if handoff is not None:
            handoff.close()
        if executable_fd is not None:
            os.close(executable_fd)
    persisted_identity: SupervisedChildIdentity | None = None
    if identity_path is not None and owner_scope is not None:
        try:
            persisted_identity = write_supervised_child_identity(
                identity_path,
                pid=int(process.pid),
                command=spec.command,
                owner_scope=owner_scope,
                require_direct_child=True,
            )
        except Exception:
            direct_child_stopped = terminate_direct_child_process(
                process,
                grace_seconds=1.0,
            )
            launched_birth = None
            if not direct_child_stopped:
                try:
                    launched_birth = read_process_birth(int(process.pid))
                except OSError:
                    launched_birth = None
            if (
                not direct_child_stopped
                and launched_birth is not None
                and launched_birth.parent_pid == os.getpid()
            ):
                terminate_pid_tree(
                    int(process.pid),
                    grace_seconds=1.0,
                    freeze_first=True,
                    require_gone=True,
                    owned_process_group_id=(
                        int(process.pid) if spec.start_new_session else None
                    ),
                    expected_root_start_time_ticks=(
                        launched_birth.start_time_ticks
                    ),
                )
            raise
    # The raw PID remains the compatibility/commit marker and is written only
    # after the PID-reuse-resistant identity record is durable.
    _write_bytes_atomic(child_pid_path, f"{process.pid}\n".encode("ascii"))
    return SupervisedChild(
        pid=int(process.pid),
        command=tuple(spec.command),
        log_path=log_path,
        child_pid_path=child_pid_path,
        latest_log_path=latest_log_path,
        started_at=datetime.now(timezone.utc).isoformat(),
        identity_path=identity_path,
        identity_record_id=(
            persisted_identity.record_id
            if persisted_identity is not None
            else ""
        ),
        identity_process_birth=(
            persisted_identity.process_birth
            if persisted_identity is not None
            else None
        ),
        owned_process_group_id=(
            int(process.pid) if persisted_identity is not None else None
        ),
    )


def adopt_or_launch_supervised_child(
    spec: SupervisedChildSpec,
    *,
    launch_lock_path: Path,
) -> SupervisedChild:
    """Atomically adopt or launch one child for a supervisor scope."""

    with serialized_lock_update(launch_lock_path):
        adopted = adopt_supervised_child(spec)
        if adopted is not None:
            return adopted
        return launch_supervised_child(spec)


def supervised_child_command_matches(command_line: str, command: Sequence[str]) -> bool:
    """Return whether a live process command line matches a supervisor child command."""

    if not command_line:
        return False
    required_fragments = [str(part) for part in command[1:] if str(part)]
    if not required_fragments:
        required_fragments = [str(part) for part in command if str(part)]
    return all(fragment in command_line for fragment in required_fragments)


def _supervised_child_identity_session_quiesced(
    identity: SupervisedChildIdentity,
) -> bool:
    """Prove the recorded leader and its dedicated kernel custody gone."""

    if supervised_child_identity_liveness(identity) is not OwnerLiveness.DEAD:
        return False
    from .core import _process_identity_snapshot

    census = _process_identity_snapshot()
    return bool(census.available and not any(
        state != "Z" and (group == identity.process_birth.pid
                          or session == identity.process_birth.pid)
        for state, _parent, group, session, _start in census.processes.values()
    ))


def _prior_boot_orphan(
    identity: SupervisedChildIdentity, identity_path: Path, child_pid_path: Path,
) -> bool:
    """Allow only a previous boot's unpaired, exact record to outlive an argv change."""
    from ..merge.worktree_lifecycle import _read_boot_id

    previous, current = identity.process_birth.boot_id, _read_boot_id()
    if previous == current:
        return False
    try:
        for value in (previous, current):
            boot = UUID(value)
            if not boot.int or str(boot) != value:
                return False
        marker = identity_path.lstat()
    except (OSError, ValueError):
        return False
    if (not stat.S_ISREG(marker.st_mode) or marker.st_nlink != 1
            or marker.st_uid != os.geteuid() or marker.st_mode & 0o022
            or identity.record_id != _supervised_child_content_identity(
                identity.to_dict(include_record_id=False))):
        return False
    try:
        child_pid_path.lstat()
    except FileNotFoundError:
        return not pid_alive(identity.process_birth.pid)
    except OSError:
        return False
    return False


def adopt_supervised_child(spec: SupervisedChildSpec) -> SupervisedChild | None:
    """Return a live matching child from the PID marker instead of launching a duplicate."""

    log_marker_mode = _supervised_child_log_marker_mode(spec)
    child_pid_path = spec.resolve(spec.child_pid_path)
    identity_path = _configured_child_identity_path(spec)
    owner_scope = _configured_child_owner_scope(spec)
    if (identity_path is None) != (owner_scope is None):
        raise RuntimeError(
            "supervised child identity path and owner scope must be configured together"
        )
    if identity_path is not None and not spec.start_new_session:
        raise RuntimeError(
            "identity-protected child requires a dedicated process session"
        )
    pid = read_pid_file(child_pid_path)
    adopted_regular_log: Path | None = None
    identity: SupervisedChildIdentity | None = None
    if identity_path is not None and owner_scope is not None and (
        not pid or not pid_alive(pid)
    ):
        identity_exists = identity_path.exists() or identity_path.is_symlink()
        if identity_exists:
            # Orphan recovery may rewrite PID/identity markers below. In the
            # opt-in mode, establish log provenance before those effects too.
            if log_marker_mode == "regular-json":
                adopted_regular_log = _read_regular_child_log_marker(spec)
            identity = load_supervised_child_identity(identity_path)
            if identity is None:
                raise RuntimeError(
                    "orphaned supervised child identity is invalid"
                )
            # An upgraded command may retire an old boot's orphan, never adopt
            # it. The normal dead-owner and whole-session checks still apply.
            if (dict(identity.owner_scope) != owner_scope
                    or (identity.command != tuple(spec.command)
                        and not _prior_boot_orphan(identity, identity_path, child_pid_path))):
                raise RuntimeError("orphaned supervised child ownership identity mismatch")
            liveness = supervised_child_identity_liveness(identity)
            if liveness is OwnerLiveness.UNKNOWN:
                raise RuntimeError(
                    "orphaned supervised child identity liveness is unknown"
                )
            if liveness is OwnerLiveness.DEAD:
                if not _supervised_child_identity_session_quiesced(identity):
                    raise RuntimeError("orphaned supervised child ownership session is not proven quiescent")
                for path in (child_pid_path, identity_path):
                    if not path.exists() and not path.is_symlink():
                        continue
                    backup = unique_backup_path(path, "stale-child-identity")
                    path.rename(backup)
                return None
            if (
                identity.command != tuple(spec.command)
                or dict(identity.owner_scope) != owner_scope
                or read_process_command_argv(identity.process_birth.pid)
                != identity.command
            ):
                raise RuntimeError(
                    "orphaned supervised child ownership identity mismatch"
                )
            _write_bytes_atomic(
                child_pid_path,
                f"{identity.process_birth.pid}\n".encode("ascii"),
            )
            pid = identity.process_birth.pid
    if not pid or not pid_alive(pid):
        return None
    def admitted_session_birth() -> ProcessBirthIdentity:
        try:
            birth = read_process_birth(int(pid))
            if (birth is None or owner_liveness(birth) is not OwnerLiveness.ALIVE
                    or os.getsid(int(pid)) != int(pid)
                    or os.getpgid(int(pid)) != int(pid)):
                raise RuntimeError("identity-protected child lacks its dedicated process session")
        except OSError as error:
            raise RuntimeError("identity-protected child dedicated process session is unproven") from error
        return birth

    admission_birth = admitted_session_birth() if identity_path is not None else None
    if identity_path is None and not supervised_child_command_matches(
        process_args(pid), spec.command
    ):
        return None
    # Resolve record provenance before identity migration or any duplicate launch.
    if log_marker_mode == "regular-json" and adopted_regular_log is None:
        adopted_regular_log = _read_regular_child_log_marker(spec)
    if identity_path is not None and owner_scope is not None:
        identity = load_supervised_child_identity(identity_path)
        process_argv = read_process_command_argv(int(pid))
        if process_argv != tuple(spec.command):
            raise RuntimeError("supervised child ownership identity mismatch")
        if identity is None:
            if identity_path.exists() or identity_path.is_symlink():
                raise RuntimeError("supervised child ownership identity mismatch")
            # A live legacy child is migratable only when it already matches
            # the exact desired command. A config-mismatched legacy PID is
            # rejected by the implementation supervisor before this point.
            if process_argv != tuple(spec.command):
                raise RuntimeError(
                    "legacy supervised child exact command is unproven"
                )
            current_birth = admitted_session_birth()
            if (current_birth.pid, current_birth.start_time_ticks, current_birth.boot_id) != (
                admission_birth.pid, admission_birth.start_time_ticks, admission_birth.boot_id
            ):
                raise RuntimeError("supervised child birth changed during admission")
            identity = write_supervised_child_identity(
                identity_path,
                pid=int(pid),
                command=spec.command,
                owner_scope=owner_scope,
                expected_process_birth=admission_birth,
            )
        if (
            identity.process_birth.pid != int(pid)
            or identity.command != tuple(spec.command)
            or dict(identity.owner_scope) != owner_scope
            or supervised_child_identity_liveness(identity)
            is not OwnerLiveness.ALIVE
        ):
            raise RuntimeError("supervised child ownership identity mismatch")
        if process_argv != identity.command:
            raise RuntimeError("supervised child command identity mismatch")
        current_birth = admitted_session_birth()
        if (current_birth.pid, current_birth.start_time_ticks, current_birth.boot_id) != (
            identity.process_birth.pid, identity.process_birth.start_time_ticks,
            identity.process_birth.boot_id,
        ):
            raise RuntimeError("supervised child birth changed during admission")
    latest_log_path = spec.resolve(spec.latest_log_path) if spec.latest_log_path is not None else None
    log_path = spec.resolve(spec.log_path)
    if log_marker_mode == "regular-json":
        log_path = adopted_regular_log
        latest_log_path = log_path
    elif latest_log_path is not None:
        try:
            # A supervisor restart creates a fresh run id, but an adopted
            # daemon continues writing the log selected by its original
            # supervisor. The stable latest-log marker preserves that
            # provenance across the supervisor-only restart.
            adopted_log_path = latest_log_path.resolve(strict=True)
            if adopted_log_path.is_file():
                log_path = adopted_log_path
        except (OSError, RuntimeError):
            pass
    log_path.parent.mkdir(parents=True, exist_ok=True)
    return SupervisedChild(
        pid=int(pid),
        command=tuple(spec.command),
        log_path=log_path,
        child_pid_path=child_pid_path,
        latest_log_path=latest_log_path,
        started_at=datetime.now(timezone.utc).isoformat(),
        identity_path=identity_path,
        identity_record_id=(identity.record_id if identity is not None else ""),
        identity_process_birth=(
            identity.process_birth if identity is not None else None
        ),
        owned_process_group_id=(int(pid) if identity is not None else None),
    )


def _supervised_child_identity_matches_handle(
    child: SupervisedChild,
    identity: SupervisedChildIdentity | None,
) -> bool:
    """Bind a durable child handle to the exact identity generation it adopted."""

    if identity is None:
        return False
    if (
        not child.identity_record_id
        or child.identity_process_birth is None
        or child.owned_process_group_id != int(child.pid)
    ):
        return False
    if child.identity_record_id and identity.record_id != child.identity_record_id:
        return False
    if (
        child.identity_process_birth is not None
        and identity.process_birth != child.identity_process_birth
    ):
        return False
    return bool(
        identity.process_birth.pid == int(child.pid)
        and identity.command == tuple(child.command)
    )


def clear_child_pid_file(child: SupervisedChild | SupervisedChildSpec, *, pid: Optional[int] = None) -> bool:
    """Remove a child pid file if it still refers to the expected child."""

    child_pid_path = child.child_pid_path
    identity_path = getattr(child, "identity_path", None)
    if isinstance(child, SupervisedChildSpec):
        child_pid_path = child.resolve(child.child_pid_path)
        identity_path = _configured_child_identity_path(child)
    expected = str(pid if pid is not None else getattr(child, "pid", "")).strip()
    identity_path = identity_path or supervised_child_identity_path(
        child_pid_path
    )
    identity = load_supervised_child_identity(identity_path)
    identity_required = (
        child.identity_path is not None if isinstance(child, SupervisedChild)
        else _configured_child_identity_path(child) is not None
    )
    if isinstance(child, SupervisedChild):
        if (
            (identity_required and identity is None)
            or (
                identity is not None
                and not _supervised_child_identity_matches_handle(
                    child,
                    identity,
                )
            )
        ):
            return False
    if identity_required and (
        identity is None
        or not _supervised_child_identity_session_quiesced(identity)
        or (isinstance(child, SupervisedChildSpec) and (
            identity.command != tuple(child.command)
            or dict(identity.owner_scope) != _configured_child_owner_scope(child)
        ))
    ):
        return False
    try:
        current = child_pid_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return False
    except (OSError, UnicodeDecodeError):
        if child_pid_path.is_dir() or child_pid_path.is_symlink():
            _prepare_marker_path(child_pid_path, remove_existing_file=False)
            return True
        return False
    if expected and current != expected:
        return False
    child_pid_path.unlink(missing_ok=True)
    if identity is not None and (
        not expected or str(identity.process_birth.pid) == expected
    ):
        identity_path.unlink(missing_ok=True)
    return True


def terminate_supervised_child(
    child: SupervisedChild,
    *,
    grace_seconds: float = 10.0,
    clear_pid_file: bool = True,
) -> bool:
    """Terminate a supervisor child process tree and optionally clear its pid file."""

    default_identity_path = supervised_child_identity_path(
        child.child_pid_path
    )
    identity_path = child.identity_path or default_identity_path
    identity_required = child.identity_path is not None
    identity_enabled = bool(
        identity_required
        or identity_path.exists()
        or identity_path.is_symlink()
    )
    identity = (
        load_supervised_child_identity(identity_path)
        if identity_enabled
        else None
    )
    if identity_enabled:
        if (
            not _supervised_child_identity_matches_handle(child, identity)
            or supervised_child_identity_liveness(identity)
            is not OwnerLiveness.ALIVE
            or read_process_command_argv(int(child.pid))
            != identity.command
        ):
            # A numeric PID can be recycled between supervisor observations.
            # Preserve both markers when exact ownership cannot be proven.
            return False
    stopped = terminate_pid_tree(
        child.pid,
        grace_seconds=grace_seconds,
        freeze_first=identity_enabled,
        require_gone=identity_enabled,
        owned_process_group_id=(
            child.owned_process_group_id if identity_enabled else None
        ),
        expected_root_start_time_ticks=(
            identity.process_birth.start_time_ticks
            if identity is not None
            else None
        ),
    )
    may_clear_identity_markers = bool(
        not identity_enabled
        or stopped
        or (
            identity is not None
            and supervised_child_identity_liveness(identity)
            is OwnerLiveness.DEAD
        )
    )
    if clear_pid_file and may_clear_identity_markers:
        clear_child_pid_file(child)
    return stopped


def wait_for_child_exit(child: SupervisedChild, *, poll_interval_seconds: float = 0.2) -> int:
    """Wait for a child process id to disappear and return a process-style code."""

    while True:
        try:
            waited_pid, status = os.waitpid(child.pid, os.WNOHANG)
        except ChildProcessError:
            identity = (
                load_supervised_child_identity(child.identity_path)
                if child.identity_path is not None
                else None
            )
            if child.identity_path is not None:
                if not _supervised_child_identity_matches_handle(
                    child,
                    identity,
                ):
                    raise RuntimeError(
                        "supervised child exit identity does not match its handle"
                    )
                liveness = supervised_child_identity_liveness(identity)
                if liveness is OwnerLiveness.DEAD:
                    return 0
                if liveness is OwnerLiveness.UNKNOWN:
                    raise RuntimeError(
                        "supervised child exit liveness is unknown"
                    )
            elif not pid_alive(child.pid):
                return 0
            time.sleep(max(0.01, float(poll_interval_seconds)))
            continue
        if waited_pid == child.pid:
            if os.WIFEXITED(status):
                return os.WEXITSTATUS(status)
            if os.WIFSIGNALED(status):
                return 128 + os.WTERMSIG(status)
            return status
        time.sleep(max(0.01, float(poll_interval_seconds)))


def current_python_executable_command(module: str, args: Sequence[str] = ()) -> tuple[str, ...]:
    """Build a ``sys.executable -m`` command for in-package supervisors."""

    return build_python_module_command(
        module,
        args,
        python_executable=sys.executable,
        unbuffered=True,
    )
