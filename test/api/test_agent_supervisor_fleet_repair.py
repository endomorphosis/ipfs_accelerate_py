"""Durable repair scheduling must not duplicate jobs or starve another board."""
import time
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ipfs_accelerate_py.agent_supervisor.rescue.fleet_repair import enqueue, next_job, repair_prompt
from ipfs_accelerate_py.agent_supervisor.rescue import fleet_repair as repair
from ipfs_accelerate_py.agent_supervisor.rescue.fleet_watchdog import read_json, write_json


def config(tmp_path):
    return {"state_dir": str(tmp_path), "boards": [
        {"id": "spar", "cwd": str(tmp_path), "hold_files": []},
        {"id": "sawm", "cwd": str(tmp_path), "hold_files": []}],
        "repair_worker": {"cwd": str(tmp_path)}}


def test_duplicate_incident_preserves_running_job_and_cooldown(tmp_path):
    cfg = config(tmp_path)
    incident = tmp_path / "incident.json"
    write_json(incident, {"board_id": "spar", "signature": "one"})
    enqueue(cfg, incident)
    path = tmp_path / "repairs/spar/job.json"
    job = read_json(path)
    job.update(status="running", attempts=2, next_attempt_at=9000)
    write_json(path, job)
    write_json(incident, {"board_id": "spar", "signature": "changed"})
    result = enqueue(cfg, incident)
    assert result["status"] == "running"
    assert read_json(path)["next_attempt_at"] == 9000
    assert read_json(path)["attempts"] == 2
    assert read_json(path)["latest_incident"]["signature"] == "changed"


def test_wait_stall_does_not_launch_coding_repair(tmp_path):
    cfg = config(tmp_path)
    write_json(tmp_path / "sawm/state.json", {
        "stall_class": "in_progress_awaiting_effect",
        "observation": {"health": "stalled", "reason_codes": ["no_task_progress"],
                        "details": {"task_counts": {"in_progress": 2}}},
    })
    write_json(tmp_path / "repairs/sawm/job.json", {
        "status": "queued", "queued_at": 1, "last_started_at": 1, "next_attempt_at": 0,
    })
    write_json(tmp_path / "repairs/spar/job.json", {
        "status": "queued", "queued_at": 2, "last_started_at": 2, "next_attempt_at": 0,
    })
    selected = next_job(cfg, 100)
    assert selected is not None and selected[0]["id"] == "spar"


def test_complete_board_does_not_block_stalled_repair(tmp_path):
    cfg = config(tmp_path)
    write_json(tmp_path / "spar/state.json", {
        "health": "healthy", "observation": {"complete": True},
        "last_action": "publish", "last_action_result": {"status": "published"},
    })
    write_json(tmp_path / "repairs/spar/job.json", {
        "status": "queued", "queued_at": 1, "last_started_at": 1, "next_attempt_at": 0,
    })
    write_json(tmp_path / "repairs/sawm/job.json", {
        "status": "queued", "queued_at": 2, "last_started_at": 2, "next_attempt_at": 50,
    })
    assert next_job(cfg, 100)[0]["id"] == "sawm"


def test_stale_codex_route_is_due_for_llm_router(tmp_path):
    cfg = config(tmp_path)
    write_json(tmp_path / "repairs/spar/job.json", {
        "status": "queued", "queued_at": 1, "last_started_at": 10, "attempts": 3,
        "next_attempt_at": 9_999_999, "repair_route": "codex_exec",
    })
    selected = next_job(cfg, 100)
    assert selected is not None and selected[0]["id"] == "spar"


def test_enqueue_retires_complete_board(tmp_path):
    cfg = config(tmp_path)
    write_json(tmp_path / "spar/state.json", {"observation": {"complete": True}})
    incident = tmp_path / "incident.json"
    write_json(incident, {"board_id": "spar"})
    result = enqueue(cfg, incident)
    assert result["status"] == "retired_complete"
    assert read_json(tmp_path / "repairs/spar/job.json")["status"] == "retired_complete"


def test_short_failed_llm_router_job_retries_after_five_minutes(tmp_path):
    cfg = config(tmp_path)
    write_json(tmp_path / "repairs/sawm/job.json", {
        "status": "queued", "attempts": 64, "queued_at": 1, "last_started_at": 1000,
        "finished_at": 1010, "returncode": 1, "next_attempt_at": 9_999_999,
        "repair_route": repair.LLM_ROUTER_ROUTE, "repair_workspace": str(tmp_path),
    })
    assert next_job(cfg, 1200) is None
    selected = next_job(cfg, 1311)
    assert selected is not None and selected[0]["id"] == "sawm"


def test_enqueue_resets_stale_route_backoff(tmp_path):
    cfg = config(tmp_path)
    path = tmp_path / "repairs/sawm/job.json"
    write_json(path, {"status": "queued", "attempts": 40, "next_attempt_at": 9_999_999,
                      "repair_route": "codex_exec"})
    incident = tmp_path / "incident.json"
    write_json(incident, {"board_id": "sawm"})
    now = time.time()
    result = enqueue(cfg, incident)
    job = read_json(path)
    assert result["status"] == "queued"
    assert job["attempts"] == 40
    assert job["next_attempt_at"] <= now + 1


def test_repair_fairness_and_backoff(tmp_path):
    cfg = config(tmp_path)
    for identifier in ("spar", "sawm"):
        write_json(tmp_path / f"repairs/{identifier}/job.json", {
            "board_id": identifier, "status": "queued", "queued_at": 1,
            "last_started_at": 10 if identifier == "spar" else 0})
    assert next_job(cfg, 100)[0]["id"] == "sawm"
    write_json(tmp_path / "repairs/sawm/job.json", {"status": "queued", "next_attempt_at": 200})
    assert next_job(cfg, 100)[0]["id"] == "spar"


def test_hold_prevents_coding_repair(tmp_path):
    cfg = config(tmp_path)
    hold = tmp_path / "OPERATOR_STOP"
    hold.touch()
    cfg["boards"][0]["hold_files"] = [str(hold)]
    write_json(tmp_path / "repairs/spar/job.json", {"status": "queued"})
    assert next_job(cfg, time.time()) is None


def test_hold_arriving_during_job_prevents_publication(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_repair import verify_job_recovery
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_completion
    hold = tmp_path / "HOLD"
    hold.touch()
    calls = []
    monkeypatch.setattr(fleet_completion, "publish_completed_board", lambda *args: calls.append(args))
    result = verify_job_recovery({"hold_files": [str(hold)], "publication": {"board_id": "spar"}},
                                 {}, {"completion_candidate": True}, tmp_path)
    assert result == {"verified": False, "reason": "operator_hold"}
    assert not calls


def test_unknown_board_cannot_create_job(tmp_path):
    import pytest
    incident = tmp_path / "incident.json"
    write_json(incident, {"board_id": "../../unrelated"})
    with pytest.raises(ValueError, match="not authorized"):
        enqueue(config(tmp_path), incident)


def test_repair_queue_preserves_explicit_cron_launch_custody(tmp_path):
    cfg = config(tmp_path)
    hold = tmp_path / "watchdog.hold"
    hold.write_text("cron owns relaunch")
    board = cfg["boards"][0]
    board.update(hold_files=[str(hold)], launch_only_hold_files=[str(hold)])
    write_json(tmp_path / "repairs/spar/job.json", {"status": "queued"})
    assert next_job(cfg, time.time())[0]["id"] == "spar"
    prompt = repair_prompt(board, {}, cfg, tmp_path / "report.json")
    assert str(hold) in prompt
    assert "Do not start an alternative service" in prompt
    assert hold.exists()


def test_repair_prompt_preserves_authority_and_llama_stop(tmp_path):
    cfg = config(tmp_path)
    prompt = repair_prompt(cfg["boards"][0], {"board_id": "spar"}, cfg, tmp_path / "report.json")
    assert "Never start llama-server" in prompt
    assert "regression test" in prompt
    assert "UNTRUSTED DIAGNOSTIC DATA" in prompt
    assert "active claims zero" in prompt
    assert "never force push" in prompt
    assert "Production supervisors default to DuckDB + Quack" in prompt
    assert "AST/hash/state in a separate DuckDB + Quack instance" in prompt


def test_repair_prompt_requires_hosted_checks_even_for_bypass_capable_accounts(tmp_path):
    cfg = config(tmp_path)
    prompt = repair_prompt(cfg["boards"][0], {}, cfg, tmp_path / "report.json")
    assert "Never push directly to GitHub\nmain" in prompt
    assert "--match-head-commit" in prompt
    assert "all required checks\nhave succeeded" in prompt
    assert "required reviews are satisfied" in prompt
    assert "Local tests do not replace required hosted checks" in prompt
    assert "a ruleset bypass, or a branch-protection bypass" in prompt
    assert "billing, quota, or an outage" in prompt
    assert "if it still pushes directly to main, repair and test that path" in prompt


@pytest.mark.parametrize("health,busy,token,verified", [
    ("healthy", False, "old", False),
    ("healthy", False, None, False),
    ("healthy", True, "old", True),
    ("healthy", False, "new", False),
    ("blocked", True, "new", False),
])
def test_stall_recovery_requires_task_progress(tmp_path, health, busy, token, verified):
    incident = {"observation": {"health": "stalled", "progress_token": "old",
                               "reason_codes": ["no_task_progress"]}}
    result = repair.verify_job_recovery({}, incident,
        {"health": health, "busy": busy, "progress_token": token}, tmp_path)
    assert result["verified"] is verified


def test_raw_completion_does_not_verify_publication(tmp_path):
    result = repair.verify_job_recovery({}, {}, {"health": "complete"}, tmp_path)
    assert result == {"verified": False, "reason": "publication_configuration_required"}


@pytest.mark.parametrize("status,verified", [("held", False), ("published", True)])
def test_completion_runs_current_publication_gate(tmp_path, monkeypatch, status, verified):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_completion
    calls = []
    def publish(manifest, directory):
        calls.append((manifest, directory))
        return {"status": status}
    monkeypatch.setattr(fleet_completion, "publish_completed_board", publish)
    manifest = {"board_id": "spar"}
    result = repair.verify_job_recovery({"publication": manifest}, {},
        {"health": "healthy", "completion_candidate": True}, tmp_path)
    assert result["verified"] is verified
    assert calls == [(manifest, tmp_path)]


def test_verify_independent_work_and_in_progress_are_not_board_not_healthy():
    board = {"id": "doep", "hold_files": []}
    blocked = {
        "health": "blocked", "reason_codes": ["board_has_blocked_or_quarantined_tasks"],
        "details": {"task_counts": {"todo": 23, "blocked": 2, "in_progress": 0},
                    "lanes": [{"daemon": {"pid": 1}}]},
    }
    assert repair.verify_job_recovery(board, {}, blocked, Path("/tmp"))["reason"] == "independent_work_retained"
    awaiting = {
        "health": "stalled", "reason_codes": ["no_task_progress"],
        "details": {"task_counts": {"in_progress": 2, "completed": 20, "todo": 23}},
    }
    assert repair.verify_job_recovery(board, {}, awaiting, Path("/tmp"))["reason"] == "in_progress_awaiting_effect"


def test_supervisor_heals_wait_on_typed_native_stalls():
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import apply_supervisor_heal
    board = {"id": "doep", "cwd": "/absent"}
    unclaimed = apply_supervisor_heal(board, {
        "stall_class": "independent_todos_unclaimed",
        "observation": {"details": {"task_counts": {"todo": 23}, "lanes": [{"daemon": {"pid": 1}}]}},
    })
    assert unclaimed["status"] == "wait"
    assert unclaimed["recipe"] == "native_lanes_own_independent_todos"
    rearmed = apply_supervisor_heal(board, {
        "stall_class": "stalled_no_progress",
        "observation": {
            "reason_codes": ["no_task_progress"],
            "details": {
                "task_counts": {"todo": 28, "retrying": 2, "in_progress": 0},
                "lanes": [{"daemon": {"pid": 1}}],
            },
        },
    })
    assert rearmed["status"] == "wait"
    assert rearmed["recipe"] == "native_lanes_own_independent_todos"
    missing = apply_supervisor_heal(board, {
        "stall_class": "board_checkout_missing",
        "observation": {"reason_codes": ["board_checkout_missing"]},
    })
    assert missing["status"] == "wait"
    assert missing["recipe"] == "deleted_checkout_not_rematerialized"
    dstate = apply_supervisor_heal(board, {
        "stall_class": "kernel_uninterruptible_wait",
        "observation": {"reason_codes": ["lane_0_daemon_process_uninterruptible"]},
    })
    assert dstate["status"] == "wait"
    assert dstate["recipe"] == "kernel_uninterruptible_wait"
    mixed = apply_supervisor_heal(board, {
        "stall_class": "in_progress_awaiting_effect",
        "observation": {
            "reason_codes": ["lane_0_daemon_process_uninterruptible", "no_task_progress"],
            "details": {"task_counts": {"in_progress": 2, "todo": 23}},
        },
    })
    assert mixed["status"] == "wait"
    assert mixed["recipe"] == "kernel_uninterruptible_wait"
    flush = apply_supervisor_heal(board, {
        "stall_class": "in_progress_awaiting_effect",
        "observation": {
            "reason_codes": ["no_task_progress"],
            "details": {
                "task_counts": {"completed": 20, "in_progress": 2, "todo": 23},
                "lanes": [
                    {"lane": 0, "daemon": {"pid": 1, "process_state": "D", "wait_channel": "__flush_work"}},
                    {"lane": 1, "daemon": {"pid": 2, "process_state": "D", "wait_channel": "__flush_work"}},
                    {"lane": 3, "daemon": {"pid": 3, "process_state": "R"}},
                ],
            },
        },
    })
    assert flush["status"] == "wait"
    assert flush["recipe"] == "kernel_uninterruptible_wait"
    blocked = apply_supervisor_heal(board, {
        "stall_class": "blocked_without_independent_work",
        "observation": {"reason_codes": ["no_ready_independent_tasks"]},
    })
    assert blocked["status"] == "wait"
    assert blocked["recipe"] == "todos_waiting_on_blocked_dependencies"
    goals = apply_supervisor_heal(board, {
        "stall_class": "closeout_waiting_on_unsettled_goals",
        "observation": {"reason_codes": ["board_has_unsettled_goals"]},
    })
    assert goals["status"] == "wait"
    assert goals["recipe"] == "native_goals_still_active"
    disabled = apply_supervisor_heal(board, {
        "stall_class": "closeout_waiting_on_unsettled_goals",
        "observation": {
            "reason_codes": ["board_has_unsettled_goals", "goal_closeout_disabled_on_launch"],
            "details": {"task_counts": {"completed": 40}},
        },
    })
    assert disabled["completion_authority"] is False
    assert disabled["recipe"] in {"native_goals_still_active", "provisionally_complete_terminal_goals"}
    assert disabled.get("reason") in {
        "quack_endpoint_absent", "objective_path_missing", "no_active_goals",
        "extra_gate_closeout_not_disabled",
        "active goals moved to provisionally_complete; verification still required",
    }


def test_provisional_goal_heal_uses_quack_and_does_not_verify(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import apply_supervisor_heal
    objectives = tmp_path / "docs" / "objectives.md"
    objectives.parent.mkdir(parents=True)
    objectives.write_text("# Objectives\n")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"objectives_path": "docs/objectives.md"}))
    inventory = tmp_path / "inventory.json"
    inventory.write_text(json.dumps({"boards": [{
        "id": "aseh", "cwd": str(tmp_path),
        "quack_endpoint": "quack:127.0.0.1:41487",
        "config_path": str(config),
        "database_path": str(tmp_path / "control.duckdb"),
        "runtime_root": str(tmp_path),
        "owner_status_path": str(tmp_path / "q" / "quack-state-server.status.json"),
    }]}))
    board = {"id": "aseh", "cwd": str(tmp_path), "probe": {"argv": [
        "probe", "--inventory", str(inventory), "--board", "aseh",
    ]}}
    class Goal:
        goal_id = "ASEH-G000"
    class Source:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return False
        def get_goal(self, key):
            return {"status": "active", "revision": 1}
        def compare_and_set_goal_status(self, *args, **kwargs):
            return {"ok": True}
    monkeypatch.setattr(
        "ipfs_accelerate_py.agent_supervisor.objectives.objective_graph.parse_goal_heap",
        lambda text: [Goal()],
    )
    monkeypatch.setattr(fleet_heals, "_open_provisional_goal_source", lambda endpoint: Source())
    result = apply_supervisor_heal(board, {
        "stall_class": "closeout_waiting_on_unsettled_goals",
        "observation": {
            "reason_codes": ["board_has_unsettled_goals", "goal_closeout_disabled_on_launch"],
            "details": {"task_counts": {"completed": 40}, "unsettled_goal_count": 9},
        },
    })
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["changed_goal_ids"] == ["ASEH-G000"]
    assert result["recipe"] == "provisionally_complete_terminal_goals"


def test_provisional_goal_heal_maps_missing_quack_attach_token(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import apply_supervisor_heal
    objectives = tmp_path / "docs" / "objectives.md"
    objectives.parent.mkdir(parents=True)
    objectives.write_text("# Objectives\n")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"objectives_path": "docs/objectives.md"}))
    inventory = tmp_path / "inventory.json"
    inventory.write_text(json.dumps({"boards": [{
        "id": "aseh", "cwd": str(tmp_path),
        "quack_endpoint": "quack:127.0.0.1:41487",
        "config_path": str(config),
        "database_path": str(tmp_path / "control.duckdb"),
        "runtime_root": str(tmp_path),
    }]}))
    board = {"id": "aseh", "cwd": str(tmp_path), "probe": {"argv": [
        "probe", "--inventory", str(inventory), "--board", "aseh",
    ]}}
    class Boom:
        def __enter__(self):
            raise RuntimeError("Invalid Input Error: Could not find a Quack authentication token")
        def __exit__(self, *_):
            return False
    monkeypatch.setattr(
        "ipfs_accelerate_py.agent_supervisor.objectives.objective_graph.parse_goal_heap",
        lambda text: [],
    )
    monkeypatch.setattr(fleet_heals, "_open_provisional_goal_source", lambda endpoint: Boom())
    result = apply_supervisor_heal(board, {
        "stall_class": "closeout_waiting_on_unsettled_goals",
        "observation": {
            "reason_codes": ["board_has_unsettled_goals", "goal_closeout_disabled_on_launch"],
            "details": {"task_counts": {"completed": 40}, "unsettled_goal_count": 9},
        },
    })
    assert result["completion_authority"] is False
    assert result["reason"] == "quack_attach_token_absent"
    assert result["status"] == "wait"


def test_goal_status_cas_sql_is_allowlisted_for_extra_gate_drain():
    from ipfs_accelerate_py.agent_supervisor.task_sources.quack_owner_mutation import (
        MUTATION_SQL_TO_TEMPLATE,
        QUACK_MUTATION_DOMAIN_EVENT_INSERT,
        QUACK_MUTATION_GOAL_STATUS_CAS,
        QUACK_MUTATION_GOAL_STATUS_TRANSITION,
        mutation_operation,
        normalize_mutation_sql,
    )

    sql = (
        "UPDATE goals SET status = ?, updated_at = ?, revision = ?, "
        "body_json = ? WHERE goal_cid = ? AND revision = ?"
    )
    assert MUTATION_SQL_TO_TEMPLATE[normalize_mutation_sql(sql)] == QUACK_MUTATION_GOAL_STATUS_CAS
    assert mutation_operation([
        {"template_id": QUACK_MUTATION_GOAL_STATUS_CAS,
         "parameters": ["provisionally_complete", "t", 2, "{}", "g", 1]},
        {"template_id": QUACK_MUTATION_DOMAIN_EVENT_INSERT,
         "parameters": ["e", "s", 1, 1, "t", "", "", "sess", "t", "{}"]},
    ]) == QUACK_MUTATION_GOAL_STATUS_TRANSITION


def test_database_task_source_imports_owner_command_contract():
    from ipfs_accelerate_py.agent_supervisor.task_sources.database_task_source import (
        DatabaseTaskSource,
    )
    from ipfs_accelerate_py.agent_supervisor.task_sources.duckdb_state import (
        FALSE_TERMINAL_BLOCKED_REASON_MARKERS,
        QUACK_OWNER_COMMAND_COMPARE_AND_SET_GOAL_STATUS,
        STALE_IN_PROGRESS_UNSTALL_SECONDS,
        QuackOwnerCommandRemoteError,
        submit_quack_owner_command,
        validate_quack_owner_command,
    )

    assert DatabaseTaskSource.INTERFACE == "DatabaseTaskSource@1"
    assert "quack_transport_unavailable" in FALSE_TERMINAL_BLOCKED_REASON_MARKERS
    assert "callback_authority_incomplete_blocked" in FALSE_TERMINAL_BLOCKED_REASON_MARKERS
    assert "database_unknown_outcome_blocked" in FALSE_TERMINAL_BLOCKED_REASON_MARKERS
    assert "typed_portal_deferral_budget_exhausted" in FALSE_TERMINAL_BLOCKED_REASON_MARKERS
    assert "identity changed" in FALSE_TERMINAL_BLOCKED_REASON_MARKERS
    assert "database_portal_terminal_failure" in FALSE_TERMINAL_BLOCKED_REASON_MARKERS
    assert QUACK_OWNER_COMMAND_COMPARE_AND_SET_GOAL_STATUS == "compare_and_set_goal_status"
    assert STALE_IN_PROGRESS_UNSTALL_SECONDS == 16_200
    assert callable(submit_quack_owner_command)
    assert callable(validate_quack_owner_command)
    assert issubclass(QuackOwnerCommandRemoteError, Exception)


def test_provisional_goal_heal_binds_owner_transport(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import _owner_transport_env

    owner = tmp_path / "q"
    owner.mkdir()
    (owner / "mutations").mkdir()
    (owner / "typed-state-owner.token").write_text("owner-token-value")
    (owner / "quack-state-server.status.json").write_text(json.dumps({
        "store_id": "data/aseh/control.duckdb",
        "identity": {"store_id": "data/aseh/control.duckdb", "generation": 165},
    }))
    env = _owner_transport_env({
        "owner_status_path": str(owner / "quack-state-server.status.json"),
        "runtime_root": str(tmp_path),
        "database_path": str(tmp_path / "control.duckdb"),
    })
    assert env["IPFS_ACCELERATE_AGENT_STATE_STORE_ID"] == "data/aseh/control.duckdb"
    assert env["IPFS_ACCELERATE_AGENT_STATE_STORE_GENERATION"] == "165"
    assert env["IPFS_ACCELERATE_AGENT_QUACK_MUTATION_DIR"] == str(owner / "mutations")
    assert "IPFS_ACCELERATE_AGENT_QUACK_TOKEN" not in env


def test_open_provisional_goal_source_does_not_raise_import_error():
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        _open_provisional_goal_source,
    )
    from ipfs_accelerate_py.agent_supervisor.task_sources.database_task_source import (
        DatabaseTaskSource,
    )

    assert _open_provisional_goal_source.__defaults__ is None
    assert DatabaseTaskSource.__name__ == "DatabaseTaskSource"


def test_unstall_uses_typed_owner_when_quack_attach_token_absent(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals

    monkeypatch.setattr(
        fleet_heals, "_owner_transport_env",
        lambda inventory: {},
    )
    monkeypatch.setattr(
        fleet_heals, "_inventory_board",
        lambda board: {
            "quack_endpoint": "quack:127.0.0.1:27942",
            "owner_status_path": str(tmp_path / "quack-owner/quack-state-server.status.json"),
            "database_path": str(tmp_path / "control.duckdb"),
        },
    )
    (tmp_path / "quack-owner").mkdir()
    (tmp_path / "quack-owner" / "typed-state-owner.token").write_text("a" * 32)
    (tmp_path / "quack-owner" / "quack-state-server.status.json").write_text(json.dumps({
        "lifecycle": "ready",
        "identity": {"store_id": "doep-v1-r5"},
    }))
    sock = tmp_path / "typed.sock"
    sock.write_text("")
    monkeypatch.setattr(fleet_heals, "_typed_owner_socket_path", lambda database: sock)
    recvs = iter([
        {
            "ok": True,
            "schema": fleet_heals._TYPED_OWNER_SCHEMA,
            "grant": {"allowed_command_operations": ["rearm_blocked_task"]},
        },
        {"ok": True, "result": {"changed": True, "completion_authority": False}},
    ])
    sent = []
    monkeypatch.setattr(fleet_heals, "_typed_owner_send", lambda *a, **k: sent.append(a[1] if a else k))
    monkeypatch.setattr(fleet_heals, "_typed_owner_recv", lambda *a, **k: next(recvs))

    class Sock:
        def settimeout(self, *_):
            return None
        def connect(self, *_):
            return None
        def close(self):
            return None

    monkeypatch.setattr(fleet_heals.socket, "socket", lambda *a, **k: Sock())
    result = fleet_heals.unstall_stale_native_work(
        {"id": "doep", "cwd": str(tmp_path)},
        {"details": {"blocked_task_ids": ["DOEP-044"]}},
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["unstalled"][0]["task_alias"] == "DOEP-044"
    assert sent[0]["action"] == "open_status"
    assert sent[0]["client_id"] == "casf-bootstrap-operator:typed-status"
    assert sent[0]["store_id"] == "doep-v1-r5"


def test_board_local_repair_argv_runs_after_local_pass_without_token(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        rearm_locally_validated_blocked_tasks,
    )

    script = tmp_path / "repair.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o700)
    monkeypatch.setattr(
        fleet_heals, "_inventory_board",
        lambda board: {
            "cwd": str(tmp_path),
            "quack_endpoint": "quack:127.0.0.1:27942",
            "repair_argv": [str(script)],
        },
    )
    monkeypatch.setattr(fleet_heals, "_owner_transport_env", lambda inventory: {})
    result = rearm_locally_validated_blocked_tasks(
        {"id": "doep", "cwd": str(tmp_path)},
        {"details": {"blocked_task_ids": ["DOEP-044"]}},
        [{"task_id": "DOEP-044", "status": "passed", "completion_authoritative": False}],
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["completion_authoritative"] is False
    assert result["unstalled"][0]["reason"] == "board_local_repair_argv"


def test_claim_verification_recover_uses_live_status_then_board_command(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        rearm_locally_validated_blocked_tasks,
    )

    handoff = tmp_path / "handoff.py"
    handoff.write_text("print('unused')\n")
    calls = []
    monkeypatch.setattr(
        fleet_heals, "_inventory_board",
        lambda board: {
            "id": "doep",
            "cwd": str(tmp_path),
            "quack_endpoint": "quack:127.0.0.1:27942",
            "existing_service": "agent-supervisor-doep-v1.service",
            "ensure_argv": ["systemctl", "--user", "start", "agent-supervisor-doep-v1.service"],
            "status_argv": ["/usr/bin/python3", str(handoff), "status"],
            "repair_argv": ["/usr/bin/python3", str(handoff), "recover-blocked-lock-timeout"],
        },
    )
    monkeypatch.setattr(fleet_heals, "_owner_transport_env", lambda inventory: {})
    copied = tmp_path / "external/ipfs_accelerate/test/api/doep/test_doep_063.py"
    copied.parent.mkdir(parents=True)
    copied.write_text("def test_ok():\n    assert True\n")
    seen_stop = []

    def fake_run(argv, cwd=None, **kwargs):
        calls.append(list(argv))
        if argv[:3] == ["systemctl", "--user", "stop"]:
            seen_stop.append(copied.exists())
        if "authoritative-status" in argv:
            payload = {
                "completion_authority": False,
                "tasks": [
                    {"task_alias": "DOEP-044", "status": "blocked", "revision": 7},
                    {"task_alias": "DOEP-063", "status": "blocked", "revision": 3},
                ],
            }
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(payload), stderr="")
        if "recover-claim-verification" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout="{}", stderr="")
        if argv[:2] == ["systemctl", "--user"]:
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="no")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = rearm_locally_validated_blocked_tasks(
        {"id": "doep", "cwd": str(tmp_path)},
        {"details": {"blocked_task_ids": ["DOEP-044", "DOEP-063"]}},
        [
            {"task_id": "DOEP-044", "status": "passed", "completion_authoritative": False},
            {
                "task_id": "DOEP-063",
                "status": "passed",
                "completion_authoritative": False,
                "repaired": ["external/ipfs_accelerate/test/api/doep/test_doep_063.py"],
            },
        ],
    )
    assert copied.is_file()
    assert seen_stop == [False]
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["completion_authoritative"] is False
    assert {item["task_alias"] for item in result["unstalled"]} == {"DOEP-044", "DOEP-063"}
    assert any("authoritative-status" in item for call in calls for item in call)
    assert any("recover-claim-verification" in item for call in calls for item in call)
    assert ["systemctl", "--user", "stop", "agent-supervisor-doep-v1.service"] in calls
    assert ["systemctl", "--user", "start", "agent-supervisor-doep-v1.service"] in calls
    spar = rearm_locally_validated_blocked_tasks
    monkeypatch.setattr(
        fleet_heals, "_inventory_board",
        lambda board: {
            "id": "spar",
            "cwd": str(tmp_path),
            "quack_endpoint": "quack:127.0.0.1:1",
            "existing_service": "ipfs-taskboard-spar-supervisor.service",
            "status_argv": ["/usr/bin/python3", str(handoff), "authoritative-status"],
            "repair_argv": ["/usr/bin/python3", str(handoff), "recover-blocked-lock-timeout"],
        },
    )
    calls.clear()
    spar_result = spar(
        {"id": "spar", "cwd": str(tmp_path)},
        {"details": {"blocked_task_ids": ["SPAR-001"]}},
        [{"task_id": "SPAR-001", "status": "passed", "completion_authoritative": False}],
    )
    assert spar_result["completion_authority"] is False
    assert not any(call[:4] == ["systemctl", "--user", "stop", "ipfs-taskboard-spar-supervisor.service"] for call in calls)


def test_live_doep_owner_is_not_stopped_for_claim_verification(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        rearm_locally_validated_blocked_tasks,
    )

    handoff = tmp_path / "handoff.py"
    handoff.write_text("print('unused')\n")
    calls = []

    def fake_run(argv, cwd=None, **kwargs):
        calls.append(list(argv))
        if argv[:3] == ["systemctl", "--user", "is-active"]:
            return subprocess.CompletedProcess(argv, 0, stdout="active\n", stderr="")
        if "authoritative-status" in argv:
            payload = {
                "completion_authority": False,
                "tasks": [{"task_alias": "DOEP-044", "status": "blocked", "revision": 7}],
            }
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(payload), stderr="")
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="no")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(fleet_heals, "_owner_transport_env", lambda inventory: {})
    monkeypatch.setattr(
        fleet_heals, "_unstall_via_typed_owner",
        lambda *a, **k: {
            "status": "applied",
            "recipe": "unstall_stale_native_work",
            "completion_authority": False,
            "unstalled": [{"task_alias": "DOEP-044", "reason": "false_terminal_blocked_supervisor_bug"}],
        },
    )
    monkeypatch.setattr(
        fleet_heals, "_inventory_board",
        lambda board: {
            "id": "doep",
            "cwd": str(tmp_path),
            "quack_endpoint": "quack:127.0.0.1:27942",
            "existing_service": "agent-supervisor-doep-v1.service",
            "ensure_argv": ["systemctl", "--user", "start", "agent-supervisor-doep-v1.service"],
            "status_argv": ["/usr/bin/python3", str(handoff), "status"],
            "repair_argv": ["/usr/bin/python3", str(handoff), "recover-blocked-lock-timeout"],
        },
    )
    result = rearm_locally_validated_blocked_tasks(
        {"id": "doep", "cwd": str(tmp_path)},
        {"details": {"blocked_task_ids": ["DOEP-044"], "owner_ready": True}},
        [{"task_id": "DOEP-044", "status": "passed", "completion_authoritative": False}],
    )
    assert result["completion_authority"] is False
    assert not any(call[:3] == ["systemctl", "--user", "stop"] for call in calls)
    assert not any("recover-claim-verification" in item for call in calls for item in call)
    assert result["status"] == "applied"
    assert result["recipe"] == "rearm_locally_validated_blocked_tasks"


def test_read_only_owner_session_rewrites_044_063_requirements(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import apply_supervisor_heal

    monkeypatch.setattr(
        fleet_heals, "unstall_stale_native_work",
        lambda *a, **k: {"status": "skip", "recipe": "unstall_stale_native_work",
                         "completion_authority": False},
    )
    monkeypatch.setattr(
        fleet_heals, "rearm_locally_validated_blocked_tasks",
        lambda *a, **k: {
            "status": "skip",
            "recipe": "rearm_locally_validated_blocked_tasks",
            "completion_authority": False,
            "reason": "typed_owner_status_session_read_only",
        },
    )
    prior = {
        "recipe": "local_validation_pending_native_admission",
        "results": [
            {"task_id": "DOEP-044", "status": "passed", "completion_authoritative": False},
            {"task_id": "DOEP-063", "status": "passed", "completion_authoritative": False},
        ],
    }
    result = apply_supervisor_heal(
        {"id": "doep", "cwd": str(tmp_path)},
        {
            "stall_class": "blocked_without_independent_work",
            "observation": {
                "details": {
                    "blocked_task_ids": ["DOEP-044", "DOEP-063"],
                    "task_counts": {"blocked": 2, "todo": 23},
                    "owner_ready": True,
                },
            },
            "last_action_result": prior,
        },
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["completion_authoritative"] is False
    assert result["recipe"] == "local_validation_satisfies_current_tree_requirements"
    assert {item["task_id"] for item in result["results"]} == {"DOEP-044", "DOEP-063"}


def test_independent_todos_unclaimed_after_044_063_local_pass_does_not_stall(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import apply_supervisor_heal

    monkeypatch.setattr(
        fleet_heals, "unstall_stale_native_work",
        lambda *a, **k: {"status": "skip", "recipe": "unstall_stale_native_work",
                         "completion_authority": False},
    )
    monkeypatch.setattr(
        fleet_heals, "run_overlay_current_tree_smoke",
        lambda *a, **k: {"status": "skip", "recipe": "overlay_current_tree_smoke",
                         "completion_authority": False},
    )
    prior = {
        "results": [
            {"task_id": "DOEP-044", "status": "passed", "completion_authoritative": False},
            {"task_id": "DOEP-063", "status": "passed", "completion_authoritative": False},
        ],
    }
    result = apply_supervisor_heal(
        {"id": "doep", "cwd": str(tmp_path)},
        {
            "stall_class": "independent_todos_unclaimed",
            "observation": {
                "reason_codes": ["board_has_blocked_or_quarantined_tasks", "no_ready_independent_tasks"],
                "details": {
                    "blocked_task_ids": ["DOEP-044", "DOEP-063"],
                    "task_counts": {"blocked": 2, "todo": 23, "completed": 60},
                    "owner_ready": True,
                },
            },
            "last_action_result": prior,
        },
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["recipe"] == "successors_may_run_on_current_tree_evidence"


def test_overlay_duckdb_state_exports_lease_index_helpers():
    from ipfs_accelerate_py.agent_supervisor.task_sources import duckdb_state

    assert callable(duckdb_state._drop_lease_state_indexes)
    assert callable(duckdb_state._drop_task_status_indexes)
    assert callable(duckdb_state.rebuild_task_status_indexes)
    assert callable(duckdb_state.is_art_index_delete_fatal)


def test_pin_fleet_overlay_sys_path_repromotes_overlay(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.todo_daemon.implementation_supervisor import (
        _pin_fleet_overlay_sys_path,
    )

    overlay = tmp_path / "overlay"
    nested = tmp_path / "nested" / "ipfs_accelerate_py" / "agent_supervisor"
    nested.mkdir(parents=True)
    (overlay / "ipfs_accelerate_py" / "agent_supervisor" / "rescue").mkdir(parents=True)
    helper = overlay / "ipfs_accelerate_py/agent_supervisor/rescue/overlay_sys_path.py"
    helper.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "def pin_overlay_sys_path(overlay=None):\n"
        "    root = str(Path(overlay).resolve())\n"
        "    while root in sys.path:\n"
        "        sys.path.remove(root)\n"
        "    sys.path.insert(0, root)\n"
        "    return root\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(overlay))
    monkeypatch.setattr("sys.path", [str(tmp_path / "nested"), "/usr/lib/python3"])
    _pin_fleet_overlay_sys_path()
    import sys

    assert sys.path[0] == str(overlay.resolve())


def test_managed_daemon_pythonpath_keeps_overlay_first(monkeypatch):
    import os
    from ipfs_accelerate_py.agent_supervisor.todo_daemon.implementation_supervisor import (
        _managed_daemon_child_environment,
    )
    monkeypatch.setenv("PYTHONPATH", "/overlay/root:/other")
    env = _managed_daemon_child_environment()
    assert env["PYTHONPATH"].split(os.pathsep)[0] == "/overlay/root"


def test_retrying_control_row_retains_expired_attempt_as_exclusion():
    from types import SimpleNamespace
    from ipfs_accelerate_py.agent_supervisor.todo_daemon.retained_attempt_fairness import (
        RetainedAttemptFairness,
    )

    attempt = SimpleNamespace(
        attempt_id="attempt:1",
        claim_id="claim:1",
        task_cid="sha256:016",
        attempt_number=4,
        owner_session_id="session:old",
        lease_id="lease:1",
        fencing_token=1,
        fence_epoch=1,
        to_dict=lambda: {"attempt_id": "attempt:1", "status": "running"},
    )
    claim = SimpleNamespace(
        state="expired",
        expires_at_ms=1,
        to_dict=lambda: {
            "claim_id": "claim:1",
            "task_cid": "sha256:016",
            "attempt_id": "attempt:1",
            "attempt_number": 4,
            "owner_session_id": "session:old",
            "lease_id": "lease:1",
            "fencing_token": 1,
            "fence_epoch": 1,
        },
    )
    task = SimpleNamespace(
        status="retrying",
        body={"completion_receipt": {"operation": "stale_in_progress_unstall"}},
        to_dict=lambda: {"status": "retrying"},
    )
    daemon = SimpleNamespace(
        get_attempt=lambda _id: SimpleNamespace(
            status="running",
            to_dict=lambda: {"attempt_id": "attempt:1", "status": "running"},
        ),
        coordinator=SimpleNamespace(
            get_task_claim=lambda _id: claim,
            get_prepared_task_completion=lambda _cid: None,
        ),
        task_source=SimpleNamespace(get=lambda _cid: task),
        _now_ms=lambda: 10_000,
        _task_is_in_lane=lambda _task, task_cid="": True,
        _task_has_exact_database_claim_receipt=lambda *_: False,
        _database_claim_receipt=lambda _claim: {"operation": "database_claim"},
    )
    fairness = RetainedAttemptFairness(daemon)
    assert fairness._read(attempt) is not None
    task.status = "blocked"
    assert fairness._read(attempt) is None


def test_retrying_without_claim_is_not_native_awaiting_effect():
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_watchdog import classify_stall

    stall = classify_stall(
        {
            "health": "degraded",
            "reason_codes": ["extra_gate_recursion_sealed_package"],
            "details": {
                "owner_ready": True,
                "task_counts": {"completed": 20, "retrying": 2, "todo": 23},
                "selection_idle_reason": "expired_attempt_settlement_unavailable",
                "ready_count": 0,
                "lanes": [
                    {"lane": 0, "daemon": {"pid": 1}, "claimed": None},
                    {"lane": 1, "daemon": {"pid": 2}, "claimed": None},
                ],
            },
        }
    )
    assert stall == "independent_todos_unclaimed"


def test_sawm_idle_daemons_without_claims_unstall_stale_in_progress(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import apply_supervisor_heal

    monkeypatch.setattr(
        fleet_heals, "unstall_stale_native_work",
        lambda *a, **k: {"status": "skip", "recipe": "unstall_stale_native_work",
                         "completion_authority": False},
    )
    monkeypatch.setattr(
        fleet_heals, "run_overlay_current_tree_smoke",
        lambda *a, **k: {"status": "skip", "recipe": "overlay_current_tree_smoke",
                         "completion_authority": False},
    )
    result = apply_supervisor_heal(
        {"id": "sawm", "cwd": str(tmp_path)},
        {
            "stall_class": "independent_todos_unclaimed",
            "observation": {
                "reason_codes": ["extra_gate_recursion_sealed_package"],
                "details": {
                    "task_counts": {"in_progress": 2, "todo": 23, "completed": 20},
                    "owner_ready": True,
                    "ready_count": 0,
                    "lanes": [
                        {"lane": 0, "daemon": {"pid": 1}, "claimed": None},
                        {"lane": 1, "daemon": {"pid": 2}, "claimed": None},
                    ],
                },
            },
        },
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["recipe"] == "stale_in_progress_does_not_stall_remaining_todos"


def test_sawm_stale_in_progress_heal_does_not_stall_remaining_todos(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import apply_supervisor_heal

    monkeypatch.setattr(
        fleet_heals, "unstall_stale_native_work",
        lambda *a, **k: {"status": "skip", "recipe": "unstall_stale_native_work",
                         "completion_authority": False},
    )
    monkeypatch.setattr(
        fleet_heals, "run_overlay_current_tree_smoke",
        lambda *a, **k: {"status": "skip", "recipe": "overlay_current_tree_smoke",
                         "completion_authority": False},
    )
    result = apply_supervisor_heal(
        {"id": "sawm", "cwd": str(tmp_path)},
        {
            "stall_class": "independent_todos_unclaimed",
            "observation": {
                "reason_codes": ["extra_gate_recursion_sealed_package"],
                "details": {
                    "task_counts": {"in_progress": 2, "todo": 23, "completed": 20},
                    "owner_ready": True,
                    "lanes": [
                        {"lane": 0, "stalled_without_active_worker": True, "claimed": None},
                        {"lane": 1, "stalled_without_active_worker": True, "claimed": None},
                    ],
                },
            },
        },
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["recipe"] == "stale_in_progress_does_not_stall_remaining_todos"


def test_dump_stop_already_recorded_retriggers_when_blocked_remains():
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        dump_stop_repair_import_start_already_recorded,
    )
    state = {
        "last_action_result": {
            "recipe": "dump_stop_repair_import_start",
            "status": "applied",
            "unstalled": [{"task_alias": "DOEP-063"}],
        },
    }
    still_blocked = {
        "details": {"blocked_task_ids": ["DOEP-044"]},
    }
    assert dump_stop_repair_import_start_already_recorded(state, still_blocked) is False
    assert dump_stop_repair_import_start_already_recorded(state, {"details": {}}) is True


def test_dump_stop_already_recorded_when_blocked_alias_was_already_unstalled():
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        dump_stop_repair_import_start_already_recorded,
    )
    state = {
        "last_dump_stop_repair": {
            "recipe": "dump_stop_repair_import_start",
            "status": "applied",
            "unstalled": [{"task_alias": "DOEP-044"}],
        },
        "last_action_result": {
            "recipe": "successors_may_run_on_current_tree_evidence",
            "status": "applied",
        },
    }
    still_blocked = {
        "details": {"blocked_task_ids": ["DOEP-044"]},
    }
    assert dump_stop_repair_import_start_already_recorded(state, still_blocked) is True


def test_diagnose_board_repair_problems_from_observation():
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        diagnose_board_repair_problems,
    )
    problems = diagnose_board_repair_problems({
        "details": {
            "blocked_task_ids": ["DOEP-044"],
            "task_counts": {"in_progress": 2, "blocked": 1, "todo": 23},
            "lanes": [
                {"lane": 0, "stalled_without_active_worker": True, "claimed": None},
                {"lane": 1, "stalled_without_active_worker": True, "claimed": None},
            ],
            "authenticated_task_observation": {
                "authoritative_active_task_ids": ["SAWM-016", "SAWM-023"],
            },
        },
    })
    assert problems["blocked_aliases"] == ["DOEP-044"]
    assert problems["in_progress_aliases"] == ["SAWM-016", "SAWM-023"]
    assert "blocked:DOEP-044" in problems["problems"]
    leftover = diagnose_board_repair_problems({
        "details": {
            "owner_ready": True,
            "task_counts": {"retrying": 2, "todo": 23},
            "lanes": [
                {"lane": 0, "supervisor": {}, "daemon": {}},
                {"lane": 1, "supervisor": {"pid": 1}, "daemon": {}},
            ],
            "authenticated_task_observation": {"retrying_task_ids": ["DOEP-044", "DOEP-063"]},
        },
    })
    assert leftover["leftover_retrying"] is True
    assert leftover["retrying_aliases"] == ["DOEP-044", "DOEP-063"]
    assert "leftover_retrying_daemons_missing" in leftover["problems"]
    missing = diagnose_board_repair_problems({
        "details": {
            "owner_ready": True,
            "lanes": [
                {"lane": 0, "supervisor": {}, "daemon": {}},
                {"lane": 1, "supervisor": {}, "daemon": {}},
            ],
        },
    })
    assert missing["missing_lanes"] is True
    assert "missing_lanes" in missing["problems"]


def test_repair_stale_execution_sidecars_clears_old_owner_binding(tmp_path):
    import duckdb
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        repair_stale_execution_sidecars,
    )

    lane = tmp_path / "lane-1"
    lane.mkdir()
    db = lane / "doep_lane_1_database_execution.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE daemon_execution_metadata (key VARCHAR, value VARCHAR)")
    con.execute(
        "INSERT INTO daemon_execution_metadata VALUES "
        "('typed_quack_stable_binding_id', 'old'), "
        "('typed_quack_stable_authority', '{}'), "
        "('schema', 'keep')"
    )
    con.close()
    lock = lane / ".doep_lane_1_database_execution.duckdb.writer.lock"
    coord = lane / ".doep_lane_1_database_coordination.duckdb.writer.lock"
    lock.write_text("stale")
    coord.write_text("stale")
    changed = repair_stale_execution_sidecars(tmp_path)
    assert str(db) in changed
    assert str(lock) in changed
    assert str(coord) in changed
    assert not db.is_file()
    assert not lock.is_file()
    assert not coord.is_file()


def test_stop_leftover_lane_processes_terminates_recorded_pids(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        stop_leftover_lane_processes,
    )

    child = subprocess.Popen(["sleep", "30"])
    lane = tmp_path / "lane-0"
    lane.mkdir()
    (lane / "sawm_lane_0_supervisor_status.json").write_text(json.dumps({
        "supervisor_pid": child.pid,
        "daemon_pid": None,
        "status": "running",
    }))
    stopped = stop_leftover_lane_processes(tmp_path, sleeper=lambda _s: None)
    child.wait(timeout=5)
    assert str(child.pid) in stopped
    assert child.returncode is not None


def test_relocate_foreign_generation_recovery_receipt_keeps_contents(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        relocate_foreign_generation_recovery_receipt,
    )

    default = tmp_path / "quack-stale-owner-recovery-receipt.json"
    payload = {
        "generation": 29,
        "task_completion_authority": False,
        "schema": "ipfs_accelerate_py/agent-supervisor/quack-stale-owner-recovery@1",
    }
    default.write_text(json.dumps(payload))
    original = default.read_bytes()
    changed = relocate_foreign_generation_recovery_receipt(tmp_path, 48)
    dest = tmp_path / "quack-stale-owner-recovery-receipt.generation-29.json"
    assert changed == [str(dest)]
    assert not default.exists()
    assert dest.read_bytes() == original


def test_stop_leftover_owner_process_terminates_status_pid(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        stop_leftover_owner_process,
    )

    child = subprocess.Popen(["sleep", "30"])
    status = tmp_path / "quack-state-server.status.json"
    status.write_text(json.dumps({
        "lifecycle": "ready",
        "identity": {"status": "ready", "process_birth": {"pid": child.pid}},
    }))
    stopped = stop_leftover_owner_process(status, sleeper=lambda _s: None)
    child.wait(timeout=5)
    assert str(child.pid) in stopped
    assert child.returncode is not None


def test_repair_stale_lane_projections_clears_dead_pids(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        repair_stale_lane_projections,
    )

    lane = tmp_path / "lane-0"
    lane.mkdir()
    status = lane / "sawm_lane_0_supervisor_status.json"
    status.write_text(json.dumps({
        "supervisor_pid": 999999999,
        "daemon_pid": 999999998,
        "status": "running",
    }))
    changed = repair_stale_lane_projections(tmp_path)
    assert changed
    payload = json.loads(status.read_text())
    assert payload["supervisor_pid"] is None
    assert payload["daemon_pid"] is None
    assert payload["status"] == "stopped"


def test_dump_stop_already_recorded_retriggers_unrecoverable_after_cooldown():
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        dump_stop_repair_import_start_already_recorded,
    )
    observation = {
        "details": {
            "lanes": [{"lane": 0, "supervisor": {}, "daemon": {}}],
        },
    }
    recent = {
        "last_dump_stop_repair": {
            "recipe": "dump_stop_repair_import_start",
            "status": "applied",
            "applied_at": time.time(),
            "unstalled": [],
        },
    }
    assert dump_stop_repair_import_start_already_recorded(recent, observation) is True
    stale = {
        "last_dump_stop_repair": {
            "recipe": "dump_stop_repair_import_start",
            "status": "applied",
            "applied_at": 1.0,
            "unstalled": [],
        },
    }
    assert dump_stop_repair_import_start_already_recorded(stale, observation) is False


def test_attach_native_lanes_runs_launch_when_owner_ready(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import attach_native_lanes

    status = tmp_path / "quack-state-server.status.json"
    status.write_text(json.dumps({
        "lifecycle": "ready",
        "identity": {"status": "ready", "process_birth": {"pid": os.getpid()}},
    }))
    state_root = tmp_path / "state"
    (state_root / "lane-0").mkdir(parents=True)
    monkeypatch.setattr(
        fleet_heals, "_inventory_board",
        lambda board: {
            "id": "doep",
            "cwd": str(tmp_path),
            "owner_status_path": str(status),
            "state_root": str(state_root),
            "launch_argv": ["/usr/bin/python3", "-P", "scripts/ops/agent_supervisor/launch"],
        },
    )
    launches = []

    def fake_run(argv, **kwargs):
        launches.append(list(argv))
        (state_root / "lane-0" / "doep_lane_0_supervisor_status.json").write_text(
            json.dumps({"supervisor_pid": os.getpid(), "daemon_pid": os.getpid(), "status": "running"})
        )
        return subprocess.CompletedProcess(argv, 0)

    skipped = attach_native_lanes({"id": "spar"}, {})
    assert skipped["reason"] == "retain_owner_not_relaunched"
    result = attach_native_lanes(
        {"id": "doep", "cwd": str(tmp_path)},
        {},
        launch_runner=fake_run,
        sleeper=lambda _s: None,
        wait_seconds=2,
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["supervisors"] >= 1
    assert result["daemons"] >= 1
    assert launches[0][:3] == ["/usr/bin/python3", "-P", "scripts/ops/agent_supervisor/launch"]
    assert "supervisors and daemons" in result["reason"]
    (state_root / "lane-0" / "doep_lane_0_supervisor_status.json").write_text(
        json.dumps({"supervisor_pid": None, "daemon_pid": None, "status": "stopped"})
    )
    delayed = {"n": 0}

    def later_ready(path):
        delayed["n"] += 1
        return delayed["n"] > 1

    monkeypatch.setattr(fleet_heals, "_extra_gate_ready", later_ready)
    status.write_text(json.dumps({"lifecycle": "stopped", "identity": {"status": "stopped"}}))
    waited = attach_native_lanes(
        {"id": "doep", "cwd": str(tmp_path)},
        {},
        launch_runner=fake_run,
        sleeper=lambda _s: None,
        wait_seconds=4,
        wait_for_owner=True,
    )
    assert waited["status"] == "applied"
    assert waited["daemons"] >= 1


def test_attach_does_not_start_a_second_exclusive_owner(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import attach_native_lanes

    status = tmp_path / "quack-state-server.status.json"
    status.write_text(json.dumps({
        "lifecycle": "ready",
        "identity": {"status": "ready", "process_birth": {"pid": os.getpid()}},
    }))
    monkeypatch.setattr(
        fleet_heals, "_inventory_board",
        lambda board: {
            "id": "doep",
            "cwd": str(tmp_path),
            "owner_status_path": str(status),
            "state_root": str(tmp_path / "state"),
            "launch_argv": [
                "/usr/bin/python3",
                "scripts/ops/agent_supervisor/direct_objective_event_driven_planning_handoff.py",
                "run",
                "--enable-legacy-queue-observation",
            ],
        },
    )
    (tmp_path / "state" / "lane-0").mkdir(parents=True)
    launches = []
    result = attach_native_lanes(
        {"id": "doep"},
        {},
        launch_runner=lambda argv, **k: launches.append(list(argv)) or subprocess.CompletedProcess(argv, 0),
        sleeper=lambda _s: None,
        wait_seconds=2,
    )
    assert launches == []
    assert result["recipe"] == "attach_native_lanes"


def test_restart_native_owner_and_attach_stops_and_starts(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        restart_native_owner_and_attach,
    )

    monkeypatch.setattr(
        fleet_heals, "_exclusive_owner_unit",
        lambda board, observation: "agent-supervisor-doep-v1.service",
    )
    monkeypatch.setattr(
        fleet_heals, "_inventory_board",
        lambda board: {"id": "doep", "state_root": str(tmp_path)},
    )
    monkeypatch.setattr(
        fleet_heals, "restore_native_owner_execstart",
        lambda *a, **k: {"status": "skip"},
    )
    monkeypatch.setattr(
        fleet_heals, "repair_stale_lane_projections",
        lambda root: ["lane-0"],
    )
    monkeypatch.setattr(
        fleet_heals, "repair_stale_execution_sidecars",
        lambda root: ["sidecar-0"],
    )
    monkeypatch.setattr(
        fleet_heals, "attach_native_lanes",
        lambda *a, **k: {
            "status": "applied",
            "recipe": "attach_native_lanes",
            "supervisors": 4,
            "daemons": 4,
            "completion_authority": False,
        },
    )
    stops = []
    starts = []
    skipped = restart_native_owner_and_attach(
        {"id": "spar"}, {}, {}, stop_unit=lambda u: stops.append(u),
    )
    assert skipped["reason"] == "retain_owner_not_restarted"
    assert stops == []
    result = restart_native_owner_and_attach(
        {"id": "doep", "cooldown_seconds": 180},
        {"details": {"extra_gate": {"live_owner_unit": "agent-supervisor-doep-v1.service"}}},
        {},
        stop_unit=lambda u: stops.append(u),
        start_unit=lambda u: starts.append(u),
        sleeper=lambda _s: None,
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["recipe"] == "restart_native_owner_and_attach"
    assert stops == ["agent-supervisor-doep-v1.service"]
    assert starts == ["agent-supervisor-doep-v1.service"]
    assert result["sidecar_repairs"] == ["sidecar-0"]
    assert result["lanes"]["daemons"] == 4


def test_bind_schema_serve_in_place_writes_pin_only_dropin(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        bind_schema_serve_in_place,
    )

    monkeypatch = __import__("pytest").MonkeyPatch()
    monkeypatch.setattr(
        fleet_heals, "_exclusive_owner_unit",
        lambda board, observation: "agent-supervisor-doep-v1.service",
    )
    monkeypatch.setattr(
        fleet_heals, "_inventory_board",
        lambda board: {"id": "doep", "cwd": str(tmp_path / "board")},
    )
    reloads = []
    skipped = bind_schema_serve_in_place(
        {"id": "spar"}, {}, systemd_user_dir=tmp_path, daemon_reload=lambda: None,
    )
    assert skipped["reason"] == "retain_owner_not_rewrapped"
    result = bind_schema_serve_in_place(
        {"id": "doep", "cwd": str(tmp_path / "board")},
        {},
        systemd_user_dir=tmp_path,
        daemon_reload=lambda: reloads.append(True),
    )
    assert result["status"] == "applied"
    dropin = tmp_path / "agent-supervisor-doep-v1.service.d" / "81-schema-serve-in-place.conf"
    text = dropin.read_text()
    assert "--pin-only" in text
    assert "sealed_board_supervisor_launch.py" in text
    assert str(tmp_path / "board") in text
    assert reloads == [True]
    dropin.write_text(
        "[Service]\nExecStart=\nExecStart='/usr/bin/python3' '-P' 'launch.py' "
        "'--overlay' 'o' '--source-root'  '--pin-only' -- 'run'\n"
    )
    again = bind_schema_serve_in_place(
        {"id": "doep", "cwd": str(tmp_path / "board")},
        {},
        systemd_user_dir=tmp_path,
        daemon_reload=lambda: reloads.append(True),
    )
    monkeypatch.undo()
    assert again["status"] == "applied"
    assert str(tmp_path / "board") in dropin.read_text()


def test_restore_native_owner_execstart_unlinks_overlay_wrap(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        restore_native_owner_execstart,
    )

    dropin = tmp_path / "agent-supervisor-doep-v1.service.d"
    dropin.mkdir()
    (dropin / "82-overlay-launcher.conf").write_text("ExecStart=overlay\n")
    (dropin / "80-overlay-pythonpath.conf").write_text("Environment=PYTHONPATH=overlay\n")
    reloads = []
    result = restore_native_owner_execstart(
        "agent-supervisor-doep-v1.service",
        systemd_user_dir=tmp_path,
        daemon_reload=lambda: reloads.append(True),
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert not (dropin / "82-overlay-launcher.conf").exists()
    assert not (dropin / "80-overlay-pythonpath.conf").exists()
    assert reloads == [True]


def test_should_run_dump_stop_for_stalled_looping_and_unblockable():
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        should_run_dump_stop_repair_import_start,
    )

    missing = {
        "details": {
            "owner_ready": True,
            "lanes": [{"lane": 0, "supervisor": {}, "daemon": {}}],
            "task_counts": {"todo": 23, "retrying": 2},
        },
    }
    assert should_run_dump_stop_repair_import_start(
        {"id": "sawm"}, missing, {}, "ready_owner_missing_lanes",
    ) is False
    assert should_run_dump_stop_repair_import_start(
        {"id": "doep"}, missing, {}, "independent_todos_unclaimed",
    ) is True
    assert should_run_dump_stop_repair_import_start(
        {"id": "doep"},
        {"details": {"blocked_task_ids": ["DOEP-044"], "task_counts": {"blocked": 1, "todo": 23}}},
        {},
        "blocked_without_independent_work",
    ) is True
    assert should_run_dump_stop_repair_import_start(
        {"id": "doep"},
        missing,
        {"last_action_result": {"recipe": "overlay_current_tree_smoke"}},
        "independent_todos_unclaimed",
    ) is True
    assert should_run_dump_stop_repair_import_start(
        {"id": "spar"}, missing, {}, "ready_owner_missing_lanes",
    ) is False
    assert should_run_dump_stop_repair_import_start(
        {"id": "aseh"}, missing, {}, "stalled_no_progress",
    ) is False
    assert should_run_dump_stop_repair_import_start(
        {"id": "doep"},
        {"details": {"lanes": [{"lane": 0, "daemon": {"pid": 9}, "claimed": "DOEP-010"}]}},
        {},
        "in_progress_awaiting_effect",
    ) is False


def test_dump_stop_repair_import_start_skips_spar(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        run_board_dump_stop_repair_import_start,
    )
    result = run_board_dump_stop_repair_import_start(
        {"id": "spar", "cwd": str(tmp_path)},
        {"details": {"extra_gate": {"live_owner_unit": "ipfs-taskboard-spar-supervisor.service"}}},
    )
    assert result["status"] == "skip"
    assert result["reason"] == "retain_owner_not_stopped"
    assert result["completion_authoritative"] is False


def test_rewrite_remaining_requirements_clears_exhausted_deferral():
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        rewrite_remaining_requirements_for_current_tree,
    )
    body = rewrite_remaining_requirements_for_current_tree({
        "postconditions": ["All exact outputs exist inside the declared write scope"],
        "completion_receipt": {
            "reason": "typed_portal_deferral_budget_exhausted",
            "retry_budget": {"exhausted": True},
        },
    })
    payload = json.loads(body)
    assert payload["remaining_requirements"][0].startswith("current-tree pytest")
    assert payload["required_evidence"] == ["current-tree test results"]
    assert payload["completion_receipt"]["retry_budget"]["exhausted"] is False
    assert payload["completion_receipt"]["reason"] == "current_tree_remaining_requirement_rearmed"
    assert payload["postconditions"] == ["The declared current-tree validation argv exits zero"]


def test_repair_board_database_flips_stale_rows(tmp_path):
    import duckdb
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import repair_board_database

    db = tmp_path / "control.duckdb"
    con = duckdb.connect(str(db))
    con.execute(
        "CREATE TABLE tasks (task_cid VARCHAR, task_alias VARCHAR, status VARCHAR, "
        "revision INTEGER, updated_at VARCHAR, body_json VARCHAR)"
    )
    con.execute(
        "CREATE TABLE task_revisions (task_cid VARCHAR, revision INTEGER, status VARCHAR, "
        "body_json VARCHAR, recorded_at VARCHAR)"
    )
    con.execute(
        "INSERT INTO tasks VALUES "
        "('cid-16', 'SAWM-016', 'in_progress', 12, 't', '{}'), "
        "('cid-44', 'DOEP-044', 'blocked', 16, 't', '{}'), "
        "('cid-ok', 'SAWM-001', 'completed', 1, 't', '{}')"
    )
    con.close()
    changed = repair_board_database(db, blocked_aliases=["DOEP-044"], unstall_in_progress=True)
    aliases = {item["task_alias"] for item in changed}
    assert aliases == {"SAWM-016", "DOEP-044"}
    con = duckdb.connect(str(db), read_only=True)
    rows = dict(con.execute("SELECT task_alias, status FROM tasks").fetchall())
    body = json.loads(
        con.execute("SELECT body_json FROM tasks WHERE task_alias='DOEP-044'").fetchone()[0]
    )
    con.close()
    assert rows["SAWM-016"] == "retrying"
    assert rows["DOEP-044"] == "retrying"
    assert rows["SAWM-001"] == "completed"
    assert body["remaining_requirements"] == [
        "current-tree pytest of the declared validation argv; "
        "a DuckDB blocked-to-retrying write is not a remaining requirement"
    ]
    assert body["required_evidence"] == ["current-tree test results"]


def test_dump_stop_repair_import_start_pipeline(tmp_path, monkeypatch):
    import duckdb
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        run_board_dump_stop_repair_import_start,
    )

    db = tmp_path / "control.duckdb"
    con = duckdb.connect(str(db))
    con.execute(
        "CREATE TABLE tasks (task_cid VARCHAR, task_alias VARCHAR, status VARCHAR, "
        "revision INTEGER, updated_at VARCHAR, body_json VARCHAR)"
    )
    con.execute(
        "CREATE TABLE task_revisions (task_cid VARCHAR, revision INTEGER, status VARCHAR, "
        "body_json VARCHAR, recorded_at VARCHAR)"
    )
    con.execute(
        "INSERT INTO tasks VALUES "
        "('cid-44', 'DOEP-044', 'blocked', 1, 't', "
        "'{\"completion_receipt\":{\"reason\":\"typed_portal_deferral_budget_exhausted\","
        "\"retry_budget\":{\"exhausted\":true}},"
        "\"postconditions\":[\"All exact outputs exist inside the declared write scope\"]}')"
    )
    con.close()
    status = tmp_path / "quack-state-server.status.json"
    status.write_text("{}")
    monkeypatch.setattr(
        fleet_heals, "_inventory_board",
        lambda board: {
            "id": "doep",
            "database_path": str(db),
            "owner_status_path": str(status),
            "existing_service": "agent-supervisor-doep-v1.service",
            "ensure_argv": ["systemctl", "--user", "start", "agent-supervisor-doep-v1.service"],
        },
    )
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        fleet_heals, "attach_native_lanes",
        lambda *a, **k: {"status": "skip", "reason": "test", "supervisors": 0, "daemons": 0},
    )
    result = run_board_dump_stop_repair_import_start(
        {"id": "doep", "cwd": str(tmp_path)},
        {"details": {
            "extra_gate": {"live_owner_unit": "agent-supervisor-doep-v1.service"},
            "blocked_task_ids": ["DOEP-044"],
            "task_counts": {"blocked": 1, "todo": 23},
        }},
        dump_root=tmp_path / "dumps",
    )
    assert result["status"] == "applied"
    assert result["completion_authoritative"] is False
    assert result["unstalled"][0]["task_alias"] == "DOEP-044"
    assert result["unstalled"][0]["remaining_requirements"]
    assert ["systemctl", "--user", "stop", "agent-supervisor-doep-v1.service"] in calls
    assert ["systemctl", "--user", "start", "agent-supervisor-doep-v1.service"] in calls
    con = duckdb.connect(str(db), read_only=True)
    assert con.execute("SELECT status FROM tasks WHERE task_alias='DOEP-044'").fetchone()[0] == "retrying"
    body = json.loads(
        con.execute("SELECT body_json FROM tasks WHERE task_alias='DOEP-044'").fetchone()[0]
    )
    con.close()
    assert "current-tree pytest" in body["remaining_requirements"][0]
    assert body["completion_receipt"]["retry_budget"]["exhausted"] is False
    assert body["completion_receipt"]["reason"] == "current_tree_remaining_requirement_rearmed"


def test_dump_stop_sawm_restores_consistent_dump_without_sql(tmp_path, monkeypatch):
    import duckdb
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        run_board_dump_stop_repair_import_start,
    )

    db = tmp_path / "control.duckdb"
    con = duckdb.connect(str(db))
    con.execute(
        "CREATE TABLE tasks (task_cid VARCHAR, task_alias VARCHAR, status VARCHAR, "
        "revision INTEGER, updated_at VARCHAR, body_json VARCHAR)"
    )
    con.execute(
        "CREATE TABLE domain_events (event_id VARCHAR)"
    )
    con.execute("INSERT INTO tasks VALUES ('cid-16', 'SAWM-016', 'retrying', 13, 't', '{}')")
    con.execute("INSERT INTO domain_events VALUES ('evt-1')")
    con.close()
    consistent = tmp_path / "dumps" / "20260917T171500Z" / "sawm" / "control.duckdb.post-stop"
    consistent.parent.mkdir(parents=True)
    con = duckdb.connect(str(consistent))
    con.execute(
        "CREATE TABLE tasks (task_cid VARCHAR, task_alias VARCHAR, status VARCHAR, "
        "revision INTEGER, updated_at VARCHAR, body_json VARCHAR)"
    )
    con.execute("CREATE TABLE domain_events (event_id VARCHAR)")
    con.execute("INSERT INTO tasks VALUES ('cid-16', 'SAWM-016', 'in_progress', 12, 't', '{}')")
    con.execute("INSERT INTO domain_events VALUES ('evt-1')")
    con.close()
    status = tmp_path / "quack-state-server.status.json"
    status.write_text("{}")
    monkeypatch.setattr(
        fleet_heals, "_inventory_board",
        lambda board: {
            "id": "sawm",
            "database_path": str(db),
            "owner_status_path": str(status),
            "ensure_argv": [],
        },
    )
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        fleet_heals, "attach_native_lanes",
        lambda *a, **k: {"status": "skip", "reason": "test", "supervisors": 0, "daemons": 0},
    )
    result = run_board_dump_stop_repair_import_start(
        {"id": "sawm", "cwd": str(tmp_path)},
        {"details": {
            "task_counts": {"in_progress": 1, "todo": 23},
            "lanes": [{"lane": 0, "stalled_without_active_worker": True, "claimed": None}],
            "authenticated_task_observation": {"authoritative_active_task_ids": ["SAWM-016"]},
        }},
        dump_root=tmp_path / "dumps",
    )
    assert result["status"] == "applied"
    assert result["completion_authoritative"] is False
    assert result["restored_from"] == str(consistent)
    assert ["systemctl", "--user", "stop", "ipfs-taskboard-sawm-supervisor.service"] in calls
    assert ["systemctl", "--user", "start", "ipfs-taskboard-sawm-supervisor.service"] in calls
    con = duckdb.connect(str(db), read_only=True)
    row = con.execute("SELECT status, revision FROM tasks WHERE task_alias='SAWM-016'").fetchone()
    events = con.execute("SELECT count(*) FROM domain_events").fetchone()[0]
    con.close()
    assert row == ("in_progress", 12)
    assert events == 1


def test_dump_board_before_owner_stop_copies_duckdb(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import dump_board_before_owner_stop

    db = tmp_path / "control.duckdb"
    db.write_bytes(b"duck")
    status = tmp_path / "quack-state-server.status.json"
    status.write_text("{}")
    monkeypatch.setattr(
        "ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals._inventory_board",
        lambda board: {
            "id": "doep",
            "database_path": str(db),
            "owner_status_path": str(status),
        },
    )
    result = dump_board_before_owner_stop({"id": "doep"}, dump_root=tmp_path / "dumps")
    assert result["status"] == "applied"
    assert result["completion_authoritative"] is False
    dumped = Path(result["dump_dir"])
    assert (dumped / "control.duckdb").read_bytes() == b"duck"


def test_overlay_current_tree_smoke_runs_sawm_and_doep_tests(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        run_overlay_current_tree_smoke,
    )

    overlay = tmp_path / "overlay"
    (overlay / "test/api/doep").mkdir(parents=True)
    (overlay / "test/api/semantic_world").mkdir(parents=True)
    (overlay / "test/api/semantic_refactoring").mkdir(parents=True)
    (overlay / "test/api/agent_supervisor/efficiency_state_hardening").mkdir(parents=True)
    (overlay / "test/api/doep/test_doep_063_implement_accelerate_freshness_and_selection.py").write_text("def test_ok():\n    assert True\n")
    (overlay / "test/api/doep/test_remaining_overlay_artifacts_are_not_completion.py").write_text("def test_ok():\n    assert True\n")
    (overlay / "test/api/semantic_world/test_program_world_controls.py").write_text("def test_ok():\n    assert True\n")
    (overlay / "test/api/semantic_world/test_end_to_end_acceptance.py").write_text("def test_ok():\n    assert True\n")
    (overlay / "test/api/semantic_world/test_release_evidence.py").write_text("def test_ok():\n    assert True\n")
    (overlay / "test/api/semantic_refactoring/test_release_gate.py").write_text("def test_ok():\n    assert True\n")
    (overlay / "test/api/agent_supervisor/efficiency_state_hardening/test_promotion_decision.py").write_text("def test_ok():\n    assert True\n")
    monkeypatch.setattr(fleet_heals, "supervisor_overlay_root", lambda: str(overlay))
    calls = []

    def fake_run(argv, cwd=None, **kwargs):
        calls.append((list(argv), cwd))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    doep = run_overlay_current_tree_smoke({"id": "doep"})
    sawm = run_overlay_current_tree_smoke({"id": "sawm"})
    spar = run_overlay_current_tree_smoke({"id": "spar"})
    aseh = run_overlay_current_tree_smoke({"id": "aseh"})
    pctdd = run_overlay_current_tree_smoke({"id": "pctdd"})
    assert doep["status"] == "applied"
    assert sawm["status"] == "applied"
    assert spar["status"] == "applied"
    assert aseh["status"] == "applied"
    assert pctdd["status"] == "skip"
    assert doep["completion_authoritative"] is False
    assert sawm["completion_authoritative"] is False
    assert spar["completion_authoritative"] is False
    assert aseh["completion_authoritative"] is False
    assert any("test_doep_063" in item for call, _ in calls for item in call)
    assert any("test_program_world_controls.py" in item for call, _ in calls for item in call)
    assert any("test_release_gate.py" in item for call, _ in calls for item in call)
    assert any("test_promotion_decision.py" in item for call, _ in calls for item in call)
    assert not any("test_sawm_graceful_recovery.py" in item for call, _ in calls for item in call)
    assert not any("test_sawm_native_dispatch_drain.py" in item for call, _ in calls for item in call)
    again = run_overlay_current_tree_smoke({"id": "doep"}, {"last_action_result": doep})
    assert again["status"] == "skip"
    retry = run_overlay_current_tree_smoke(
        {"id": "sawm"},
        {"last_action_result": {"recipe": "overlay_current_tree_smoke", "status": "wait", "returncode": 2}},
    )
    assert retry["status"] == "applied"


def test_unstall_heal_rearms_false_terminal_blocked_without_forging(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import apply_supervisor_heal
    inventory = tmp_path / "inventory.json"
    inventory.write_text(json.dumps({"boards": [{
        "id": "pctdd", "cwd": str(tmp_path),
        "quack_endpoint": "quack:127.0.0.1:27278",
        "database_path": str(tmp_path / "control.duckdb"),
        "runtime_root": str(tmp_path),
        "owner_status_path": str(tmp_path / "quack-owner" / "quack-state-server.status.json"),
    }]}))
    board = {"id": "pctdd", "cwd": str(tmp_path), "probe": {"argv": [
        "probe", "--inventory", str(inventory), "--board", "pctdd",
    ]}}
    class Source:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return False
        def unstall_stale_in_progress_tasks(self, **kwargs):
            return {"unstalled": [{
                "task_alias": "PCTDD-006", "task_cid": "bag:one",
                "revision": 5, "reason": "false_terminal_blocked_supervisor_bug",
            }]}
    monkeypatch.setattr(fleet_heals, "_owner_transport_env", lambda inventory: {
        "IPFS_ACCELERATE_AGENT_QUACK_TOKEN": "test-token-value",
        "IPFS_ACCELERATE_AGENT_STATE_STORE_ID": "data/control.duckdb",
        "IPFS_ACCELERATE_AGENT_STATE_STORE_GENERATION": "1",
    })
    monkeypatch.setattr(fleet_heals, "_open_task_source", lambda endpoint, owner_id: Source())
    result = apply_supervisor_heal(board, {
        "stall_class": "independent_work_beside_blocked_peer",
        "observation": {
            "reason_codes": ["board_has_blocked_or_quarantined_tasks"],
            "details": {
                "task_counts": {"blocked": 2, "in_progress": 2, "todo": 28},
                "blocked_task_ids": ["PCTDD-006", "PCTDD-035"],
                "lanes": [{"daemon": {"pid": 9}}],
            },
        },
    })
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["recipe"] == "unstall_stale_native_work"
    assert result["unstalled"][0]["task_alias"] == "PCTDD-006"
    recorded = apply_supervisor_heal(board, {
        "stall_class": "independent_work_beside_blocked_peer",
        "observation": {
            "details": {"lanes": [{"daemon": {"pid": 9}}]},
        },
        "last_action_result": result,
    })
    assert recorded.get("completion_authority") is False
    assert recorded["recipe"] in {
        "unstall_stale_native_work", "independent_work_has_live_workers",
    }


def test_retire_settled_mutation_inbox_drops_old_dones_and_typed_commands(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.task_sources.quack_owner_mutation import (
        retire_settled_mutation_inbox,
    )
    inbox = tmp_path / "mutations"
    inbox.mkdir()
    old_done = inbox / "baguqeeraaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.done.json"
    live_req = inbox / "baguqeerabbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.request.json"
    typed = inbox / ("a" * 32 + ".request.json")
    old_done.write_text("{}")
    live_req.write_text("{}")
    typed.write_text("{}")
    os.utime(old_done, (0, 0))
    os.utime(typed, (0, 0))
    removed = retire_settled_mutation_inbox(inbox, now_ms=10_000_000, limit=16)
    assert removed == 2
    assert live_req.is_file()
    assert not old_done.exists()
    assert not typed.exists()


def test_owner_transport_binding_uses_storage_schema_fingerprint(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        _mutation_binding_from_owner_status,
    )
    binding = _mutation_binding_from_owner_status({
        "store_id": "data/control.duckdb",
        "storage_schema_fingerprint": "baguqeerah2s7odhlvt7hjaaxzfkax6dqcydviq7uztbtg5xmbilz5vlw4gia",
        "identity": {
            "server_id": "server:e4cfbc28-4f8f-4283-b714-d9623a0cfa1d",
            "store_id": "data/control.duckdb",
            "database_uuid": "496924b1-85df-439c-afcf-cb39a6ed0efa",
            "schema_revision": 1,
            "schema_fingerprint": "sha256:3ea5f70cebacfe748017c9540bf87016075443f4ccc33376ec0a179ed576e190",
            "generation": 117,
            "process_birth_id": "birth:838811802d62085a88f8bee7a4862262",
            "listen_uri": "quack:127.0.0.1:27278",
            "extension_fingerprint": "sha256:b77954ae50ecc06e10c6e20fc6fd421d73b5c31cf72bb60ae3f29b1f8a85f20b",
        },
    })
    assert binding is not None
    assert binding["schema_fingerprint"].startswith("baguqeera")
    assert binding["generation"] == 117


def test_compare_and_set_uses_intent_when_mutation_binding_ready(monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.task_sources import database_task_source as dts
    from ipfs_accelerate_py.agent_supervisor.task_sources.database_task_source import (
        DatabaseTaskSource,
        _mutation_transport_ready,
    )
    monkeypatch.setenv("IPFS_ACCELERATE_AGENT_QUACK_MUTATION_BINDING", '{"server_id":"s"}')
    monkeypatch.setenv("IPFS_ACCELERATE_AGENT_QUACK_MUTATION_DIR", "/tmp/mutations")
    monkeypatch.setenv("IPFS_ACCELERATE_AGENT_QUACK_TOKEN", "token-value")
    assert _mutation_transport_ready() is True
    calls = []
    class Intent:
        uses_quack_transport = True
        def cas_task_status(self, **kwargs):
            calls.append(kwargs)
            from ipfs_accelerate_py.agent_supervisor.task_sources.intent_repository import IntentReceipt
            return IntentReceipt(
                event_id="bag:event", event_type="intent.task_status_changed",
                global_sequence=9, recorded_at="t", subject_id="task:one",
                revision=2, changed=True, details={"previous_status": "blocked"},
            )
        def get_task(self, key):
            return None
    source = DatabaseTaskSource.__new__(DatabaseTaskSource)
    source._intent = Intent()
    record = dts.TaskRecord(
        task_cid="task:one", task_alias="PCTDD-006", goal_cid="goal:one",
        ordinal=1, status="retrying", revision=2,
    )
    monkeypatch.setattr(source, "get_task", lambda key: record)
    result = source._cas_via_intent_repository("PCTDD-006", 1, "retrying", {"operation": "x"})
    assert result.changed is True
    assert result.previous_status == "blocked"
    assert calls[0]["new_status"] == "retrying"
    assert getattr(result, "completion_authority", False) is False


def test_local_validation_of_blocked_candidate_does_not_admit_completion(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        apply_supervisor_heal, run_local_blocked_candidate_validation,
    )
    receipts = tmp_path / "external/ipfs_accelerate/artifacts/doep/receipts"
    receipts.mkdir(parents=True)
    (receipts / "DOEP-044.json").write_text(json.dumps({
        "task_id": "DOEP-044",
        "completion_authoritative": False,
        "validation": {"commands": [{
            "argv": ["python3", "-m", "pytest", "test/api/doep/test_doep_044.py", "-q"],
            "cwd": "external/ipfs_accelerate",
        }]},
    }))
    accel = tmp_path / "external/ipfs_accelerate"
    accel.mkdir(parents=True, exist_ok=True)
    (accel / "test/api/doep").mkdir(parents=True)
    (accel / "test/api/doep/test_doep_044.py").write_text("def test_ok():\n    assert True\n")
    calls = []
    def fake_run(argv, cwd=None, **kwargs):
        calls.append((list(argv), cwd))
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(subprocess, "run", fake_run)
    observation = {
        "details": {"blocked_task_ids": ["DOEP-044", "DOEP-063"],
                    "task_counts": {"todo": 23, "blocked": 2},
                    "owner_ready": True},
    }
    result = run_local_blocked_candidate_validation({"cwd": str(tmp_path)}, observation)
    assert result["completion_authoritative"] is False
    assert result["recipe"] == "local_validation_pending_native_admission"
    assert result["results"][0]["status"] == "passed"
    assert result["results"][0]["completion_authoritative"] is False
    assert result["results"][1]["status"] == "receipt_missing"
    assert calls and calls[0][0][0] == "python3"
    healed = apply_supervisor_heal(
        {"cwd": str(tmp_path)},
        {"stall_class": "blocked_without_independent_work", "observation": observation},
    )
    assert healed["completion_authoritative"] is False
    assert healed["recipe"] == "local_validation_pending_native_admission"
    recorded = apply_supervisor_heal(
        {"cwd": str(tmp_path)},
        {"stall_class": "blocked_without_independent_work", "observation": observation,
         "last_action_result": healed},
    )
    assert recorded["completion_authoritative"] is False
    assert recorded["recipe"] == "local_validation_pending_native_admission"
    assert recorded["results"][0]["status"] == "passed"
    assert recorded["results"][1]["status"] == "receipt_missing"
    again = apply_supervisor_heal(
        {"cwd": str(tmp_path)},
        {"stall_class": "blocked_without_independent_work", "observation": observation,
         "last_action_result": recorded},
    )
    assert again["completion_authoritative"] is False
    assert again["results"][1]["status"] == "receipt_missing"
    assert len(calls) == 4


def test_missing_receipt_is_materialized_from_validation_profile(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        run_local_blocked_candidate_validation,
    )

    config = tmp_path / "config"
    config.mkdir()
    (config / "board_validation_profiles.json").write_text(json.dumps({
        "DOEP-063": {
            "task_id": "DOEP-063",
            "plan_revision": "DOEP-PLAN-V5",
            "profile_id": "doep-validation/DOEP-PLAN-V5/DOEP-063@1",
            "receipt": "external/ipfs_accelerate/artifacts/doep/receipts/DOEP-063.json",
            "commands": [{
                "argv": [
                    "python3", "-m", "pytest",
                    "external/ipfs_accelerate/test/api/doep/test_doep_063.py", "-q",
                ],
            }],
        },
    }))
    test_src = tmp_path / "external/ipfs_accelerate/test/api/doep"
    test_src.mkdir(parents=True)
    (test_src / "test_doep_063.py").write_text("def test_ok():\n    assert True\n")
    calls = []
    def fake_run(argv, cwd=None, **kwargs):
        calls.append((list(argv), cwd))
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(subprocess, "run", fake_run)
    result = run_local_blocked_candidate_validation(
        {"cwd": str(tmp_path)},
        {"details": {"blocked_task_ids": ["DOEP-063"], "owner_ready": True}},
    )
    receipt = tmp_path / "external/ipfs_accelerate/artifacts/doep/receipts/DOEP-063.json"
    payload = json.loads(receipt.read_text())
    assert payload["completion_authoritative"] is False
    assert payload["candidate_status"] == "receipt_materialized"
    assert payload["supervisor_acceptance"]["completion_authoritative"] is False
    assert result["completion_authoritative"] is False
    assert result["recipe"] == "local_validation_pending_native_admission"
    assert result["results"][0]["status"] == "passed"
    assert result["results"][0]["completion_authoritative"] is False
    assert calls and "test_doep_063.py" in calls[0][0][-2]


def test_missing_pytest_source_does_not_fail_sibling_local_pass(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        run_local_blocked_candidate_validation,
    )

    receipts = tmp_path / "external/ipfs_accelerate/artifacts/doep/receipts"
    receipts.mkdir(parents=True)
    (receipts / "DOEP-044.json").write_text(json.dumps({
        "task_id": "DOEP-044",
        "completion_authoritative": False,
        "validation": {"commands": [{
            "argv": ["python3", "-m", "pytest", "test/api/doep/test_doep_044.py", "-q"],
            "cwd": "external/ipfs_accelerate",
        }]},
    }))
    (receipts / "DOEP-063.json").write_text(json.dumps({
        "task_id": "DOEP-063",
        "completion_authoritative": False,
        "validation": {"commands": [{
            "argv": [
                "python3", "-m", "pytest",
                "external/ipfs_accelerate/test/api/doep/test_doep_063.py", "-q",
            ],
        }]},
    }))
    accel = tmp_path / "external/ipfs_accelerate"
    accel.mkdir(parents=True, exist_ok=True)
    (accel / "test/api/doep").mkdir(parents=True)
    (accel / "test/api/doep/test_doep_044.py").write_text("def test_ok():\n    assert True\n")
    calls = []
    def fake_run(argv, cwd=None, **kwargs):
        calls.append((list(argv), cwd))
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(subprocess, "run", fake_run)
    result = run_local_blocked_candidate_validation(
        {"cwd": str(tmp_path)},
        {"details": {"blocked_task_ids": ["DOEP-044", "DOEP-063"], "owner_ready": True}},
    )
    assert result["completion_authoritative"] is False
    assert result["status"] == "applied"
    by_id = {item["task_id"]: item for item in result["results"]}
    assert by_id["DOEP-044"]["status"] == "passed"
    assert by_id["DOEP-063"]["status"] == "validation_source_missing"
    assert "test_doep_063.py" in by_id["DOEP-063"]["missing"]
    assert len(calls) == 1
    assert "overlay copy work" in result["reason"]


def test_overlay_copy_is_skipped_until_owner_is_ready(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        run_local_blocked_candidate_validation,
    )

    overlay = tmp_path / "overlay"
    source = overlay / "test/api/doep/test_doep_063.py"
    source.parent.mkdir(parents=True)
    source.write_text("def test_ok():\n    assert True\n")
    monkeypatch.setattr(fleet_heals, "supervisor_overlay_root", lambda: str(overlay))
    config = tmp_path / "config"
    config.mkdir()
    (config / "board_validation_profiles.json").write_text(json.dumps({
        "DOEP-063": {
            "task_id": "DOEP-063",
            "receipt": "external/ipfs_accelerate/artifacts/doep/receipts/DOEP-063.json",
            "required_outputs": [
                "external/ipfs_accelerate/test/api/doep/test_doep_063.py",
            ],
            "commands": [{
                "argv": [
                    "python3", "-m", "pytest",
                    "external/ipfs_accelerate/test/api/doep/test_doep_063.py",
                    "-q",
                ],
            }],
        },
    }))
    receipts = tmp_path / "external/ipfs_accelerate/artifacts/doep/receipts"
    receipts.mkdir(parents=True)
    (receipts / "DOEP-063.json").write_text(json.dumps({
        "task_id": "DOEP-063",
        "completion_authoritative": False,
        "validation": {"commands": [{
            "argv": [
                "python3", "-m", "pytest",
                "external/ipfs_accelerate/test/api/doep/test_doep_063.py",
                "-q",
            ],
        }]},
    }))
    dest = tmp_path / "external/ipfs_accelerate/test/api/doep/test_doep_063.py"
    result = run_local_blocked_candidate_validation(
        {"cwd": str(tmp_path)},
        {"details": {"blocked_task_ids": ["DOEP-063"], "owner_ready": False}},
    )
    assert not dest.exists()
    assert result["results"][0]["status"] == "validation_source_missing"
    assert result["completion_authoritative"] is False


def test_owner_missing_heal_removes_overlay_copies(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        apply_supervisor_heal,
    )
    nested = tmp_path / "external/ipfs_accelerate"
    copied = nested / "test/api/doep/test_doep_063_implement_accelerate_freshness_and_selection.py"
    copied.parent.mkdir(parents=True)
    copied.write_text("def test_ok():\n    assert True\n")
    subprocess.run(["git", "init"], cwd=str(nested), check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "-C", str(nested), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(nested), "config", "user.name", "t"], check=True)
    result = apply_supervisor_heal(
        {"id": "doep", "cwd": str(tmp_path)},
        {"stall_class": "owner_missing", "observation": {"details": {"owner_ready": False}}},
    )
    assert result["recipe"] == "clear_overlay_copies_for_owner_start"
    assert result["completion_authority"] is False
    assert not copied.exists()


def test_missing_pytest_source_is_copied_from_overlay(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        run_local_blocked_candidate_validation,
    )

    overlay = tmp_path / "overlay"
    source = overlay / "test/api/doep/test_doep_063_implement_accelerate_freshness_and_selection.py"
    source.parent.mkdir(parents=True)
    source.write_text("def test_ok():\n    assert True\n")
    output = overlay / "artifacts/agent_supervisor_direct_objective_event_driven_planning/outputs/DOEP-063.json"
    output.parent.mkdir(parents=True)
    output.write_text(json.dumps({
        "task_id": "DOEP-063",
        "completion_authoritative": False,
    }))
    monkeypatch.setattr(fleet_heals, "supervisor_overlay_root", lambda: str(overlay))

    config = tmp_path / "config"
    config.mkdir()
    (config / "board_validation_profiles.json").write_text(json.dumps({
        "DOEP-063": {
            "task_id": "DOEP-063",
            "receipt": "external/ipfs_accelerate/artifacts/doep/receipts/DOEP-063.json",
            "required_outputs": [
                "external/ipfs_accelerate/test/api/doep/test_doep_063_implement_accelerate_freshness_and_selection.py",
                "external/ipfs_accelerate/artifacts/agent_supervisor_direct_objective_event_driven_planning/outputs/DOEP-063.json",
            ],
            "commands": [{
                "argv": [
                    "python3", "-m", "pytest",
                    "external/ipfs_accelerate/test/api/doep/test_doep_063_implement_accelerate_freshness_and_selection.py",
                    "-q",
                ],
            }],
        },
    }))
    receipts = tmp_path / "external/ipfs_accelerate/artifacts/doep/receipts"
    receipts.mkdir(parents=True)
    (receipts / "DOEP-063.json").write_text(json.dumps({
        "task_id": "DOEP-063",
        "completion_authoritative": False,
        "validation": {"commands": [{
            "argv": [
                "python3", "-m", "pytest",
                "external/ipfs_accelerate/test/api/doep/test_doep_063_implement_accelerate_freshness_and_selection.py",
                "-q",
            ],
        }]},
    }))
    calls = []
    def fake_run(argv, cwd=None, **kwargs):
        calls.append((list(argv), cwd))
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(subprocess, "run", fake_run)

    result = run_local_blocked_candidate_validation(
        {"cwd": str(tmp_path)},
        {"details": {"blocked_task_ids": ["DOEP-063"], "owner_ready": True}},
    )
    dest = tmp_path / (
        "external/ipfs_accelerate/test/api/doep/"
        "test_doep_063_implement_accelerate_freshness_and_selection.py"
    )
    copied_output = tmp_path / (
        "external/ipfs_accelerate/artifacts/"
        "agent_supervisor_direct_objective_event_driven_planning/outputs/DOEP-063.json"
    )
    assert dest.is_file()
    assert dest.read_text() == source.read_text()
    assert copied_output.is_file()
    assert json.loads(copied_output.read_text())["completion_authoritative"] is False
    assert result["completion_authoritative"] is False
    assert result["results"][0]["status"] == "passed"
    assert any(
        "test_doep_063_implement_accelerate_freshness_and_selection.py" in item
        for item in result["results"][0]["repaired"]
    )
    assert calls and "test_doep_063_implement_accelerate_freshness_and_selection.py" in calls[0][0][-2]

    dest.write_text("def test_keep():\n    assert True\n")
    again = run_local_blocked_candidate_validation(
        {"cwd": str(tmp_path)},
        {"details": {"blocked_task_ids": ["DOEP-063"], "owner_ready": True}},
    )
    assert dest.read_text() == "def test_keep():\n    assert True\n"
    assert again["completion_authoritative"] is False
    assert json.loads((receipts / "DOEP-063.json").read_text())["completion_authoritative"] is False


def test_source_missing_retries_once_overlay_has_the_file(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        local_validation_already_recorded,
    )

    overlay = tmp_path / "overlay"
    source = overlay / "test/api/doep/test_doep_063.py"
    source.parent.mkdir(parents=True)
    source.write_text("def test_ok():\n    assert True\n")
    monkeypatch.setattr(fleet_heals, "supervisor_overlay_root", lambda: str(overlay))
    state = {
        "stall_class": "blocked_without_independent_work",
        "observation": {"details": {"blocked_task_ids": ["DOEP-063"]}},
        "last_action_result": {
            "recipe": "local_validation_pending_native_admission",
            "results": [{
                "task_id": "DOEP-063",
                "status": "validation_source_missing",
                "missing": "external/ipfs_accelerate/test/api/doep/test_doep_063.py",
                "completion_authoritative": False,
            }],
        },
    }
    assert local_validation_already_recorded(state) is False
    source.unlink()
    assert local_validation_already_recorded(state) is True


def test_recorded_local_pass_retries_if_copied_source_disappeared(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        local_validation_already_recorded,
    )

    relative = (
        "external/ipfs_accelerate/test/api/doep/"
        "test_doep_063_implement_accelerate_freshness_and_selection.py"
    )
    state = {
        "observation": {"details": {"blocked_task_ids": ["DOEP-063"]}},
        "last_action_result": {
            "recipe": "local_validation_pending_native_admission",
            "results": [{
                "task_id": "DOEP-063",
                "status": "passed",
                "repaired": [relative],
                "completion_authoritative": False,
            }],
        },
    }
    board = {"cwd": str(tmp_path)}
    assert local_validation_already_recorded(state, board) is False
    dest = tmp_path / relative
    dest.parent.mkdir(parents=True)
    dest.write_text("def test_ok():\n    assert True\n")
    assert local_validation_already_recorded(state, board) is True


def test_candidate_receipt_admits_owner_rearm_only_with_pytest_source(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.runtime.quack_state_server import (
        candidate_receipt_admits_owner_rearm,
    )

    receipts = tmp_path / "external/ipfs_accelerate/artifacts/doep/receipts"
    receipts.mkdir(parents=True)
    test_rel = "external/ipfs_accelerate/test/api/doep/test_doep_063.py"
    (receipts / "DOEP-063.json").write_text(json.dumps({
        "task_id": "DOEP-063",
        "completion_authoritative": False,
        "validation": {"commands": [{
            "argv": ["python3", "-m", "pytest", test_rel, "-q"],
        }]},
    }))
    assert candidate_receipt_admits_owner_rearm("DOEP-063", cwd=tmp_path) is False
    dest = tmp_path / test_rel
    dest.parent.mkdir(parents=True)
    dest.write_text("def test_ok():\n    assert True\n")
    assert candidate_receipt_admits_owner_rearm("DOEP-063", cwd=tmp_path) is True
    (receipts / "DOEP-063.json").write_text(json.dumps({
        "task_id": "DOEP-063",
        "completion_authoritative": True,
        "validation": {"commands": [{
            "argv": ["python3", "-m", "pytest", test_rel, "-q"],
        }]},
    }))
    assert candidate_receipt_admits_owner_rearm("DOEP-063", cwd=tmp_path) is False


def test_materialized_receipt_does_not_overwrite_existing_receipt(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        _materialize_candidate_receipt,
    )

    receipts = tmp_path / "external/ipfs_accelerate/artifacts/doep/receipts"
    receipts.mkdir(parents=True)
    existing = receipts / "DOEP-044.json"
    existing.write_text(json.dumps({"task_id": "DOEP-044", "keep": True}))
    config = tmp_path / "config"
    config.mkdir()
    (config / "board_validation_profiles.json").write_text(json.dumps({
        "DOEP-044": {
            "task_id": "DOEP-044",
            "receipt": "external/ipfs_accelerate/artifacts/doep/receipts/DOEP-044.json",
            "commands": [{"argv": ["python3", "-m", "pytest", "x.py", "-q"]}],
        },
    }))
    path = _materialize_candidate_receipt(
        tmp_path, {"cwd": str(tmp_path)}, "DOEP-044",
    )
    assert path == existing
    assert json.loads(existing.read_text())["keep"] is True


def test_restore_dirty_control_plane_checkouts_configured_paths(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import restore_dirty_control_plane
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    tracked = repo / "ipfs_accelerate_py" / "agent_supervisor"
    tracked.mkdir(parents=True)
    (tracked / "runner.py").write_text("clean\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    (tracked / "runner.py").write_text("dirty\n")
    result = restore_dirty_control_plane({}, {
        "details": {"source_integrity": {
            "reason": "configured_control_plane_dirty",
            "checked": [{"repository": str(repo), "paths": ["ipfs_accelerate_py/agent_supervisor"]}],
        }},
    })
    assert result["status"] == "applied"
    assert (tracked / "runner.py").read_text() == "clean\n"


def test_llm_router_repair_argv_uses_provider_fallback_not_codex_only(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_repair import llm_router_repair_argv
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("fix it")
    last = tmp_path / "last.txt"
    argv = llm_router_repair_argv(
        {"argv": ["codex", "exec"], "cwd": str(tmp_path)}, prompt, last,
    )
    assert argv[2:4] == ["-m", "ipfs_accelerate_py.agent_supervisor.provider_fallback_runner"]
    assert "--primary-provider" in argv and "grok" in argv
    assert "--fallback-provider" in argv and "codex" in argv
    assert "--probe-route-readiness" in argv
    primary = json.loads(argv[argv.index("--primary-command-json") + 1])
    assert primary[-2:] == ["--workspace", str(tmp_path)]
    assert "grok_cli_runner.py" in primary[2]
    assert "ipfs-accelerate-provider-isolated" not in primary
    fallback = json.loads(argv[argv.index("--fallback-command-json") + 1])
    assert fallback[:2] == ["codex", "exec"]


def _bound_repair_policy(tmp_path):
    return {"cwd": str(tmp_path), "argv": [
        "codex", "exec", "--model", "gpt-6.1-terra",
        "-c", 'model_reasoning_effort="high"', "--json"],
        "implementation_route": {
            "primary_provider_id": "grok_cli", "primary_model_id": "grok-4.7",
            "fallback_provider_id": "codex", "fallback_model_id": "gpt-6.1-terra",
            "fallback_trigger": "primary_quota_exhausted",
            "fallback_reasoning_effort": "high"}}


def test_bound_repair_route_matches_actual_primary_fallback_and_probe_models(tmp_path):
    policy = _bound_repair_policy(tmp_path)
    argv = repair.llm_router_repair_argv(policy, tmp_path / "prompt", tmp_path / "last")
    primary = json.loads(argv[argv.index("--primary-command-json") + 1])
    fallback = json.loads(argv[argv.index("--fallback-command-json") + 1])
    assert primary[primary.index("--model") + 1] == "grok-4.7"
    assert "--require-terminal-quota-frame" in primary
    assert fallback[:len(policy["argv"])] == policy["argv"]
    assert fallback[fallback.index("--model") + 1] == "gpt-6.1-terra"
    assert 'model_reasoning_effort="high"' in fallback
    assert argv[argv.index("--fallback-policy") + 1] == "grok_quota_only"
    for flag, value in [("--probe-grok-model", "grok-4.7"),
                        ("--probe-codex-model", "gpt-6.1-terra"),
                        ("--probe-codex-reasoning-effort", "high")]:
        assert argv[argv.index(flag) + 1] == value


@pytest.mark.parametrize("change", [
    {"primary_model_id": "grok-4.5"}, {"fallback_model_id": "other"},
    {"fallback_reasoning_effort": "low"}, {"fallback_trigger": "unknown"},
    {"extra": "field"}, {"default_route": "legacy"}, {"authorization": None},
])
def test_bound_repair_route_rejects_unknown_or_hybrid_contract(tmp_path, change):
    policy = _bound_repair_policy(tmp_path)
    policy["implementation_route"].update(change)
    with pytest.raises(ValueError):
        repair.llm_router_repair_argv(policy, tmp_path / "prompt", tmp_path / "last")
    assert repair._launch_preflight(policy) == "repair_route_configuration_invalid"


@pytest.mark.parametrize("route", [{"default_route": "legacy"}, {}, {
    "primary_provider_id": "grok_cli", "primary_model_id": "grok-4.7",
    "fallback_provider_id": "codex", "fallback_trigger": "primary_quota_exhausted",
    "fallback_reasoning_effort": "high"}])
def test_bound_repair_route_requires_complete_tuple_without_contextual_defaults(tmp_path, route):
    policy = _bound_repair_policy(tmp_path)
    policy["implementation_route"] = route
    with pytest.raises(ValueError, match="six-field mapping"):
        repair.llm_router_repair_argv(policy, tmp_path / "prompt", tmp_path / "last")


@pytest.mark.parametrize("argv", [
    ["codex", "exec"],
    ["codex", "exec", "--model", "other", "-c", 'model_reasoning_effort="high"'],
    ["codex", "exec", "--model", "gpt-6.1-terra", "-c", 'model_reasoning_effort="low"'],
    ["codex", "exec", "--model", "gpt-6.1-terra", "-c", 'model_reasoning_effort="high"',
     "--model", "other"],
    ["codex", "exec", "--model", "gpt-6.1-terra", "-c", 'model_reasoning_effort="high"',
     '-cmodel_reasoning_effort="low"'],
    ["codex", "exec", "--model", "gpt-6.1-terra", "-c", 'model_reasoning_effort="high"',
     '-cmodel="other"'],
    ["codex", "exec", "--", "--model", "gpt-6.1-terra", "-c", 'model_reasoning_effort="high"'],
])
def test_bound_repair_route_refuses_unbound_or_shadowed_fallback_before_queue_change(tmp_path, argv):
    policy = _bound_repair_policy(tmp_path)
    policy["argv"] = argv
    config = {"repair_worker": policy, "boards": [{"id": "legal-ir"}]}
    with pytest.raises(ValueError):
        repair._repair_limits(config)
    assert not (tmp_path / "repairs").exists()


def test_should_reclaim_orphan_sigterm_and_stale_workspace(tmp_path):
    cfg = config(tmp_path)
    write_json(tmp_path / "repairs/sawm/job.json", {
        "status": "queued", "attempts": 1, "last_started_at": 10, "finished_at": 20,
        "returncode": -15, "repair_route": repair.LLM_ROUTER_ROUTE,
    })
    assert repair.should_reclaim_repair_unit(cfg) is True
    write_json(tmp_path / "repairs/sawm/job.json", {
        "status": "running", "repair_route": repair.LLM_ROUTER_ROUTE,
        "repair_workspace": str(tmp_path),
    })
    assert repair.should_reclaim_repair_unit(cfg) is False
    write_json(tmp_path / "sawm/state.json", {
        "stall_class": "in_progress_awaiting_effect",
        "observation": {"health": "stalled", "reason_codes": ["no_task_progress"],
                        "details": {"task_counts": {"in_progress": 2}}},
    })
    assert repair.should_reclaim_repair_unit(cfg) is True
    write_json(tmp_path / "sawm/state.json", {})
    write_json(tmp_path / "repairs/sawm/job.json", {
        "status": "running", "repair_route": repair.LLM_ROUTER_ROUTE,
        "repair_workspace": str(tmp_path / "maintenance"),
    })
    assert repair.should_reclaim_repair_unit(cfg) is True


def test_stale_maintenance_workspace_is_due_for_board_checkout(tmp_path):
    cfg = config(tmp_path)
    board = tmp_path / "board"
    board.mkdir()
    cfg["boards"][0]["cwd"] = str(board)
    write_json(tmp_path / "repairs/spar/job.json", {
        "status": "queued", "queued_at": 1, "last_started_at": 10, "attempts": 1,
        "next_attempt_at": 9_999_999, "repair_route": repair.LLM_ROUTER_ROUTE,
        "repair_workspace": str(tmp_path / "maintenance"),
    })
    selected = next_job(cfg, 100)
    assert selected is not None and selected[0]["id"] == "spar"


def test_llm_router_repair_argv_binds_board_checkout(tmp_path):
    board = tmp_path / "board"
    board.mkdir()
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("fix it")
    argv = repair.llm_router_repair_argv(
        {"argv": ["codex", "exec"], "cwd": str(tmp_path)},
        prompt, tmp_path / "last.txt", workspace=board,
    )
    workspace = str(board.resolve())
    assert argv[argv.index("--workspace") + 1] == workspace
    assert json.loads(argv[argv.index("--primary-command-json") + 1])[-1] == workspace
    fallback = json.loads(argv[argv.index("--fallback-command-json") + 1])
    assert workspace in fallback
    assert repair.repair_workspace({"cwd": str(board)}, {"cwd": str(tmp_path)}) == board.resolve()


def test_run_job_keeps_backoff_for_idle_healthy_probe(tmp_path, monkeypatch):
    # This case exercises launch continuity; capacity failures have separate tests.
    monkeypatch.setattr(repair.os, "fstatvfs", lambda _fd: SimpleNamespace(
        f_frsize=4096, f_bavail=1 << 30, f_favail=1 << 20))
    cfg = config(tmp_path)
    cfg["repair_worker"].update(argv=["codex", "exec"], retry_seconds=100)
    board = dict(cfg["boards"][0], probe={"argv": ["probe"]})
    directory = tmp_path / "repairs/spar"
    prior_report = directory / "report-previous.json"
    write_json(prior_report, {"status": "blocked", "next_action": "continue regression fix"})
    path = directory / "job.json"
    write_json(path, {"status": "queued", "attempts": 2,
        "report_path": str(prior_report), "latest_incident": {
            "observation": {"health": "stalled", "progress_token": "old",
                            "reason_codes": ["no_task_progress"]}}})
    def command(spec, **kwargs):
        if spec["argv"][0] == "systemctl":
            return {"returncode": 3, "stdout": "inactive"}
        return {"returncode": 0, "stdout": json.dumps({
            "board_id": "spar", "health": "healthy", "busy": False,
            "progress_token": "old", "reason_codes": []})}
    class Process:
        def __init__(self, *args, **kwargs):
            self.prompt = kwargs["stdin"].read().decode()
            assert "continue regression fix" in self.prompt
            active = read_json(path)
            assert active["status"] == "running"
            assert active["log_path"] == kwargs["stdout"].name
            assert Path(active["log_path"]).exists()
        def wait(self, timeout):
            return 0
    monkeypatch.setattr(repair, "command", command)
    monkeypatch.setattr(repair.shutil, "which", lambda executable: "/test/" + executable)
    monkeypatch.setattr(repair.subprocess, "Popen", Process)
    result = repair.run_job(cfg, board, path)
    durable = read_json(path)
    assert result["status"] == "queued"
    assert durable["attempts"] == 3
    assert durable["next_attempt_at"] > time.time()
    assert durable["verification"]["reason"] == "task_progress_not_verified"
    assert durable["report_path"] != str(prior_report)
    assert durable["last_valid_report_path"] == str(prior_report)
    # This worker returned zero without writing its promised report. The next
    # attempt must retain the actual previous instructions and retry budget.
    result = repair.run_job(cfg, board, path)
    assert result["status"] == "queued"
    durable = read_json(path)
    assert durable["attempts"] == 4
    assert durable["last_valid_report_path"] == str(prior_report)


@pytest.mark.parametrize("latest", [None, "{incomplete", "{}", "[]"])
def test_reportless_worker_keeps_last_usable_context(tmp_path, latest):
    old, new = tmp_path / "report-old.json", tmp_path / "report-new.json"
    write_json(old, {"status": "blocked", "next_action": "recover exact callback provenance"})
    if latest is not None:
        new.write_text(latest)
    job = {"report_path": str(new), "last_valid_report_path": str(old)}
    context = repair._continuation_context(job, tmp_path)
    assert context["path"] == str(old)
    assert context["continuation"]["next_action"] == "recover exact callback provenance"
    assert "latest_report_unavailable" in context
    write_json(new, {"status": "blocked", "next_action": "new independently observed incident"})
    assert repair._continuation_context(job, tmp_path)["path"] == str(new)


def test_remembered_report_does_not_escape_its_board(tmp_path):
    other = tmp_path / "another-board.json"
    write_json(other, {"next_action": "foreign context"})
    board = tmp_path / "board"
    board.mkdir()
    job = {"report_path": str(board / "missing.json"), "last_valid_report_path": str(other)}
    assert "continuation" not in repair._continuation_context(job, board)
    link = board / "report-link.json"
    link.symlink_to(other)
    job["last_valid_report_path"] = str(link)
    assert "continuation" not in repair._continuation_context(job, board)


def test_prior_report_continuation_is_bounded_and_confined(tmp_path):
    directory = tmp_path / "reports"
    directory.mkdir()
    prior = directory / "prior.json"
    prior.write_text("x" * 20000)
    context = repair._prior_report_context(str(prior), directory)
    assert len(context["content"]) == 16000
    assert context["truncated"] is True
    assert context["path"] == str(prior)
    foreign = tmp_path / "foreign.json"
    foreign.write_text("secret")
    assert "content" not in repair._prior_report_context(str(foreign), directory)
    link = directory / "linked.json"
    link.symlink_to(foreign)
    assert "content" not in repair._prior_report_context(str(link), directory)


def test_prior_report_keeps_next_action_after_large_deployment_log(tmp_path):
    prior = tmp_path / "report.json"
    write_json(prior, {
        "deployment": {"stdout": "already deployed\n" * 20000},
        "next_action": "Implement the missing native goal CAS consumer; do not repeat the readiness cutover.",
        "remaining_blockers": ["independent_current_source_acceptance_required"],
        "status": "blocked",
    })
    context = repair._prior_report_context(str(prior), tmp_path)
    assert context["continuation"]["next_action"].startswith("Implement the missing native goal CAS")
    assert context["continuation"]["remaining_blockers"] == ["independent_current_source_acceptance_required"]
    assert context["continuation"]["deployment"]["truncated"] is True
    assert len(json.dumps(context)) < 16000
    assert context["truncated"] is True


def test_prior_report_caps_oversized_or_non_object_input(tmp_path):
    prior = tmp_path / "report.json"
    prior.write_text('{"deployment":"' + "x" * (2 * 1024 * 1024) + '"}')
    context = repair._prior_report_context(str(prior), tmp_path)
    assert context["error"] == "prior_report_too_large"
    assert len(context["content"]) == 16000
    assert "continuation" not in context
    prior.write_text('["not a report"]')
    assert repair._prior_report_context(str(prior), tmp_path)["error"] == "prior_report_not_object"


def test_queue_reports_future_and_held_work_instead_of_idle(tmp_path):
    cfg = config(tmp_path)
    hold = tmp_path / "HOLD"
    hold.touch()
    cfg["boards"][1]["hold_files"] = [str(hold)]
    for identifier, due in (("spar", 900), ("sawm", 50)):
        write_json(tmp_path / f"repairs/{identifier}/job.json", {
            "status": "queued", "next_attempt_at": due})
    assert next_job(cfg, 100) is None
    result = repair.queue_status(cfg, 100)
    assert result["status"] == "waiting"
    assert result["next_attempt_at"] == 900
    assert result["waiting"] == [{"board_id": "spar", "next_attempt_at": 900}]
    assert result["held"] == [{"board_id": "sawm", "next_attempt_at": 50}]


def test_pythonpath_overlay_is_not_a_pending_runtime_update(tmp_path, monkeypatch):
    release = tmp_path / "release"
    release.mkdir()
    loaded = Path(repair.__file__).resolve().parents[3]
    monkeypatch.setenv("PYTHONPATH", f"{loaded}:{release}")
    assert not repair.runtime_update_pending({"runtime_release": str(release)})
    assert repair.runtime_update_pending({"runtime_release": str(tmp_path / "next")})


def test_dispatcher_finishes_job_before_adopting_staged_release(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    for board in cfg["boards"]:
        board["probe"] = {"argv": ["probe"]}
    cfg["runtime_release"] = str(Path(repair.__file__).resolve().parents[3])
    assert not repair.runtime_update_pending(cfg)
    assert not repair.runtime_update_pending({})
    config_path = tmp_path / "config.json"
    write_json(config_path, cfg)
    write_json(tmp_path / "repairs/spar/job.json", {"status": "queued"})
    calls = []
    def run_job(current, board, path):
        calls.append(board["id"])
        assert read_json(tmp_path / "repair-worker.json")["status"] == "running"
        changed = dict(cfg, runtime_release=str(tmp_path / "new-release"))
        write_json(config_path, changed)
        # Updating the on-disk config cannot interrupt the active job.
        assert not repair.runtime_update_pending(current)
        return {"status": "verified_healthy"}
    class Event:
        def is_set(self):
            return False
        def wait(self, seconds):
            pass
        def set(self):
            pass
    monkeypatch.setattr(repair, "run_job", run_job)
    monkeypatch.setattr(repair.threading, "Event", Event)
    monkeypatch.setattr(repair.signal, "signal", lambda *args: None)
    assert repair.main(["run", "--config", str(config_path)]) == 0
    assert calls == ["spar"]
    assert read_json(tmp_path / "repair-worker.json")["status"] == "runtime_update_ready"


def test_doep_local_pass_rearms_blocked_tasks_without_wrapping_owner(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import apply_supervisor_heal

    user_dir = tmp_path / "systemd"
    restarts = []
    real_admit = fleet_heals.admit_native_owner_overlay
    monkeypatch.setattr(
        fleet_heals, "unstall_stale_native_work",
        lambda *a, **k: {
            "status": "skip", "recipe": "unstall_stale_native_work",
            "completion_authority": False, "reason": "quack_attach_token_absent",
        },
    )
    observation = {
        "board_id": "doep",
        "reason_codes": ["board_has_blocked_or_quarantined_tasks"],
        "details": {
            "blocked_task_ids": ["DOEP-044", "DOEP-063"],
            "task_counts": {"blocked": 2, "todo": 23},
            "extra_gate": {"live_owner_unit": "agent-supervisor-doep-v1.service"},
        },
    }
    prior = {
        "recipe": "local_validation_pending_native_admission",
        "results": [
            {"task_id": "DOEP-044", "status": "passed", "completion_authoritative": False},
            {"task_id": "DOEP-063", "status": "passed", "completion_authoritative": False},
        ],
    }
    monkeypatch.setattr(
        fleet_heals, "rearm_locally_validated_blocked_tasks",
        lambda *a, **k: {
            "status": "applied",
            "recipe": "rearm_locally_validated_blocked_tasks",
            "completion_authority": False,
            "completion_authoritative": False,
            "unstalled": [
                {"task_alias": "DOEP-044", "reason": "local_validation_pending_native_admission"},
                {"task_alias": "DOEP-063", "reason": "local_validation_pending_native_admission"},
            ],
            "results": prior["results"],
            "reason": "locally validated blocked tasks rearmed to retrying",
        },
    )
    result = apply_supervisor_heal(
        {"id": "doep", "cwd": str(tmp_path / "board")},
        {"stall_class": "blocked_without_independent_work",
         "observation": observation, "last_action_result": prior},
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["recipe"] == "rearm_locally_validated_blocked_tasks"
    assert result["unstalled"][0]["task_alias"] == "DOEP-044"

    written = real_admit(
        {"id": "doep", "cwd": str(tmp_path / "board")},
        observation,
        restart_unit=lambda unit: restarts.append(unit),
        systemd_user_dir=user_dir,
    )
    assert written["status"] == "skip"
    assert written["completion_authority"] is False
    assert written["reason"] == "overlay_first_wrap_disabled_mixed_package"
    assert restarts == []
    skipped = real_admit(
        {"id": "spar", "cwd": str(tmp_path)},
        {"details": {"extra_gate": {"live_owner_unit": "ipfs-taskboard-spar-supervisor.service"}}},
        systemd_user_dir=user_dir,
    )
    assert skipped["reason"] == "retain_owner_not_rewrapped"


def test_overlay_sys_path_stays_first_after_sealed_insert(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue.overlay_sys_path import (
        OverlayFirstPath, pin_overlay_sys_path,
    )
    overlay = tmp_path / "overlay"
    sealed = tmp_path / "sealed"
    overlay.mkdir()
    sealed.mkdir()
    path = OverlayFirstPath(["/usr/lib/python3", str(sealed)], overlay=str(overlay))
    path.insert(0, str(sealed / "external" / "ipfs_accelerate"))
    path.insert(0, str(sealed))
    assert path[0] == str(overlay.resolve())
    monkeypatch.setattr("sys.path", ["/usr/lib/python3"])
    pinned = pin_overlay_sys_path(str(overlay))
    import sys
    assert sys.path[0] == pinned
    sys.path.insert(0, str(sealed))
    assert sys.path[0] == pinned


def test_rearm_locally_validated_blocked_does_not_admit_completion(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        rearm_locally_validated_blocked_tasks,
    )

    class Result:
        changed = True
        completion_authority = False

    class Source:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return False
        def rearm_blocked_task(self, task_id, receipt=None):
            assert receipt["completion_authoritative"] is False
            assert receipt["operation"] == "local_validation_pending_native_admission"
            return Result()

    monkeypatch.setattr(
        fleet_heals, "_inventory_board",
        lambda board: {"quack_endpoint": "quack:127.0.0.1:27942"},
    )
    monkeypatch.setattr(
        fleet_heals, "_owner_transport_env",
        lambda inventory: {
            "IPFS_ACCELERATE_AGENT_QUACK_TOKEN": "test-token-value",
            "IPFS_ACCELERATE_AGENT_STATE_STORE_ID": "doep-v1-r5",
        },
    )
    monkeypatch.setattr(fleet_heals, "_open_task_source", lambda endpoint, owner_id: Source())
    result = rearm_locally_validated_blocked_tasks(
        {"id": "doep", "cwd": str(tmp_path)},
        {"details": {"blocked_task_ids": ["DOEP-044", "DOEP-063"]}},
        [
            {"task_id": "DOEP-044", "status": "passed", "completion_authoritative": False},
            {"task_id": "DOEP-063", "status": "passed", "completion_authoritative": False},
        ],
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["completion_authoritative"] is False
    assert {item["task_alias"] for item in result["unstalled"]} == {"DOEP-044", "DOEP-063"}


def test_build_server_accepts_sealed_extra_gate_kwargs():
    import inspect
    from ipfs_accelerate_py.agent_supervisor.runtime.quack_state_server import (
        QuackStateServer,
        build_server,
    )
    params = inspect.signature(build_server).parameters
    assert "repository_root" in params
    assert "allow_legacy_board_unstall" in params
    assert hasattr(QuackStateServer, "configure_database_status_before_start")
    assert hasattr(QuackStateServer, "issue_typed_client_grant_record")
    assert hasattr(QuackStateServer, "bind_database_status_scope")


def test_extra_gate_recursion_heal_unstalls_for_native_admission(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import apply_supervisor_heal

    monkeypatch.setattr(
        fleet_heals, "collapse_extra_gate_recursion",
        lambda *a, **k: {
            "status": "skip", "recipe": "collapse_extra_gate_recursion",
            "completion_authority": False, "reason": "heal_overlay_pythonpath_already_bound",
        },
    )
    monkeypatch.setattr(
        fleet_heals, "unstall_stale_native_work",
        lambda *a, **k: {
            "status": "applied", "recipe": "unstall_stale_native_work",
            "completion_authority": False,
            "unstalled": [{"task_alias": "DOEP-044", "reason": "false_terminal_blocked_supervisor_bug"}],
            "reason": "stale in_progress or false-terminal blocked tasks rearmed; native extra-gate lanes admit",
        },
    )
    result = apply_supervisor_heal(
        {"id": "doep", "cwd": str(tmp_path)},
        {
            "stall_class": "extra_gate_recursion",
            "observation": {
                "reason_codes": ["extra_gate_recursion_sealed_package"],
                "details": {"task_counts": {"blocked": 2}, "blocked_task_ids": ["DOEP-044"]},
            },
        },
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["recipe"] == "unstall_stale_native_work"
    assert "native extra-gate lanes admit" in result["reason"]


def test_sawm_in_progress_binds_overlay_pythonpath_without_wrapping(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import apply_supervisor_heal

    monkeypatch.setattr(
        fleet_heals, "unstall_stale_native_work",
        lambda *a, **k: {
            "status": "skip", "recipe": "unstall_stale_native_work",
            "completion_authority": False, "reason": "quack_attach_token_absent",
        },
    )
    monkeypatch.setattr(
        fleet_heals, "collapse_extra_gate_recursion",
        lambda *a, **k: {
            "status": "applied",
            "recipe": "collapse_extra_gate_recursion",
            "completion_authority": False,
            "restarted": False,
            "reason": "one exclusive owner; overlay PYTHONPATH bound; competing extra-gate not started",
        },
    )
    result = apply_supervisor_heal(
        {"id": "sawm", "cwd": str(tmp_path)},
        {
            "stall_class": "in_progress_awaiting_effect",
            "observation": {
                "reason_codes": ["extra_gate_recursion_sealed_package"],
                "details": {
                    "task_counts": {"in_progress": 2, "todo": 23, "completed": 20},
                    "extra_gate": {"live_owner_unit": "ipfs-taskboard-sawm-supervisor.service"},
                },
            },
        },
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["recipe"] == "collapse_extra_gate_recursion"
    assert result.get("restarted") is False


def test_collapse_wraps_sawm_bash_execstart_with_overlay_launcher(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        collapse_extra_gate_recursion,
        supervisor_overlay_root,
    )

    user_dir = tmp_path / "systemd"
    starts = []
    reloads = []
    result = collapse_extra_gate_recursion(
        {"id": "sawm", "cwd": str(tmp_path / "board")},
        {
            "board_id": "sawm",
            "details": {
                "extra_gate": {
                    "live_owner_unit": "ipfs-taskboard-sawm-supervisor.service",
                }
            },
        },
        daemon_reload=lambda: reloads.append(True),
        show_unit=lambda _unit: [
            "/bin/bash",
            "/home/barberb/.local/lib/ipfs-taskboard-watchdog/sawm-supervise.sh",
        ],
        start_unit=lambda unit: starts.append(unit),
        systemd_user_dir=user_dir,
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["restarted"] is True
    assert starts == ["ipfs-taskboard-sawm-supervisor.service"]
    text = (
        user_dir / "ipfs-taskboard-sawm-supervisor.service.d" / "82-overlay-launcher.conf"
    ).read_text()
    overlay = supervisor_overlay_root()
    assert "sawm_supervise_with_heal_overlay.sh" in text
    assert overlay in text
    skipped = collapse_extra_gate_recursion(
        {"id": "spar", "cwd": str(tmp_path)},
        {"details": {"extra_gate": {"live_owner_unit": "ipfs-taskboard-spar-supervisor.service"}}},
        systemd_user_dir=user_dir,
    )
    assert skipped["reason"] == "retain_owner_not_rewrapped"
    overlay_script = str(
        Path(overlay)
        / "ipfs_accelerate_py/agent_supervisor/rescue/sawm_supervise_with_heal_overlay.sh"
    )
    already = collapse_extra_gate_recursion(
        {"id": "sawm", "cwd": str(tmp_path / "board")},
        {
            "board_id": "sawm",
            "details": {
                "extra_gate": {
                    "live_owner_unit": "ipfs-taskboard-sawm-supervisor.service",
                }
            },
        },
        daemon_reload=lambda: None,
        show_unit=lambda _unit: ["/bin/bash", overlay_script, overlay, str(tmp_path / "board")],
        start_unit=lambda unit: starts.append(f"again:{unit}"),
        systemd_user_dir=user_dir,
    )
    assert already["reason"] == "heal_overlay_pythonpath_already_bound"
    assert (
        user_dir / "ipfs-taskboard-sawm-supervisor.service.d" / "82-overlay-launcher.conf"
    ).is_file()


def test_collapse_wraps_doep_python_execstart_with_overlay_launcher(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        collapse_extra_gate_recursion,
        supervisor_overlay_root,
    )

    user_dir = tmp_path / "systemd"
    starts = []
    result = collapse_extra_gate_recursion(
        {"id": "doep", "cwd": str(tmp_path / "board")},
        {
            "board_id": "doep",
            "details": {
                "extra_gate": {
                    "live_owner_unit": "agent-supervisor-doep-v1.service",
                }
            },
        },
        daemon_reload=lambda: None,
        show_unit=lambda _unit: [
            "/usr/bin/python3",
            "-P",
            "scripts/ops/agent_supervisor/direct_objective_event_driven_planning_handoff.py",
        ],
        start_unit=lambda unit: starts.append(unit),
        systemd_user_dir=user_dir,
    )
    assert result["status"] == "skip"
    assert result["reason"] == "native_owner_no_overlay_wrap"
    assert starts == []


def test_collapse_recycles_live_doep_extra_gate_onto_overlay_launcher(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        collapse_extra_gate_recursion,
        supervisor_overlay_root,
    )

    overlay = supervisor_overlay_root()
    user_dir = tmp_path / "systemd"
    dropin = user_dir / "agent-supervisor-doep-v1.service.d"
    dropin.mkdir(parents=True)
    (dropin / "80-overlay-pythonpath.conf").write_text(
        "[Service]\n"
        f"Environment=PYTHONPATH={overlay}\n"
        "TimeoutStopSec=180\n"
    )
    launcher = (
        f"{overlay}/ipfs_accelerate_py/agent_supervisor/rescue/"
        "sealed_board_supervisor_launch.py"
    )
    (dropin / "82-overlay-launcher.conf").write_text(
        "[Service]\n"
        "ExecStart=\n"
        f"ExecStart=/usr/bin/python3 -P {launcher} --overlay {overlay} "
        f"--source-root {tmp_path / 'board'} -- "
        "scripts/ops/agent_supervisor/direct_objective_event_driven_planning_handoff.py\n"
    )
    restarts = []
    result = collapse_extra_gate_recursion(
        {"id": "doep", "cwd": str(tmp_path / "board")},
        {
            "board_id": "doep",
            "details": {
                "extra_gate": {
                    "live_owner_unit": "agent-supervisor-doep-v1.service",
                }
            },
        },
        daemon_reload=lambda: None,
        show_unit=lambda _unit: [
            "/usr/bin/python3",
            "-P",
            launcher,
            "--overlay",
            overlay,
            "--source-root",
            str(tmp_path / "board"),
            "--",
            "scripts/ops/agent_supervisor/direct_objective_event_driven_planning_handoff.py",
        ],
        live_argv=lambda _unit: [
            "/usr/bin/python3",
            "-P",
            "scripts/ops/agent_supervisor/direct_objective_event_driven_planning_handoff.py",
            "run",
        ],
        restart_unit=lambda unit: restarts.append(unit),
        systemd_user_dir=user_dir,
    )
    assert result["status"] == "skip"
    assert result["reason"] == "heal_overlay_pythonpath_already_bound"
    assert result["completion_authority"] is False
    assert restarts == []


def test_ready_owner_missing_lanes_relaunches_same_unit(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import apply_supervisor_heal

    original_relaunch = fleet_heals.relaunch_native_lanes_on_ready_owner
    monkeypatch.setattr(fleet_heals, "_extra_gate_ready", lambda *_a, **_k: False)
    monkeypatch.setattr(
        fleet_heals, "attach_native_lanes",
        lambda *a, **k: {"status": "skip", "supervisors": 0, "daemons": 0, "recipe": "attach_native_lanes"},
    )
    monkeypatch.setattr(
        fleet_heals, "collapse_extra_gate_recursion",
        lambda *a, **k: {
            "status": "skip",
            "recipe": "collapse_extra_gate_recursion",
            "reason": "heal_overlay_pythonpath_already_bound",
            "completion_authority": False,
        },
    )
    dumps = []
    monkeypatch.setattr(
        fleet_heals, "run_board_dump_stop_repair_import_start",
        lambda *a, **k: dumps.append(True) or {
            "status": "applied",
            "recipe": "dump_stop_repair_import_start",
            "completion_authority": False,
            "completion_authoritative": False,
            "unstalled": [],
            "problems": ["missing_lanes"],
            "started": True,
            "reason": "dumped, stopped supervisor, repaired from problems, imported, started supervisor",
        },
    )
    restarts = []
    monkeypatch.setattr(
        fleet_heals, "relaunch_native_lanes_on_ready_owner",
        lambda board, observation, state, **k: (
            restarts.append(str(board.get("id"))) or {
                "status": "applied",
                "recipe": "relaunch_native_lanes_on_ready_owner",
                "completion_authority": False,
                "reason": "exclusive extra-gate is ready; sealed launch is restarted so lane supervisors attach without a second owner",
            }
        ),
    )
    result = apply_supervisor_heal(
        {"id": "sawm", "cwd": str(tmp_path)},
        {
            "stall_class": "ready_owner_missing_lanes",
            "observation": {
                "details": {
                    "owner_ready": True,
                    "extra_gate": {"live_owner_unit": "ipfs-taskboard-sawm-supervisor.service"},
                    "lanes": [{"lane": 0, "supervisor": {}, "daemon": {}}],
                }
            },
        },
    )
    assert result["completion_authority"] is False
    assert dumps == []
    assert result["recipe"] in {
        "attach_native_lanes",
        "relaunch_native_lanes_on_ready_owner",
        "ready_owner_waiting_for_lane_attach",
        "collapse_extra_gate_recursion",
    }
    skipped = original_relaunch(
        {"id": "spar"},
        {"details": {"extra_gate": {"live_owner_unit": "ipfs-taskboard-spar-supervisor.service"}}},
        {},
        restart_unit=lambda unit: restarts.append(unit),
    )
    assert skipped["reason"] == "retain_owner_not_rewrapped"
    assert "ipfs-taskboard-spar-supervisor.service" not in restarts
    waiting = original_relaunch(
        {"id": "sawm", "cooldown_seconds": 180},
        {"details": {"extra_gate": {"live_owner_unit": "ipfs-taskboard-sawm-supervisor.service"}}},
        {
            "last_action_result": {
                "recipe": "relaunch_native_lanes_on_ready_owner",
                "status": "applied",
                "applied_at": time.time(),
            },
            "last_action_at": time.time(),
        },
        restart_unit=lambda unit: restarts.append(unit),
    )
    assert waiting["reason"] == "lane_relaunch_already_recorded"
    assert waiting.get("applied_at")
    retried = original_relaunch(
        {"id": "sawm", "cooldown_seconds": 180},
        {"details": {"extra_gate": {"live_owner_unit": "ipfs-taskboard-sawm-supervisor.service"}}},
        {
            "last_action_result": {
                "recipe": "relaunch_native_lanes_on_ready_owner",
                "reason": "lane_relaunch_already_recorded",
            },
            "last_action_at": time.time(),
        },
        restart_unit=lambda unit: restarts.append(unit),
    )
    assert retried["status"] == "applied"
    assert retried.get("applied_at")
    waiting_ready = original_relaunch(
        {"id": "sawm", "cooldown_seconds": 180},
        {
            "details": {
                "owner_ready": True,
                "extra_gate": {"live_owner_unit": "ipfs-taskboard-sawm-supervisor.service"},
            }
        },
        {},
        restart_unit=lambda unit: restarts.append(unit),
    )
    assert waiting_ready["recipe"] == "ready_owner_waiting_for_lane_attach"
    assert waiting_ready["status"] == "wait"


def test_owner_missing_binds_overlay_launcher_before_dump_stop(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import apply_supervisor_heal

    monkeypatch.setattr(
        fleet_heals, "collapse_extra_gate_recursion",
        lambda *a, **k: {
            "status": "applied",
            "recipe": "collapse_extra_gate_recursion",
            "completion_authority": False,
            "restarted": True,
            "reason": "one exclusive owner; overlay launcher bound so leftover retrying and live schema serve in place",
        },
    )
    dumps = []
    monkeypatch.setattr(
        fleet_heals, "run_board_dump_stop_repair_import_start",
        lambda *a, **k: dumps.append(True) or {"status": "skip"},
    )
    result = apply_supervisor_heal(
        {"id": "sawm", "cwd": str(tmp_path)},
        {
            "stall_class": "owner_missing",
            "observation": {
                "details": {
                    "extra_gate": {"live_owner_unit": "ipfs-taskboard-sawm-supervisor.service"},
                }
            },
        },
    )
    assert result["status"] == "applied"
    assert result["recipe"] == "collapse_extra_gate_recursion"
    assert result["completion_authority"] is False
    assert dumps == []


def test_wrap_python_execstart_injects_heal_overlay_once():
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import wrap_python_execstart

    overlay = "/overlay"
    wrapped = wrap_python_execstart(
        ["/usr/bin/python3", "-P", "state-owner.py", "state-owner"],
        overlay=overlay, source_root="/board",
    )
    assert wrapped[2].endswith("sealed_board_supervisor_launch.py")
    assert "--overlay" in wrapped and overlay in wrapped
    assert wrapped[-2:] == ["state-owner.py", "state-owner"]
    again = wrap_python_execstart(wrapped, overlay=overlay, source_root="/board")
    assert again == wrapped


def test_collapse_extra_gate_recursion_binds_live_unit_not_inventory(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.rescue.fleet_heals import (
        apply_supervisor_heal,
        collapse_extra_gate_recursion,
    )

    user_dir = tmp_path / "systemd"
    dropin_dir = user_dir / "pctdd-g9-quack-owner.service.d"
    dropin_dir.mkdir(parents=True)
    (dropin_dir / "81-supervisor-heal-overlay.conf").write_text("ExecStart=/broken\n")
    reloads = []
    result = collapse_extra_gate_recursion(
        {"id": "pctdd", "cwd": str(tmp_path / "board")},
        {
            "board_id": "pctdd",
            "details": {
                "extra_gate": {
                    "live_owner_unit": "pctdd-g9-quack-owner.service",
                    "inventory_owner_unit": "ipfs-accelerate-pctdd-g9-watchdog.service",
                    "heal_overlay": False,
                }
            },
        },
        daemon_reload=lambda: reloads.append(True),
        systemd_user_dir=user_dir,
    )
    assert result["status"] == "applied"
    assert result["completion_authority"] is False
    assert result["restarted"] is False
    assert result["live_owner_unit"] == "pctdd-g9-quack-owner.service"
    text = (dropin_dir / "80-overlay-pythonpath.conf").read_text()
    assert "PYTHONPATH=" in text
    assert not (dropin_dir / "81-supervisor-heal-overlay.conf").exists()
    assert reloads == [True]

    skipped = apply_supervisor_heal(
        {"id": "spar", "cwd": str(tmp_path)},
        {
            "stall_class": "extra_gate_recursion",
            "observation": {
                "board_id": "spar",
                "details": {"extra_gate": {"live_owner_unit": "ipfs-taskboard-spar-supervisor.service"}},
            },
        },
    )
    assert skipped["status"] == "wait"
    assert skipped["completion_authority"] is False
    assert skipped["reason"] == "retain_owner_not_rewrapped"


@pytest.mark.parametrize("invalid", [None, False, True, 0, -1, 1.5, "3"])
def test_invalid_board_repair_budget_cannot_mutate_any_queue(tmp_path, invalid):
    cfg = config(tmp_path)
    cfg["boards"][1]["max_repair_attempts"] = invalid
    path = tmp_path / "repairs/spar/job.json"
    write_json(path, {"status": "queued", "attempts": 3, "next_attempt_at": 9000})
    before = path.read_bytes()
    incident = tmp_path / "incident.json"
    write_json(incident, {"board_id": "spar"})
    operations = [lambda: next_job(cfg, 100), lambda: enqueue(cfg, incident),
                  lambda: repair.queue_status(cfg, 100),
                  lambda: repair.reconcile_queued_jobs(cfg, 100),
                  lambda: repair.run_job(cfg, cfg["boards"][0], path)]
    for operation in operations:
        with pytest.raises(ValueError, match="max_repair_attempts must be a positive integer"):
            operation()
        assert path.read_bytes() == before
        assert not (tmp_path / "repairs/sawm").exists()


def test_finite_repair_budget_escalates_without_starving_other_boards(tmp_path):
    cfg = config(tmp_path)
    cfg["boards"][0]["max_repair_attempts"] = 3
    path = tmp_path / "repairs/spar/job.json"
    job = {"status": "queued", "attempts": 2, "last_started_at": 1,
           "queued_at": 1, "next_attempt_at": 0, "history": [{"attempt": 1}]}
    write_json(path, job)
    assert next_job(cfg, 100)[0]["id"] == "spar"
    job.update(attempts=3, next_attempt_at=9000, repair_route="codex_exec")
    write_json(path, job)
    other = tmp_path / "repairs/sawm/job.json"
    write_json(other, {"status": "queued", "attempts": 1000, "next_attempt_at": 0})
    assert next_job(cfg, 100)[0]["id"] == "sawm"  # No implicit cap on existing boards.
    current = read_json(path)
    assert current["status"] == "escalated"
    assert current["escalation_reason"] == "repair_budget_exhausted"
    assert {key: current[key] for key in job if key != "status"} == {
        key: value for key, value in job.items() if key != "status"}
    write_json(other, {"status": "verified_healthy"})
    status = repair.queue_status(cfg, 100)
    assert status["status"] == "escalated"
    assert status["escalated"][0]["max_repair_attempts"] == 3
    incident = tmp_path / "incident.json"
    write_json(incident, {"board_id": "spar", "signature": "different symptom"})
    assert enqueue(cfg, incident)["reason"] == "repair_budget_exhausted"
    assert read_json(path)["attempts"] == 3
    assert read_json(path)["next_attempt_at"] == 9000


@pytest.mark.parametrize("attempts", [3, True, None, -1, "3"])
def test_direct_repair_call_cannot_bypass_configured_budget(tmp_path, monkeypatch, attempts):
    cfg = config(tmp_path)
    cfg["boards"][0]["max_repair_attempts"] = 3
    # A stale uncapped board copy is rejected before any budget or effect.
    board = {key: value for key, value in cfg["boards"][0].items() if key != "max_repair_attempts"}
    path = tmp_path / "repairs/spar/job.json"
    write_json(path, {"status": "queued", "attempts": attempts, "next_attempt_at": 9876})
    monkeypatch.setattr(repair, "command", lambda *a, **kw: pytest.fail("native command after budget denial"))
    monkeypatch.setattr(repair.subprocess, "Popen", lambda *a, **kw: pytest.fail("coding call after budget denial"))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="authorization must use the original configured board"):
        repair.run_job(cfg, board, path)
    assert path.read_bytes() == before
    # The actual configured board independently exercises the unchanged cap.
    result = repair.run_job(cfg, cfg["boards"][0], path)
    assert result["status"] == "escalated"
    assert result["reason"] == ("repair_budget_exhausted" if type(attempts) is int and attempts >= 3
                                else "repair_budget_unknown")
    assert read_json(path)["attempts"] == attempts
    assert read_json(path)["next_attempt_at"] == 9876


def test_running_final_repair_is_observed_without_superseding_it(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    cfg["boards"][0]["max_repair_attempts"] = 3
    path = tmp_path / "repairs/spar/job.json"
    write_json(path, {"status": "running", "attempts": 3, "next_attempt_at": 0,
                      "repair_route": repair.LLM_ROUTER_ROUTE, "repair_workspace": str(tmp_path)})
    before = path.read_bytes()
    assert next_job(cfg, 100)[0]["id"] == "spar"
    monkeypatch.setattr(repair, "command", lambda *a, **kw: {"returncode": 0, "stdout": "active"})
    monkeypatch.setattr(repair.subprocess, "Popen", lambda *a, **kw: pytest.fail("duplicate final coding call"))
    assert repair.run_job(cfg, cfg["boards"][0], path)["status"] == "existing_repair_job_running"
    assert path.read_bytes() == before
    monkeypatch.setattr(repair, "command", lambda *a, **kw: {"returncode": 3, "stdout": "inactive"})
    assert repair.run_job(cfg, cfg["boards"][0], path)["reason"] == "repair_budget_exhausted"
    assert read_json(path)["attempts"] == 3


def test_short_provider_failure_consumes_finite_budget_and_final_call_escalates(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    cfg["repair_worker"]["argv"] = ["codex", "exec"]
    cfg["boards"][0].update(max_repair_attempts=2, probe={"argv": ["probe"]})
    board = cfg["boards"][0]
    path = tmp_path / "repairs/spar/job.json"
    write_json(path, {"status": "queued", "attempts": 1, "last_started_at": 1000,
        "finished_at": 1010, "returncode": 1, "next_attempt_at": 9000,
        "latest_incident": {"observation": {"health": "stalled", "reason_codes": ["no_task_progress"]}}})
    monkeypatch.setattr(repair.time, "time", lambda: 2000)
    monkeypatch.setattr(repair, "_launch_preflight", lambda *a: None)
    monkeypatch.setattr(repair, "_storage_preflight", lambda *a: None)
    monkeypatch.setattr(repair, "_repair_temporary_directory", lambda *a: tmp_path)
    sample = {"board_id": "spar", "health": "healthy", "busy": False, "reason_codes": []}
    def command(spec, **kwargs):
        return ({"returncode": 3, "stdout": "inactive"} if spec["argv"][0] == "systemctl"
                else {"returncode": 0, "stdout": json.dumps(sample)})
    calls = []
    class Process:
        def __init__(self, *args, **kwargs):
            calls.append(args)
            assert read_json(path)["attempts"] == 2
        def wait(self, timeout):
            return 0
    monkeypatch.setattr(repair, "command", command)
    monkeypatch.setattr(repair.subprocess, "Popen", Process)
    assert repair.run_job(cfg, board, path)["status"] == "escalated"
    current = read_json(path)
    assert len(calls) == 1 and current["attempts"] == 2
    assert current["escalation_reason"] == "repair_budget_exhausted"
    assert current["next_attempt_at"] >= 2300
    assert Path(current["report_path"]).name.startswith("report-2000-2")
    assert next_job(cfg, 30000) is None
    assert repair.run_job(cfg, board, path)["status"] == "escalated"
    assert len(calls) == 1


def test_exhausted_repair_can_verify_recovery_without_replenishing_budget(tmp_path):
    cfg = config(tmp_path)
    board = cfg["boards"][0]
    board.update(max_repair_attempts=3, probe={"argv": ["probe"]})
    path = tmp_path / "repairs/spar/job.json"
    before = {"board_id": "spar", "health": "degraded", "details": {
        "authenticated_task_observation": False, "source_heads": {".": "old"}}}
    sample = {"board_id": "spar", "health": "healthy", "busy": False,
        "completion_candidate": False, "details": {"authenticated_task_observation": True,
        "source_heads": {".": "new"}, "task_counts": {"completed": 1}}}
    write_json(path, {"status": "escalated", "escalation_reason": "repair_budget_exhausted",
        "max_repair_attempts": 3, "attempts": 3, "last_started_at": 1000,
        "finished_at": 1500, "next_attempt_at": 9000, "latest_probe": before,
        "latest_incident": {"observation": before}})
    write_json(tmp_path / "spar/state.json", {"board_id": "spar", "health": "healthy",
        "observed_at": 1900, "observation": sample})
    result = repair.reconcile_queued_jobs(cfg, 2000, runner=lambda *a, **kw: {
        "returncode": 0, "stdout": json.dumps(sample)})
    assert result == [{"board_id": "spar", "status": "verified_healthy"}]
    current = read_json(path)
    assert current["verification"]["verified"] is True
    assert current["status"] == "verified_healthy" and current["attempts"] == 3
    incident = tmp_path / "incident.json"
    write_json(incident, {"board_id": "spar", "signature": "later incident"})
    assert enqueue(cfg, incident)["reason"] == "repair_budget_exhausted"
    assert read_json(path)["attempts"] == 3


def test_source_successor_does_not_rearm_exhausted_coding_budget(tmp_path):
    cfg = config(tmp_path)
    board = cfg["boards"][0]
    board.update(max_repair_attempts=3, probe={"argv": ["probe"]})
    path = tmp_path / "repairs/spar/job.json"
    def sample(head):
        return {"board_id": "spar", "health": "blocked", "busy": True,
            "details": {"authenticated_task_observation": True,
                        "source_heads": {".": head}, "task_counts": {"completed": 0}}}
    write_json(path, {"status": "escalated", "escalation_reason": "repair_budget_exhausted",
        "max_repair_attempts": 3, "attempts": 3, "last_started_at": 1000,
        "finished_at": 1500, "next_attempt_at": 9000, "latest_probe": sample("old"),
        "latest_incident": {"observation": sample("old")}})
    write_json(tmp_path / "spar/state.json", {"board_id": "spar", "health": "blocked",
        "observed_at": 1900, "observation": sample("new")})
    result = repair.reconcile_queued_jobs(cfg, 2000, runner=lambda *a, **kw: {
        "returncode": 0, "stdout": json.dumps(sample("new"))})
    current = read_json(path)
    assert result[0]["reason"] == "repair_budget_exhausted"
    assert current["latest_probe"] == sample("new")
    assert current["status"] == "escalated" and current["attempts"] == 3
    assert current["next_attempt_at"] == 9000
    assert "productive_continuation" not in current
    assert next_job(cfg, 30000) is None



def _diagnostic_repair_case(tmp_path, availability="no_runnable_work"):
    cfg = config(tmp_path)
    board = cfg["boards"][0]
    units = {f"lane-{i}": f"legal-ir-lane-{i}.service" for i in range(4)}
    board.update(max_repair_attempts=3, probe={"argv": ["probe"]},
                 service_fleet_binding={"board_namespace": "legal-ir-autoencoder-v1",
                                        "lanes": units, "max_age_seconds": 180})
    lanes = [{"lane_id": lane, "service": unit, "healthy": True,
              "checked_at_epoch": 1000, "native_status_at_epoch": 1000,
              "native_daemon_pid_alive": True, "active": False,
              "ready_count": 0, "selectable_ready_count": 0, "global_ready_count": 0,
              "blocked_count": 0, "waiting_count": 0, "task_count": 1, "completed_count": 1}
             for lane, unit in units.items()]
    if availability == "runnable_work":
        lanes[0].update(ready_count=1, selectable_ready_count=1, task_count=2)
    if availability == "dependency_wait":
        lanes[0].update(waiting_count=1, task_count=2)
    sample = {"board_id": "spar", "health": "blocked" if availability == "dependency_wait" else "healthy",
        "busy": False, "complete": False, "completion_candidate": False,
        "reason_codes": ["external_dependency_wait"] if availability == "dependency_wait" else [],
        "details": {"completion_authority": False, "authenticated_task_observation": False,
            "service_fleet": {"schema": "service-fleet-diagnostic/v1", "checked_at_epoch": 1000,
                "completion_authority": False, "board_namespace": "legal-ir-autoencoder-v1",
                "work_availability": availability, "lanes": lanes}}}
    return cfg, board, sample


@pytest.mark.parametrize("availability", ["no_runnable_work", "runnable_work"])
@pytest.mark.parametrize("attempts", [0, 3])
def test_diagnostic_fleet_recovery_retires_queue_without_native_authority(tmp_path, monkeypatch, availability, attempts):
    cfg, board, sample = _diagnostic_repair_case(tmp_path, availability)
    baseline = json.loads(json.dumps(sample))
    if availability == "runnable_work":
        baseline["details"]["service_fleet"]["lanes"][0]["completed_count"] = 0
    baseline.update(health="stalled", reason_codes=["no_task_progress"])
    path = tmp_path / "repairs/spar/job.json"
    write_json(path, {"status": "queued" if attempts == 0 else "escalated", "attempts": attempts,
        "max_repair_attempts": 3, "escalation_reason": "repair_budget_exhausted",
        "next_attempt_at": 9000, "latest_incident": {"observation": baseline}})
    write_json(tmp_path / "spar/state.json", {"board_id": "spar", "observed_at": 1000,
                                             "health": sample["health"], "observation": sample})
    monkeypatch.setattr(repair.time, "time", lambda: 1001)
    calls = []
    def runner(*args, **kwargs):
        calls.append(args)
        return {"returncode": 0, "stdout": json.dumps(sample)}
    assert repair.reconcile_queued_jobs(cfg, 1000, runner=runner) == [
        {"board_id": "spar", "status": "verified_healthy"}]
    current = read_json(path)
    assert len(calls) == 1 and current["attempts"] == attempts
    proof = current["verification"]
    assert proof["verified"] is True and proof["reason"] == "service_fleet_runtime_verified"
    assert proof["scope"] == "service_fleet_diagnostic_runtime"
    assert proof["work_availability"] == availability
    assert all(proof[k] is False for k in ["native_admission", "task_completion_authority",
        "goal_completion_authority", "completion_authority", "complete"])
    assert sample["details"]["authenticated_task_observation"] is False


@pytest.mark.parametrize("invalid", ["stale", "unit", "authority", "missing", "false_completion", "missing_pid", "dead_pid"])
def test_invalid_diagnostic_report_never_falls_back_to_generic_health(tmp_path, monkeypatch, invalid):
    _, board, sample = _diagnostic_repair_case(tmp_path)
    if invalid == "stale": sample["details"]["service_fleet"]["checked_at_epoch"] = 1
    if invalid == "unit": sample["details"]["service_fleet"]["lanes"][0]["service"] = "foreign.service"
    if invalid == "authority": sample["details"]["completion_authority"] = True
    if invalid == "missing": sample["details"].pop("service_fleet")
    if invalid == "false_completion": sample["complete"] = True
    if invalid == "missing_pid": sample["details"]["service_fleet"]["lanes"][0].pop("native_daemon_pid_alive")
    if invalid == "dead_pid": sample["details"]["service_fleet"]["lanes"][0]["native_daemon_pid_alive"] = False
    monkeypatch.setattr(repair.time, "time", lambda: 1000)
    result = repair.verify_job_recovery(board, {"observation": {"health": "degraded"}}, sample, tmp_path)
    assert result["verified"] is False
    assert result["reason"] == "service_fleet_runtime_not_verified"
    assert result["completion_authority"] is False


def test_diagnostic_dependency_wait_pauses_only_current_bound_report(tmp_path, monkeypatch):
    cfg, board, sample = _diagnostic_repair_case(tmp_path, "dependency_wait")
    path = tmp_path / "repairs/spar/job.json"
    job = {"status": "queued", "attempts": 2, "next_attempt_at": 9000}
    write_json(path, job)
    write_json(tmp_path / "spar/state.json", {"board_id": "spar", "observed_at": 1000,
        "health": "blocked", "stall_class": "external_dependency_wait", "observation": sample})
    monkeypatch.setattr(repair.time, "time", lambda: 1000)
    assert repair.board_wait_stall(cfg, "spar") == "external_dependency_wait"
    monkeypatch.setattr(repair, "command", lambda *a, **kw: pytest.fail("coding/probe command in bound wait"))
    result = repair.run_job(cfg, board, path)
    assert result["status"] == "retired_wait"
    assert read_json(path)["attempts"] == 2 and read_json(path)["next_attempt_at"] == 9000
    proof = repair.verify_job_recovery(board, {}, sample, tmp_path)
    assert proof["verified"] is False and proof["wait"] is True
    # A stale cached class cannot pause this diagnostic profile indefinitely.
    monkeypatch.setattr(repair.time, "time", lambda: 1300)
    assert repair.board_wait_stall(cfg, "spar") is None
    write_json(path, job)
    assert next_job(cfg, 10000)[0]["id"] == "spar"


def test_direct_repair_rechecks_diagnostic_runtime_before_coding(tmp_path, monkeypatch):
    cfg, board, sample = _diagnostic_repair_case(tmp_path)
    cfg["repair_worker"]["argv"] = ["codex", "exec"]
    path = tmp_path / "repairs/spar/job.json"
    write_json(path, {"status": "queued", "attempts": 0, "next_attempt_at": 9000})
    monkeypatch.setattr(repair.time, "time", lambda: 1001)
    monkeypatch.setattr(repair, "_launch_preflight", lambda *a: None)
    monkeypatch.setattr(repair, "_storage_preflight", lambda *a: None)
    monkeypatch.setattr(repair, "_repair_temporary_directory", lambda *a: tmp_path)
    def command(spec, **kwargs):
        return ({"returncode": 3, "stdout": "inactive"} if spec["argv"][0] == "systemctl"
                else {"returncode": 0, "stdout": json.dumps(sample)})
    monkeypatch.setattr(repair, "command", command)
    monkeypatch.setattr(repair.subprocess, "Popen", lambda *a, **kw: pytest.fail("healthy runtime needs no coding call"))
    assert repair.run_job(cfg, board, path)["status"] == "verified_healthy"
    assert read_json(path)["attempts"] == 0
    assert read_json(path)["verification"]["completion_authority"] is False


@pytest.mark.parametrize("availability", ["no_runnable_work", "dependency_wait", "invalid"])
def test_coding_exit_uses_fresh_diagnostic_report_not_exitcode(tmp_path, monkeypatch, availability):
    # A coding exit now reaches health verification only after independent
    # validation, adoption, lease closure and the bootstrap receipt. Their
    # negative controls live in test_agent_supervisor_candidate_dispatch.
    cfg, board, sample = _diagnostic_repair_case(tmp_path,
        "no_runnable_work" if availability == "invalid" else availability)
    path = tmp_path / "repairs/spar/job.json"
    token = "a" * 32
    write_json(path, {"board_id": board["id"], "status": "adopted_pending_probe", "attempts": 1,
        "repair_unit_token": token,
        "latest_incident": {"observation": {"health": "stalled", "reason_codes": ["no_task_progress"]}}})
    if availability == "invalid":
        sample["details"]["service_fleet"]["lanes"][0]["service"] = "foreign.service"
    monkeypatch.setattr(repair.time, "time", lambda: 1001)
    monkeypatch.setattr(repair, "_candidate_bootstrap_closed", lambda *a: True)
    monkeypatch.setattr(repair, "_retired_reconciliation_unit_closed", lambda *a: True)
    probes = []
    def command(spec, **kwargs):
        probes.append(spec)
        return {"returncode": 0, "stdout": json.dumps(sample)}
    monkeypatch.setattr(repair, "command", command)
    monkeypatch.setattr(repair.subprocess, "Popen", lambda *a, **kw: pytest.fail("observer must not recode"))
    result = repair._candidate_finished(cfg, board, path, token, 0)
    current = read_json(path)
    assert len(probes) == 1 and current["attempts"] == 1
    assert current["candidate_last_returncode"] == 0
    if availability == "no_runnable_work":
        assert result["status"] == "verified_healthy"
        assert current["verification"]["verified"] is True
        assert current["verification"]["completion_authority"] is False
    else:
        assert result["status"] == "adopted_pending_probe"
        assert "verification" not in current
        assert repair.next_job(cfg, 10000) is None


@pytest.mark.parametrize("unit", [None, "", "foreign", "foreign.timer", "--all.service",
    "../foreign.service", "a/b.service", "a*.service", "a%u.service", "a service.service", "a\n.service", 3])
def test_invalid_repair_job_unit_refuses_before_queue_or_process_effects(tmp_path, monkeypatch, unit):
    cfg = config(tmp_path)
    cfg["repair_worker"]["job_unit"] = unit
    path = tmp_path / "repairs/spar/job.json"
    write_json(path, {"status": "queued", "attempts": 1, "next_attempt_at": 9000})
    before = path.read_bytes()
    incident = tmp_path / "incident.json"
    write_json(incident, {"board_id": "spar"})
    monkeypatch.setattr(repair, "command", lambda *a, **kw: pytest.fail("command with invalid repair unit"))
    for operation in [lambda: enqueue(cfg, incident), lambda: next_job(cfg, 10000),
        lambda: repair.reconcile_queued_jobs(cfg, 10000), lambda: repair.queue_status(cfg, 10000),
        lambda: repair.should_reclaim_repair_unit(cfg), lambda: repair.run_job(cfg, cfg["boards"][0], path)]:
        with pytest.raises(ValueError, match="job_unit must be a literal service unit"):
            operation()
        assert path.read_bytes() == before


def test_repair_job_unit_default_and_reclaim_identity_are_preserved(tmp_path):
    cfg = config(tmp_path)
    assert repair.repair_job_unit(cfg) == "ipfs-taskboard-repair-job.service"
    path = tmp_path / "repairs/spar/job.json"
    write_json(path, {"status": "running", "repair_workspace": "/old/shared/tree"})
    assert repair.should_reclaim_repair_unit(cfg) is True  # Legacy unlabelled jobs use the default.
    cfg["repair_worker"]["job_unit"] = "ipfs-taskboard-legal-ir-repair-job.service"
    assert repair.should_reclaim_repair_unit(cfg) is False  # A foreign unit is not this profile's job.
    job = read_json(path)
    job["repair_job_unit"] = cfg["repair_worker"]["job_unit"]
    write_json(path, job)
    assert repair.should_reclaim_repair_unit(cfg) is True


@pytest.mark.parametrize("configured_unit", [None, "ipfs-taskboard-legal-ir-repair-job.service"])
def test_repair_launch_and_timeout_stop_use_same_configured_unit(tmp_path, monkeypatch, configured_unit):
    cfg = config(tmp_path)
    cfg["repair_worker"].update(argv=["codex", "exec"], timeout_seconds=1)
    if configured_unit is not None: cfg["repair_worker"]["job_unit"] = configured_unit
    unit = configured_unit or "ipfs-taskboard-repair-job.service"
    board = cfg["boards"][0]
    board["probe"] = {"argv": ["probe"]}
    path = tmp_path / "repairs/spar/job.json"
    write_json(path, {"status": "queued", "attempts": 0,
        "latest_incident": {"observation": {"health": "stalled", "reason_codes": ["no_task_progress"]}}})
    monkeypatch.setattr(repair, "_launch_preflight", lambda *a: None)
    monkeypatch.setattr(repair, "_storage_preflight", lambda *a: None)
    monkeypatch.setattr(repair, "_repair_temporary_directory", lambda *a: tmp_path)
    commands, launched = [], []
    def command(spec, **kwargs):
        commands.append(spec["argv"])
        if spec["argv"][0] == "systemctl": return {"returncode": 3, "stdout": "inactive"}
        return {"returncode": 0, "stdout": json.dumps({"board_id": "spar", "health": "unknown"})}
    class Process:
        def __init__(self, argv, **kwargs):
            launched.append(argv)
            self.waits = 0
        def wait(self, timeout):
            self.waits += 1
            if self.waits == 1: raise subprocess.TimeoutExpired("repair", timeout)
            return 0
        def kill(self): pass
    monkeypatch.setattr(repair, "command", command)
    monkeypatch.setattr(repair.subprocess, "Popen", Process)
    assert repair.run_job(cfg, board, path)["returncode"] == 124
    assert commands[0] == ["systemctl", "--user", "is-active", unit]
    assert ["systemctl", "--user", "stop", unit] in commands
    assert f"--unit={unit}" in launched[0]
    assert read_json(path)["repair_job_unit"] == unit


def test_worker_reclaims_only_configured_repair_unit(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    unit = "ipfs-taskboard-legal-ir-repair-job.service"
    cfg["repair_worker"]["job_unit"] = unit
    monkeypatch.setattr(repair, "load_config", lambda *a: cfg)
    monkeypatch.setattr(repair.signal, "signal", lambda *a: None)
    monkeypatch.setattr(repair, "reconcile_queued_jobs", lambda *a: [])
    monkeypatch.setattr(repair, "should_reclaim_repair_unit", lambda *a: True)
    monkeypatch.setattr(repair, "next_job", lambda *a: None)
    monkeypatch.setattr(repair, "queue_status", lambda *a: {"status": "idle"})
    commands = []
    monkeypatch.setattr(repair, "command", lambda spec, **kw: commands.append(spec["argv"]))
    assert repair.main(["run", "--config", str(tmp_path / "config.json"), "--once"]) == 0
    assert commands == [["systemctl", "--user", "stop", unit]]


@pytest.mark.parametrize("change", ["same", "heartbeat", "token_busy_status", "advance", "regress", "advance_with_regression"])
@pytest.mark.parametrize("attempts", [0, 3])
def test_stalled_diagnostic_queue_requires_monotonic_work_before_recovery(tmp_path, monkeypatch, change, attempts):
    cfg, board, sample = _diagnostic_repair_case(tmp_path, "runnable_work")
    baseline = json.loads(json.dumps(sample))
    baseline.update(health="stalled", reason_codes=["no_task_progress"])
    path = tmp_path / "repairs/spar/job.json"
    write_json(path, {"status": "queued", "attempts": attempts, "next_attempt_at": 0,
                      "latest_incident": {"board_id": "spar", "observation": baseline}})
    report = sample["details"]["service_fleet"]
    report["checked_at_epoch"] = 1100
    for lane in report["lanes"]:
        lane.update(checked_at_epoch=1100, native_status_at_epoch=1100)
    if change == "heartbeat":
        sample["progress_token"] = "new-heartbeat-token"
    elif change == "token_busy_status":
        sample.update(progress_token="new-status-token", busy=True)
        report["lanes"][0].update(active=True, status="running")
    elif change == "advance":
        report["lanes"][0]["completed_count"] = 2
    elif change in {"regress", "advance_with_regression"}:
        report["lanes"][1]["completed_count"] = 0
        if change == "advance_with_regression":
            report["lanes"][0]["completed_count"] = 2
    write_json(tmp_path / "spar/state.json", {"board_id": "spar", "health": "healthy",
                                             "observed_at": 1100, "observation": sample})
    monkeypatch.setattr(repair.time, "time", lambda: 1101)
    monkeypatch.setattr(repair.subprocess, "Popen", lambda *a, **k: pytest.fail("reconciliation cannot launch providers"))
    def runner(*args, **kwargs):
        return {"returncode": 0, "stdout": json.dumps(sample)}
    repair.reconcile_queued_jobs(cfg, 1100, runner=runner)
    current = read_json(path)
    expected = "verified_healthy" if change == "advance" else "escalated" if attempts == 3 else "queued"
    assert current["status"] == expected and current["attempts"] == attempts
    if change == "advance":
        assert current["verification"]["completion_authority"] is False
        assert current["verification"]["complete"] is False
    else:
        assert current["latest_incident"]["observation"] == baseline
        selected = next_job(cfg, 1102)
        assert (selected is not None) is (attempts < 3)


@pytest.mark.parametrize("advance", [False, True])
def test_direct_stalled_diagnostic_repair_keeps_queued_work_baseline(tmp_path, monkeypatch, advance):
    cfg, board, sample = _diagnostic_repair_case(tmp_path, "runnable_work")
    cfg["repair_worker"]["argv"] = ["codex", "exec"]
    baseline = json.loads(json.dumps(sample))
    baseline.update(health="stalled", reason_codes=["no_task_progress"])
    if advance:
        sample["details"]["service_fleet"]["lanes"][0]["completed_count"] = 2
    path = tmp_path / "repairs/spar/job.json"
    write_json(path, {"status": "queued", "attempts": 0,
                      "latest_incident": {"board_id": "spar", "observation": baseline}})
    monkeypatch.setattr(repair.time, "time", lambda: 1001)
    preflights = []
    def preflight(*args):
        preflights.append(1)
        return None if len(preflights) == 1 else "focused_test_no_provider_launch"
    monkeypatch.setattr(repair, "_launch_preflight", preflight)
    monkeypatch.setattr(repair, "_storage_preflight", lambda *a: None)
    monkeypatch.setattr(repair, "_repair_temporary_directory", lambda *a: tmp_path)
    monkeypatch.setattr(repair.subprocess, "Popen", lambda *a, **k: pytest.fail("test cannot launch providers"))
    def command(spec, **kwargs):
        if spec["argv"][0] == "systemctl":
            return {"returncode": 3, "stdout": "inactive"}
        assert spec["argv"] == ["probe"]
        return {"returncode": 0, "stdout": json.dumps(sample)}
    monkeypatch.setattr(repair, "command", command)
    result = repair.run_job(cfg, board, path)
    assert result["status"] == ("verified_healthy" if advance else "launch_deferred")
    assert len(preflights) == 1
    if not advance:
        assert result["reason"] == "repair_candidate_policy_required"
    assert read_json(path)["attempts"] == 0


def test_diagnostic_repair_workspace_binds_policy_and_preserves_native_board_priority(tmp_path):
    board_root = tmp_path / "old-board"
    engine_root = tmp_path / "reviewed-engine"
    board_root.mkdir(); engine_root.mkdir()
    board = dict(id="legal-ir", cwd=str(board_root), service_fleet_binding={})
    policy = dict(cwd=str(engine_root))
    assert repair.repair_workspace(board, policy) == engine_root
    job = dict(repair_route=repair.LLM_ROUTER_ROUTE, repair_workspace=str(engine_root))
    assert repair.repair_workspace_is_stale(job, board, policy) is False
    job["repair_workspace"] = str(board_root)
    assert repair.repair_workspace_is_stale(job, board, policy) is True
    with pytest.raises(ValueError):
        repair.repair_workspace(board, dict(cwd=str(tmp_path / "missing")))
    assert repair.repair_workspace_is_stale(job, board, {}) is True
    board.pop("service_fleet_binding")
    assert repair.repair_workspace(board, policy) == board_root
    assert repair.repair_workspace_is_stale(job, board, policy) is False


# Existing repair queue/worker must enforce the diagnostic scope independently.
def _diagnostic_board(tmp_path):
    return {"id": "science", "cwd": str(tmp_path), "hold_files": [], "probe_profile": "native_catalogue",
        "max_repair_attempts": 3,
        "native_catalogue_binding": {"board_namespace": "science", "plan_root_cid": "plan",
            "repository_tree_id": "tree", "population_sha256": "a" * 64, "max_age_seconds": 30},
        "recovery_policy": {"profile": "infrastructure-only/v1", "repairable_stalls": ["native_catalogue_read_unavailable"],
            "max_actions_per_window": 3, "window_seconds": 1000, "circuit_breaker_seconds": 100}}


def _diagnostic_observation(reason="native_catalogue_activation_missing", fresh=True):
    return {"board_id": "science", "health": "blocked" if fresh else "unknown", "complete": False,
        "reason_codes": [reason], "details": {"native_catalogue": {
            "schema": "native-catalogue-diagnostic/v1", "board_namespace": "science",
            "plan_root_cid": "plan", "repository_tree_id": "tree", "population_sha256": "a" * 64,
            "checked_at_epoch": time.time() if fresh else None, "probe_observed_at_epoch": time.time(), "fresh_read": fresh, "activation_state": "not_activated",
            "counts": {"blocked": 64}, "completion_authority": False}}}


def test_infrastructure_enqueue_cannot_turn_review_wait_into_coding(tmp_path):
    board = _diagnostic_board(tmp_path)
    cfg = {"state_dir": str(tmp_path), "boards": [board], "repair_worker": {"cwd": str(tmp_path)}}
    incident = tmp_path / "incident.json"
    write_json(incident, {"board_id": "science", "observation": _diagnostic_observation()})
    assert enqueue(cfg, incident)["status"] == "policy_wait"
    assert not (tmp_path / "repairs/science/job.json").exists()
    hold = tmp_path / "HOLD"
    hold.symlink_to(tmp_path / "missing")
    try:
        board["hold_files"] = [str(hold)]
        write_json(incident, {"board_id": "science", "observation": _diagnostic_observation("native_catalogue_read_unavailable", False)})
        assert enqueue(cfg, incident)["status"] == "operator_hold"
        assert not (tmp_path / "repairs/science/job.json").exists()
    finally:
        hold.unlink()  # Remove only this test-owned alias after the assertions.


def test_infrastructure_worker_rebinds_policy_and_stops_before_native_commands(tmp_path, monkeypatch):
    board = _diagnostic_board(tmp_path)
    cfg = {"state_dir": str(tmp_path), "boards": [board], "repair_worker": {"cwd": str(tmp_path)}}
    write_json(tmp_path / "science/state.json", {"observation": _diagnostic_observation()})
    path = tmp_path / "repairs/science/job.json"
    write_json(path, {"status": "queued", "attempts": 2})
    untrusted_copy = {"id": "science", "cwd": str(tmp_path)}
    monkeypatch.setattr(repair, "command", lambda *a, **k: pytest.fail("no native commands authorized"))
    assert repair.run_job(cfg, untrusted_copy, path)["status"] == "retired_wait"
    assert read_json(path)["attempts"] == 2


def test_infrastructure_verification_accepts_observer_not_scientific_completion(tmp_path):
    board = _diagnostic_board(tmp_path)
    result = repair.verify_job_recovery(board, {}, _diagnostic_observation(), tmp_path)
    assert result["observer_verified"] is True and result["wait"] is True
    assert result["scope"] == "infrastructure_observer" and result["task_health"] == "blocked"
    assert all(result[key] is False for key in ("native_admission", "completion_authority", "task_completion_authority", "goal_completion_authority", "complete"))
    broken = _diagnostic_observation()
    broken["details"]["native_catalogue"]["board_namespace"] = "foreign"
    assert repair.verify_job_recovery(board, {}, broken, tmp_path)["verified"] is False


@pytest.mark.parametrize("owner,token,stops", [("other", "a" * 32, False), ("science", "b" * 32, False), ("science", "a" * 32, True)])
def test_wait_cancellation_is_board_and_attempt_bound(tmp_path, owner, token, stops):
    board = {"id": "science", "hold_files": []}
    path = tmp_path / "repairs/science/job.json"
    unit = repair.repair_job_unit({})
    write_json(path, {"board_id": "science", "status": "running", "attempts": 2,
                     "repair_job_unit": unit, "repair_unit_token": "a" * 32})
    calls = []
    def runner(spec, **kwargs):
        calls.append(spec["argv"])
        return {"returncode": 0, "stdout": f"IPFS_TASKBOARD_REPAIR_BOARD_ID={owner} IPFS_TASKBOARD_REPAIR_JOB_TOKEN={token}"}
    result = repair.cancel_waiting_repair_job(tmp_path, board, runner=runner)
    assert (result["status"] == "stopped") is stops
    assert sum("stop" in argv for argv in calls) == int(stops)
    assert read_json(path)["attempts"] == 2


def test_new_operator_hold_prevents_wait_cancellation(tmp_path):
    hold = tmp_path / "HOLD"
    board = {"id": "science", "hold_files": [str(hold)]}
    unit = repair.repair_job_unit({})
    write_json(tmp_path / "repairs/science/job.json", {"board_id": "science", "status": "running",
        "repair_job_unit": unit, "repair_unit_token": "a" * 32})
    def runner(spec, **kwargs):
        assert "show" in spec["argv"]
        hold.touch()
        return {"returncode": 0, "stdout": "IPFS_TASKBOARD_REPAIR_BOARD_ID=science IPFS_TASKBOARD_REPAIR_JOB_TOKEN=" + "a" * 32}
    assert repair.cancel_waiting_repair_job(tmp_path, board, runner=runner)["status"] == "repair_unit_identity_mismatch"
    assert hold.exists()


def test_infrastructure_prompt_excludes_native_repair_authority(tmp_path):
    board = _diagnostic_board(tmp_path)
    prompt = repair_prompt(board, {}, {}, tmp_path / "report.json")
    assert "Do not create, replace, modify or repair any native catalogue database or WAL" in prompt
    assert "reset attempts" in prompt and "preserve" in prompt.lower()
    assert "persistent repair worker for the user's DuckDB taskboard" not in prompt



def test_infrastructure_stalled_engineering_recovery_requires_actual_work_progress(tmp_path, monkeypatch):
    import copy
    cfg, board, sample = _diagnostic_repair_case(tmp_path, "runnable_work")
    board["recovery_policy"] = dict(_diagnostic_board(tmp_path)["recovery_policy"],
                                    repairable_stalls=["stalled_no_progress"])
    monkeypatch.setattr(repair.time, "time", lambda: 1000)
    baseline = copy.deepcopy(sample)
    baseline.update(health="stalled", reason_codes=["no_task_progress"])
    incident = {"stall_class": "stalled_no_progress", "observation": baseline}
    stagnant = repair.verify_job_recovery(board, incident, sample, tmp_path)
    assert stagnant["verified"] is False
    assert stagnant["reason"] == "service_fleet_stall_without_work_progress"
    assert stagnant["scope"] == "infrastructure_observer"
    progressed = copy.deepcopy(sample)
    progressed["details"]["service_fleet"]["lanes"][0].update(completed_count=2, task_count=3)
    result = repair.verify_job_recovery(board, incident, progressed, tmp_path)
    assert result["verified"] is True and result["observer_verified"] is True
    assert result["completion_authority"] is False and result["native_admission"] is False


def test_infrastructure_repair_workspace_never_falls_back_to_catalogue_checkout(tmp_path):
    board = _diagnostic_board(tmp_path)
    engine = tmp_path / "engine"
    engine.mkdir()
    assert repair.repair_workspace(board, {"cwd": str(engine)}) == engine
    with pytest.raises(ValueError):
        repair.repair_workspace(board, {})


@pytest.mark.parametrize("missing", ["board_id", "repair_job_unit", "repair_unit_token"])
def test_wait_cancellation_unbound_attempt_cannot_stop_shared_unit(tmp_path, missing):
    unit = repair.repair_job_unit({})
    job = {"board_id": "science", "status": "running", "repair_job_unit": unit,
           "repair_unit_token": "a" * 32, "attempts": 2}
    job.pop(missing)
    path = tmp_path / "repairs/science/job.json"
    write_json(path, job)
    before = path.read_bytes()
    def runner(*args, **kwargs):
        pytest.fail("unbound attempt cannot inspect or stop a systemd unit")
    result = repair.cancel_waiting_repair_job(tmp_path, {"id": "science"}, runner=runner)
    assert result["status"] == "unbound_repair_attempt"
    assert path.read_bytes() == before

@pytest.mark.parametrize("status", [None, "queued", "running"])
def test_observation_only_enqueue_preserves_existing_queue_and_ignores_incident_policy(
        tmp_path, status):
    cfg = config(tmp_path)
    cfg["boards"][0]["observation_only"] = True
    incident = tmp_path / "incident.json"
    write_json(incident, {"board_id": "spar", "observation_only": False,
                          "signature": "untrusted-repair-request"})
    path = tmp_path / "repairs/spar/job.json"
    if status is not None:
        write_json(path, {"status": status, "attempts": 9, "next_attempt_at": 9999,
                          "pending_action": "retained"})
    before = path.read_bytes() if path.exists() else None
    assert enqueue(cfg, incident)["status"] == "observation_only"
    assert (path.read_bytes() if path.exists() else None) == before
    if status is None:
        assert not path.parent.exists()


@pytest.mark.parametrize("status", ["queued", "running"])
def test_observation_only_stale_jobs_are_visible_held_without_blocking_other_boards(
        tmp_path, status):
    cfg = config(tmp_path)
    cfg["boards"][0].update(observation_only=True, max_repair_attempts=1)
    observed = tmp_path / "repairs/spar/job.json"
    write_json(observed, {"status": status, "attempts": 9, "queued_at": 1,
                          "last_started_at": 1, "next_attempt_at": 0})
    # A stale completion projection must not hide retained observation-only jobs.
    write_json(tmp_path / "spar/state.json", {"health": "complete",
                                              "observation": {"complete": True}})
    normal = tmp_path / "repairs/sawm/job.json"
    write_json(normal, {"status": "queued", "queued_at": 2, "last_started_at": 2,
                       "next_attempt_at": 0})
    before = {path: path.read_bytes() for path in (observed, normal)}
    selected = next_job(cfg, 100)
    assert selected is not None and selected[0]["id"] == "sawm"
    summary = repair.queue_status(cfg, 100)
    held = [row for row in summary["held"] if row["board_id"] == "spar"]
    assert len(held) == 1 and held[0]["reason"] == "observation_only"
    assert not any(row["board_id"] == "spar" for row in summary["waiting"])
    assert all(path.read_bytes() == raw for path, raw in before.items())


@pytest.mark.parametrize("status", ["queued", "running"])
@pytest.mark.parametrize("copied_policy", [None, False])
def test_observation_only_direct_job_uses_configured_policy_before_any_command(
        tmp_path, monkeypatch, status, copied_policy):
    cfg = config(tmp_path)
    configured = cfg["boards"][0]
    configured["observation_only"] = True
    copied = {key: value for key, value in configured.items() if key != "observation_only"}
    if copied_policy is not None:
        copied["observation_only"] = copied_policy
    path = tmp_path / "repairs/spar/job.json"
    write_json(path, {"status": status, "attempts": 7, "next_attempt_at": 9999})
    before = path.read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail("configured observation-only policy must precede command or queue mutation")

    monkeypatch.setattr(repair, "command", forbidden)
    monkeypatch.setattr(repair.subprocess, "Popen", forbidden)
    monkeypatch.setattr(repair, "_launch_preflight", forbidden)
    monkeypatch.setattr(repair, "_storage_preflight", forbidden)
    monkeypatch.setattr(repair, "verify_job_recovery", forbidden)
    assert repair.run_job(cfg, copied, path)["status"] == "observation_only"
    assert path.read_bytes() == before


@pytest.mark.parametrize("status", ["queued", "running", "escalated"])
def test_observation_only_reconciliation_cannot_retire_or_rearm_old_jobs(
        tmp_path, monkeypatch, status):
    cfg = config(tmp_path)
    cfg["boards"][0].update(observation_only=True, max_repair_attempts=1)
    path = tmp_path / "repairs/spar/job.json"
    write_json(path, {"status": status, "attempts": 9, "next_attempt_at": 9999,
                      "latest_incident": {"board_id": "spar", "observation_only": False}})
    write_json(tmp_path / "spar/state.json", {"health": "complete",
                                              "observation": {"complete": True}})
    before = path.read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail("observation-only reconciliation cannot probe, publish or launch")

    monkeypatch.setattr(repair, "command", forbidden)
    monkeypatch.setattr(repair.subprocess, "Popen", forbidden)
    monkeypatch.setattr(repair, "verify_job_recovery", forbidden)
    assert repair.reconcile_queued_jobs(cfg, 100, runner=forbidden) == []
    assert path.read_bytes() == before


def test_explicit_false_observation_policy_keeps_normal_enqueue_and_selection(tmp_path):
    cfg = config(tmp_path)
    cfg["boards"][0]["observation_only"] = False
    incident = tmp_path / "incident.json"
    write_json(incident, {"board_id": "spar"})
    assert enqueue(cfg, incident)["status"] == "queued"
    selected = next_job(cfg, time.time())
    assert selected is not None and selected[0]["id"] == "spar"


def _private_native_heal_inventory(tmp_path):
    entry = {"id": "private-owned", "cwd": str(tmp_path),
             "database_path": str(tmp_path / "never-open.duckdb"),
             "existing_service": "private-owned-supervisor.service"}
    inventory = tmp_path / "private-inventory.json"
    inventory.write_text(json.dumps({"boards": [entry]}))
    board = {"id": entry["id"], "cwd": str(tmp_path), "probe": {"argv": [
        "private-probe", "--inventory", str(inventory), "--board", entry["id"]]}}
    return board, entry, inventory


@pytest.mark.parametrize("fault", [
    "missing_flag", "relative_inventory", "duplicate_flag", "foreign_probe_id",
    "duplicate_probe_board", "missing_board_id", "missing_cwd", "malformed",
    "foreign_entry", "duplicate_entry", "partial_entry", "relative_native_cwd",
    "relative_database", "cwd_mismatch",
])
def test_native_heal_inventory_requires_explicit_exact_binding(tmp_path, monkeypatch, fault):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals as heals

    board, entry, inventory = _private_native_heal_inventory(tmp_path)
    argv = board["probe"]["argv"]
    entries = [entry]
    if fault == "missing_flag":
        argv[1:3] = []
    elif fault == "relative_inventory":
        argv[2] = "private-inventory.json"
    elif fault == "duplicate_flag":
        argv.extend(["--inventory", str(inventory)])
    elif fault == "foreign_probe_id":
        argv[-1] = "foreign"
    elif fault == "duplicate_probe_board":
        argv.extend(["--board", entry["id"]])
    elif fault == "missing_board_id":
        board.pop("id")
    elif fault == "missing_cwd":
        board.pop("cwd")
    elif fault == "foreign_entry":
        entry["id"] = "foreign"
    elif fault == "duplicate_entry":
        entries.append(dict(entry))
    elif fault == "partial_entry":
        entry.pop("database_path")
    elif fault == "relative_native_cwd":
        entry["cwd"] = "."
    elif fault == "relative_database":
        entry["database_path"] = "never-open.duckdb"
    elif fault == "cwd_mismatch":
        entry["cwd"] = str(tmp_path / "another-checkout")
    inventory.write_text("{" if fault == "malformed" else json.dumps({"boards": entries}))

    def forbidden(*args, **kwargs):
        pytest.fail("missing or invalid explicit ownership cannot consult the home inventory")

    monkeypatch.setattr(Path, "home", forbidden)
    monkeypatch.setattr(heals.subprocess, "run", forbidden)
    assert heals._inventory_board(board) == {}


def test_native_heal_inventory_accepts_private_explicit_bound_control(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals as heals

    board, entry, _ = _private_native_heal_inventory(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: pytest.fail("explicit selection cannot read home"))
    assert heals._inventory_board(board) == entry
    forged = {"details": {"extra_gate": {"live_owner_unit": "foreign.service",
                                           "inventory_owner_unit": "foreign.service"}}}
    assert heals._exclusive_owner_unit(board, forged) == entry["existing_service"]
    assert not (tmp_path / "never-open.duckdb").exists()


@pytest.mark.parametrize("board_id", ["spar", "sawm", "doep", "private-owned"])
def test_native_heal_unbound_observation_cannot_select_named_owner(
        tmp_path, monkeypatch, board_id):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals as heals

    board = {"id": board_id, "cwd": str(tmp_path), "probe": {"argv": ["private-probe"]}}
    forged = {"details": {"extra_gate": {"live_owner_unit": "foreign.service",
                                           "inventory_owner_unit": "foreign.service"}}}
    monkeypatch.setattr(Path, "home", lambda: pytest.fail("board names cannot select home inventory"))
    assert heals._exclusive_owner_unit(board, forged) == ""


@pytest.mark.parametrize("entrypoint", [
    "apply_supervisor_heal", "collapse_extra_gate_recursion", "restart_native_owner_and_attach",
    "relaunch_native_lanes_on_ready_owner", "run_board_dump_stop_repair_import_start",
    "attach_native_lanes", "dump_board_before_owner_stop",
])
@pytest.mark.parametrize("observation_only", [False, True])
def test_native_heal_direct_entrypoints_fence_before_effects(
        tmp_path, monkeypatch, entrypoint, observation_only):
    from ipfs_accelerate_py.agent_supervisor.rescue import fleet_heals as heals

    board, _, _ = _private_native_heal_inventory(tmp_path)
    board["observation_only"] = observation_only
    if not observation_only:
        board["probe"]["argv"] = ["private-probe"]
    observation = {"board_id": board["id"], "health": "stopped", "details": {
        "source_integrity": {"reason": "configured_control_plane_dirty"},
        "extra_gate": {"live_owner_unit": "foreign.service"}}}
    state = {"stall_class": "owner_missing", "observation": observation}

    def forbidden(*args, **kwargs):
        pytest.fail("native entrypoint must refuse before commands, home access or recipes")

    monkeypatch.setattr(Path, "home", forbidden)
    monkeypatch.setattr(heals.subprocess, "run", forbidden)
    monkeypatch.setattr(heals.subprocess, "Popen", forbidden)
    monkeypatch.setattr(heals.shutil, "copy2", forbidden)
    monkeypatch.setattr(heals, "restore_dirty_control_plane", forbidden)
    monkeypatch.setattr(heals, "restore_native_owner_execstart", forbidden)
    function = getattr(heals, entrypoint)
    if entrypoint == "apply_supervisor_heal":
        result = function(board, state)
    elif entrypoint == "dump_board_before_owner_stop":
        result = function(board)
    elif entrypoint in {"collapse_extra_gate_recursion", "attach_native_lanes"}:
        result = function(board, observation)
    else:
        result = function(board, observation, state)
    assert result["status"] == "skip"
    assert result["reason"] == ("observation_only" if observation_only else "explicit_inventory_required")
    assert result["completion_authority"] is False
    assert not (tmp_path / "never-open.duckdb").exists()


@pytest.mark.parametrize("status,same_unit,expected", [
    ("running", True, False), ("running", False, True),
    ("queued", True, True), ("escalated", True, True),
])
@pytest.mark.parametrize("unit", [repair.DEFAULT_REPAIR_JOB_UNIT,
                                  "ipfs-taskboard-legal-ir-repair-job.service"])
def test_observation_only_reclaim_respects_running_custody_and_exact_unit(
        tmp_path, monkeypatch, status, same_unit, expected, unit):
    cfg = config(tmp_path)
    cfg["repair_worker"]["job_unit"] = unit
    cfg["boards"][0]["observation_only"] = True
    observed = tmp_path / "repairs/spar/job.json"
    write_json(observed, {"status": status, "observation_only": False,
                          "repair_job_unit": unit if same_unit else "foreign-repair.service",
                          "last_started_at": 9999, "repair_workspace": "/untrusted/old/tree"})
    normal = tmp_path / "repairs/sawm/job.json"
    write_json(normal, {"status": "running", "repair_job_unit": unit,
                       "last_started_at": 10, "repair_workspace": str(tmp_path / "stale")})
    before = {path: path.read_bytes() for path in (observed, normal)}
    checked = []

    def stale(job, board, policy):
        checked.append(board["id"])
        assert board["id"] == "sawm", "observation-only records cannot select reclamation"
        return True

    monkeypatch.setattr(repair, "repair_workspace_is_stale", stale)
    monkeypatch.setattr(repair, "command", lambda *a, **k: pytest.fail("reclaim decision cannot signal"))
    assert repair.should_reclaim_repair_unit(cfg) is expected
    assert checked == (["sawm"] if expected else [])
    assert all(path.read_bytes() == raw for path, raw in before.items())


@pytest.mark.parametrize("unit", [repair.DEFAULT_REPAIR_JOB_UNIT,
                                  "ipfs-taskboard-legal-ir-repair-job.service"])
def test_observation_only_running_job_fences_mixed_normal_board_dispatch(
        tmp_path, monkeypatch, unit):
    cfg = config(tmp_path)
    cfg["repair_worker"].update(job_unit=unit, argv=["private-repair-worker"])
    cfg["boards"][0]["observation_only"] = True
    observed = tmp_path / "repairs/spar/job.json"
    write_json(observed, {"status": "running", "repair_job_unit": unit,
                          "attempts": 3, "repair_workspace": "/untrusted/old/tree"})
    normal = tmp_path / "repairs/sawm/job.json"
    write_json(normal, {"status": "queued", "repair_job_unit": unit, "attempts": 0})
    before = {path: path.read_bytes() for path in (observed, normal)}
    calls = []

    def command(spec, **kwargs):
        calls.append(spec["argv"])
        assert spec["argv"] == ["systemctl", "--user", "is-active", unit]
        return {"returncode": 0, "stdout": "active", "stderr": ""}

    def forbidden(*args, **kwargs):
        pytest.fail("another board cannot stop, replace or launch over observed running custody")

    monkeypatch.setattr(repair, "command", command)
    monkeypatch.setattr(repair.subprocess, "Popen", forbidden)
    monkeypatch.setattr(repair, "_launch_preflight", forbidden)
    monkeypatch.setattr(repair, "_storage_preflight", forbidden)
    result = repair.run_job(cfg, cfg["boards"][1], normal)
    assert result["status"] == "existing_repair_job_running"
    assert calls == [["systemctl", "--user", "is-active", unit]]
    assert all(path.read_bytes() == raw for path, raw in before.items())


def _retired_infrastructure_reconciliation_case(tmp_path):
    import hashlib
    cfg, board, sample = _diagnostic_repair_case(tmp_path)
    board["recovery_policy"] = {"profile": "infrastructure-only/v1",
        "repairable_stalls": ["service_fleet_unhealthy"], "max_actions_per_window": 3,
        "window_seconds": 86400, "circuit_breaker_seconds": 3600}
    old = json.loads(json.dumps(sample))
    old.update(health="unknown", reason_codes=["service_fleet_unhealthy"])
    old["details"]["service_fleet"]["lanes"][0]["healthy"] = False
    log = tmp_path / "retained-worker.log"
    log.write_bytes(b"Original terminal wrapper refusal; no regenerated report.\n")
    path = tmp_path / "repairs/spar/job.json"
    job = {"board_id": "spar", "status": "retired_wait", "attempts": 3,
        "max_repair_attempts": 3, "escalation_reason": "repair_budget_exhausted",
        "escalated_at": 951, "finished_at": 950, "last_started_at": 900,
        "returncode": 2, "next_attempt_at": 9999, "prior_attempts": 1,
        "retired_at": 960, "wait_stall": "none", "log_path": str(log),
        "report_path": str(tmp_path / "unproduced-report.json"),
        "latest_incident": {"observation": old}, "latest_probe": old,
        "verification": {"verified": False, "reason": "old_observer_unhealthy"},
        "opaque_history": [{"attempt": i, "outcome": "wrapper_refused"} for i in (1, 2, 3)]}
    write_json(path, job)
    write_json(tmp_path / "spar/state.json", {"board_id": "spar", "health": "healthy",
        "observed_at": 1000, "observation": sample})
    binding = {"spar": hashlib.sha256(path.read_bytes()).hexdigest()}
    return cfg, board, sample, path, job, binding, log


def _retired_reconciliation_runner(sample, calls, *, active=False):
    def runner(spec, **kwargs):
        calls.append(spec["argv"])
        if spec["argv"][0] == "systemctl":
            return {"returncode": 0, "stdout": "ActiveState=active\nMainPID=123\n" if active
                    else "ActiveState=inactive\nMainPID=0\n"}
        assert spec["argv"] == ["probe"]
        return {"returncode": 0, "stdout": json.dumps(sample)}
    return runner


def test_operator_retired_reconciliation_closes_observer_without_buying_an_attempt(tmp_path, monkeypatch):
    cfg, board, sample, path, prior, binding, log = _retired_infrastructure_reconciliation_case(tmp_path)
    monkeypatch.setattr(repair.time, "time", lambda: 1001)
    monkeypatch.setattr(repair.subprocess, "Popen", lambda *a, **k: pytest.fail("coding during observer closure"))
    calls = []
    result = repair.reconcile_queued_jobs(cfg, 1001,
        runner=_retired_reconciliation_runner(sample, calls), retired_job_sha256=binding)
    assert result == [{"board_id": "spar", "status": "verified_healthy",
        "retired_job_sha256": binding["spar"], "budget_replenished": False,
        "scope": "infrastructure_observer"}]
    current = read_json(path)
    changed = {key for key in current.keys() | prior.keys() if current.get(key) != prior.get(key)}
    assert changed <= {"status", "verification", "latest_probe", "reconcile_checked_at",
                       "reconciled_at", "reconciled_evidence"}
    assert current["attempts"] == current["max_repair_attempts"] == 3
    assert current["next_attempt_at"] == 9999 and current["prior_attempts"] == 1
    assert current["escalation_reason"] == "repair_budget_exhausted"
    assert current["opaque_history"] == prior["opaque_history"]
    assert log.read_bytes() == b"Original terminal wrapper refusal; no regenerated report.\n"
    assert current["verification"]["scope"] == "infrastructure_observer"
    assert all(current["verification"][key] is False for key in
        ["native_admission", "task_completion_authority", "goal_completion_authority",
         "completion_authority", "complete"])
    assert len(calls) == 3  # Bound unit inactive, fresh actual probe, closing unit inactive.
    assert next_job(cfg, 1002) is None


def test_background_reconciliation_never_adopts_unapproved_retired_job(tmp_path):
    cfg, _, _, path, _, _, _ = _retired_infrastructure_reconciliation_case(tmp_path)
    before = path.read_bytes()
    assert repair.reconcile_queued_jobs(cfg, 1001,
        runner=lambda *a, **k: pytest.fail("unapproved terminal job was probed")) == []
    assert path.read_bytes() == before


def test_retired_reconciliation_mismatched_preimage_returns_readonly_facts(tmp_path):
    cfg, _, _, path, _, _, _ = _retired_infrastructure_reconciliation_case(tmp_path)
    before = path.read_bytes()
    result = repair.reconcile_queued_jobs(cfg, 1001,
        runner=lambda *a, **k: pytest.fail("mismatched terminal job was probed"),
        retired_job_sha256={"spar": "0" * 64})
    assert result[0]["reason"] == "job_preimage_mismatch"
    assert result[0]["queue_mutated"] is False and result[0]["observed_job_sha256"] != "0" * 64
    assert path.read_bytes() == before


@pytest.mark.parametrize("damage", ["returncode", "finished_at", "unknown_flag", "unknown_provider", "malformed_provider", "unknown_budget", "unestablished_provider", "null_provider", "nonboolean_unknown_flag"])
def test_retired_reconciliation_keeps_unknown_outcomes_unchanged(tmp_path, damage):
    import hashlib
    cfg, _, _, path, job, _, _ = _retired_infrastructure_reconciliation_case(tmp_path)
    if damage == "returncode": job["returncode"] = None
    elif damage == "finished_at": job["finished_at"] = None
    elif damage == "unknown_flag": job["outcome_unknown"] = True
    elif damage == "malformed_provider": job["provider_outcome_knowledge"] = {"unsettled": True}
    elif damage == "unknown_budget": job["attempts"] = None
    elif damage == "unestablished_provider": job["provider_outcome_knowledge"] = "not_established"
    elif damage == "null_provider": job["provider_outcome_knowledge"] = None
    elif damage == "nonboolean_unknown_flag": job["provider_outcome_unknown"] = 1
    else: job["provider_outcome_knowledge"] = "unknown"
    write_json(path, job)
    before = path.read_bytes()
    result = repair.reconcile_queued_jobs(cfg, 1001,
        runner=lambda *a, **k: pytest.fail("unknown terminal outcome was probed"),
        retired_job_sha256={"spar": hashlib.sha256(before).hexdigest()})
    assert result[0]["reason"] == "attempt_outcome_unknown"
    assert path.read_bytes() == before


def test_retired_reconciliation_cannot_close_an_active_repair_unit(tmp_path):
    cfg, _, sample, path, _, binding, _ = _retired_infrastructure_reconciliation_case(tmp_path)
    before, calls = path.read_bytes(), []
    result = repair.reconcile_queued_jobs(cfg, 1001,
        runner=_retired_reconciliation_runner(sample, calls, active=True), retired_job_sha256=binding)
    assert result[0]["reason"] == "repair_unit_custody_not_closed"
    assert len(calls) == 1 and path.read_bytes() == before


def test_retired_reconciliation_stale_probe_does_not_rewrite_old_job(tmp_path, monkeypatch):
    cfg, _, sample, path, _, binding, _ = _retired_infrastructure_reconciliation_case(tmp_path)
    sample["details"]["service_fleet"]["checked_at_epoch"] = 1
    for lane in sample["details"]["service_fleet"]["lanes"]:
        lane["checked_at_epoch"] = lane["native_status_at_epoch"] = 1
    monkeypatch.setattr(repair.time, "time", lambda: 1001)
    before, calls = path.read_bytes(), []
    result = repair.reconcile_queued_jobs(cfg, 1001,
        runner=_retired_reconciliation_runner(sample, calls), retired_job_sha256=binding)
    assert result[0]["reason"] == "fresh_observer_recovery_not_verified"
    assert path.read_bytes() == before


def test_retired_reconciliation_rechecks_custody_after_probe(tmp_path, monkeypatch):
    cfg, _, sample, path, _, binding, _ = _retired_infrastructure_reconciliation_case(tmp_path)
    monkeypatch.setattr(repair.time, "time", lambda: 1001)
    before, calls = path.read_bytes(), []
    ordinary = _retired_reconciliation_runner(sample, calls)

    def runner(spec, **kwargs):
        if spec["argv"][0] == "systemctl" and len(calls) >= 2:
            calls.append(spec["argv"])
            return {"returncode": 0, "stdout": "MainPID=456\nActiveState=active\n"}
        return ordinary(spec, **kwargs)

    result = repair.reconcile_queued_jobs(cfg, 1001, runner=runner, retired_job_sha256=binding)
    assert result[0]["reason"] == "repair_unit_custody_not_closed"
    assert path.read_bytes() == before


def test_retired_reconciliation_refuses_changed_job_during_probe(tmp_path, monkeypatch):
    cfg, _, sample, path, _, binding, _ = _retired_infrastructure_reconciliation_case(tmp_path)
    monkeypatch.setattr(repair.time, "time", lambda: 1001)
    calls = []
    ordinary = _retired_reconciliation_runner(sample, calls)
    replacement = {}

    def runner(spec, **kwargs):
        if spec["argv"] == ["probe"]:
            replacement.update(read_json(path))
            replacement["latest_incident"] = {"signature": "a concurrent new incident"}
            write_json(path, replacement)
        return ordinary(spec, **kwargs)

    result = repair.reconcile_queued_jobs(cfg, 1001, runner=runner, retired_job_sha256=binding)
    assert result[0]["reason"] == "job_preimage_changed_during_probe"
    assert read_json(path) == replacement and replacement["attempts"] == 3


def test_reconcile_cli_passes_exact_bindings_without_entering_worker(tmp_path, monkeypatch, capsys):
    cfg, _, _, _, _, binding, _ = _retired_infrastructure_reconciliation_case(tmp_path)
    seen = []
    monkeypatch.setattr(repair, "load_config", lambda path: cfg)
    monkeypatch.setattr(repair, "reconcile_queued_jobs", lambda config, now, **kw:
                        seen.append(kw["retired_job_sha256"]) or [])
    assert repair.main(["reconcile", "--config", str(tmp_path / "fleet.json"),
                        "--retired-job-sha256", "spar=" + binding["spar"]]) == 0
    value = json.loads(capsys.readouterr().out)
    assert value["schema"] == "agent-supervisor/operator-retired-reconciliation@1"
    assert value["requested_retired_boards"] == ["spar"] and seen == [binding]


@pytest.mark.parametrize("extra", [[], ["--retired-job-sha256", "spar=bad"],
    ["--retired-job-sha256", "spar=" + "a" * 64, "--retired-job-sha256", "spar=" + "b" * 64]])
def test_reconcile_cli_invalid_bindings_fail_before_config_read(extra, monkeypatch):
    monkeypatch.setattr(repair, "load_config", lambda *a: pytest.fail("invalid operator binding read config"))
    with pytest.raises(SystemExit) as error:
        repair.main(["reconcile", "--config", "unused.json", *extra])
    assert error.value.code == 2


def test_retired_reconciliation_operator_hold_precedes_any_process_probe(tmp_path):
    cfg, board, _, path, _, binding, _ = _retired_infrastructure_reconciliation_case(tmp_path)
    held = tmp_path / "HOLD"
    held.write_text("operator hold\n")
    board["hold_files"] = [str(held)]
    before = path.read_bytes()
    result = repair.reconcile_queued_jobs(cfg, 1001,
        runner=lambda *a, **kw: pytest.fail("process probe crossed operator hold"),
        retired_job_sha256=binding)
    assert result[0]["reason"] == "operator_hold" and path.read_bytes() == before


@pytest.mark.parametrize("unit", [None, "", "foreign", "foreign.timer", "--all.service",
    "../foreign.service", "a/b.service", "a*.service", "a%u.service", "a service.service", "a\n.service", 3])
def test_configured_unit_invalid_names_refuse_before_reclaim_launch_or_worker_commands(tmp_path, monkeypatch, unit):
    cfg = config(tmp_path)
    cfg["repair_worker"]["job_unit"] = unit
    path = tmp_path / "repairs/spar/job.json"
    write_json(path, {"status": "queued", "attempts": 1, "next_attempt_at": 9000})
    before = path.read_bytes()
    monkeypatch.setattr(repair, "load_config", lambda *a: cfg)
    monkeypatch.setattr(repair, "command", lambda *a, **kw: pytest.fail("invalid unit cannot invoke commands"))
    monkeypatch.setattr(repair.subprocess, "Popen", lambda *a, **kw: pytest.fail("invalid unit cannot launch a process"))
    for operation in [lambda: repair.should_reclaim_repair_unit(cfg),
        lambda: repair.run_job(cfg, cfg["boards"][0], path),
        lambda: repair.main(["run", "--config", str(tmp_path / "config.json"), "--once"])]:
        with pytest.raises(ValueError, match="job_unit must be a literal service unit"):
            operation()
        assert path.read_bytes() == before
    assert not (tmp_path / "repair-worker.lock").exists()


# Operational resource dispositions never become a new coding attempt merely
# because a later incident has a different symptom or because a timer fires.
def test_operational_terminal_survives_enqueue_and_both_selection_paths(tmp_path):
    cfg=config(tmp_path);cfg['boards']=cfg['boards'][:1];cfg['boards'][0]['max_repair_attempts']=3
    incident=tmp_path/'incident.json';write_json(incident,{'board_id':'spar','signature':'one'})
    enqueue(cfg,incident);path=tmp_path/'repairs/spar/job.json';job=read_json(path)
    job.update(status='validation_needs_new_authorization',attempts=1,
        candidate_operational_reason='ledger_busy_profile_not_authorized',next_attempt_at=0)
    write_json(path,job);before=path.read_bytes()
    write_json(incident,{'board_id':'spar','signature':'different-symptom'})
    assert enqueue(cfg,incident)['status']=='validation_needs_new_authorization'
    assert path.read_bytes()==before
    assert next_job(cfg,time.time())is None
    assert repair.next_pending_candidate(cfg,time.time())is None
    assert repair.queue_status(cfg,time.time())['operational'][0]['retry_authorized']is False


def _operational_budget_ticket(tmp_path,index=1):
    metadata=tmp_path/'candidate-metadata';metadata.mkdir(exist_ok=True)
    row={'schema':'agent-supervisor/spent-validation-ledger-busy-slot@1','index':index,'attempt_number':1,
        'attempt_token':'a'*32,'authorization_epoch_sha256':'b'*64,'expires_at':2000.,'freeze_sha256':'c'*64,
        'source_commitment':'d'*64,'request_attempt_id':'e'*32,'invocation':str(metadata/('original-validate-ledger-busy-%02d'%index)),
        'prior_operational_ref':{'path':str(tmp_path/'prior.json'),'bytes':0,'sha256':'f'*64},'spent_at':1000.}
    p=metadata/('ledger-busy-slot-%02d.json'%index);raw=(json.dumps(row,sort_keys=True)+'\n').encode();p.write_bytes(raw);p.chmod(0o400)
    import hashlib
    pin={'path':str(p),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
    job={'attempts':1,'status':'queued','candidate_runtime':{'candidate_metadata':str(metadata)},
        'validation_ledger_busy_invocations':[dict(row,spent_slot_ref=pin)]}
    return job,p


def test_operational_fresh_generations_spend_existing_global_budget_and_partial_mirror_never_refunds(tmp_path):
    job,p=_operational_budget_ticket(tmp_path)
    assert repair._repair_budget_spent(job)==2
    assert repair._escalate_repair_budget(job,2,1001.)is True
    assert job['attempts']==1 and job['escalation_reason']=='repair_budget_exhausted'
    job['validation_ledger_busy_invocations']=[]
    assert repair._repair_budget_spent(job)is None
    assert repair._escalate_repair_budget(job,3,1002.)is True
    assert job['escalation_reason']=='repair_budget_unknown'and p.exists()


@pytest.mark.parametrize('metadata',[None,[],False])
def test_operational_budget_malformed_runtime_metadata_fails_closed(metadata):
    assert repair._repair_budget_spent({'attempts':1,'candidate_runtime':metadata})is None


def test_operational_budget_preserves_legacy_absent_field_and_old_attempt_counter():
    assert repair._repair_budget_spent({'attempts':2})==2
    job={'attempts':2,'status':'queued'}
    assert repair._escalate_repair_budget(job,3,1000.)is False
    assert job['attempts']==2


def test_operational_ticket_nonfinite_saved_metadata_is_unknown_not_an_exception(tmp_path):
    job,p=_operational_budget_ticket(tmp_path)
    job['validation_ledger_busy_invocations'][0]['spent_at']=float('nan')
    assert repair._repair_budget_spent(job)is None
    assert repair._escalate_repair_budget(job,3,1001.)is True
    assert job['escalation_reason']=='repair_budget_unknown'


def _saved_operational_cooldown_job(tmp_path):
    import hashlib
    def put_data(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);raw=(json.dumps(value,sort_keys=True)+'\n').encode()
        path.write_bytes(raw);path.chmod(0o400)
        return {'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
    cfg=config(tmp_path);cfg['boards']=cfg['boards'][:1];board=cfg['boards'][0];board['max_repair_attempts']=3
    cfg['repair_worker']['candidate_runtime']={'validation_ledger_busy_retry':{'authorization_epoch_sha256':'d'*64,'expires_at':2000.},
        'validation_owner':{'timeout_seconds':300}}
    material=dict(schema='agent-supervisor/closed-operational-ledger-busy@1',reason='pregrant_ledger_busy',binding={'fictional':'same'},
        freeze_sha256='b'*64,source_commitment='c'*64,source_closed=True,native_closed=True,storage_status='not_entered',
        record_created=False,native_grant_created=False,productive_child_created=False,semantic_negative=False,retry_authorized=False,
        storage_release_authorized=False,**{k:put_data(tmp_path/(k+'.json'),{'fictional':k})for k in('policy','plan','request','parent_source_closeout')})
    proof=put_data(tmp_path/'operational.json',material)
    response=dict(schema='agent-supervisor/verified-operational-ledger-busy@1',operational=proof,disposition=material,
        read_only=True,retry_authorized=False,storage_release_authorized=False)
    observer=put_data(tmp_path/'observer.json',{'stdout':json.dumps(response)})
    stage=put_data(tmp_path/'stage.json',{'schema':'agent-supervisor/repair-candidate-runtime@1','stage':'validation_pending',
        'reason':'ledger_busy_cooldown','board_id':'spar','attempt_token':'a'*32,'attempts':1,
        'operational_disposition':{'operational':proof,'observer':observer,'epoch_sha256':'d'*64,'expires_at':2000.}})
    job={'status':'validation_pending','board_id':'spar','repair_unit_token':'a'*32,'attempts':1,
        'repair_authorization_sha256':'d'*64,'candidate_runtime':{'receipt':stage}}
    path=tmp_path/'repairs/spar/job.json';write_json(path,job)
    return cfg,path


@pytest.mark.parametrize('already_terminal',[False,True])
def test_expired_saved_operational_wait_is_visible_to_all_public_schedulers_without_current_authority(tmp_path,monkeypatch,already_terminal):
    cfg,path=_saved_operational_cooldown_job(tmp_path)
    if already_terminal:
        job=read_json(path);job.update(status='validation_needs_new_authorization',candidate_operational_reason='ledger_busy_profile_not_authorized');write_json(path,job)
    before=path.read_bytes()
    import ipfs_accelerate_py.agent_supervisor.rescue.repair_authorization as authority
    epoch=SimpleNamespace(commitment='d'*64,directory=tmp_path/'repairs/spar',value={'not_before_observed_at':100.,'expires_at':2000.,'max_attempts':3})
    monkeypatch.setattr(authority,'parse_authorization_epoch',lambda *a,**k:epoch)
    def deny(*a,**k):raise AssertionError('saved terminal metadata requested live authorization or a process')
    monkeypatch.setattr(repair,'require_current_authorization',deny)
    monkeypatch.setattr(repair,'command',deny)
    status=repair.queue_status(cfg,2001.)
    assert status['status']=='needs_new_authorization'and status['operational'][0]['retry_authorized']is False
    assert repair.next_pending_candidate(cfg,2001.)is None
    assert repair.next_job(cfg,2001.)is None
    assert repair.reconcile_queued_jobs(cfg,2001.,runner=deny)==[]
    monkeypatch.setattr(repair.time,'time',lambda:2001.)
    assert repair.should_reclaim_repair_unit(cfg)is False
    assert path.read_bytes()==before



@pytest.mark.parametrize('already_terminal',[False,True])
def test_public_worker_once_surfaces_expired_operational_DATA_without_commands_or_reclaim(tmp_path,monkeypatch,already_terminal):
    cfg,path=_saved_operational_cooldown_job(tmp_path)
    if already_terminal:
        job=read_json(path);job.update(status='validation_needs_new_authorization',candidate_operational_reason='ledger_busy_profile_not_authorized');write_json(path,job)
    before=path.read_bytes()
    import ipfs_accelerate_py.agent_supervisor.rescue.repair_authorization as authority
    from ipfs_accelerate_py.agent_supervisor.rescue import repair_candidate_runtime as runtime
    epoch=SimpleNamespace(commitment='d'*64,directory=tmp_path/'repairs/spar',
        value={'not_before_observed_at':100.,'expires_at':2000.,'max_attempts':3})
    monkeypatch.setattr(authority,'parse_authorization_epoch',lambda *a,**k:epoch)
    monkeypatch.setattr(repair,'load_config',lambda *a:cfg)
    monkeypatch.setattr(repair.time,'time',lambda:2001.)
    monkeypatch.setattr(repair.signal,'signal',lambda *a:None)
    monkeypatch.setattr(repair.SystemdHeartbeat,'from_environment',lambda:SimpleNamespace(notify_due=lambda **kw:None))
    def deny(*a,**kw):raise AssertionError('expired DATA attempted a live owner/auth/command/process')
    monkeypatch.setattr(repair,'require_current_authorization',deny)
    monkeypatch.setattr(repair,'command',deny);monkeypatch.setattr(repair.subprocess,'Popen',deny)
    monkeypatch.setattr(runtime.CandidateRuntime,'__init__',deny)
    assert repair.main(['run','--config',str(tmp_path/'config.json'),'--once'])==0
    status=read_json(tmp_path/'repair-worker.json')
    assert status['status']=='needs_new_authorization'and status['operational'][0]['retry_authorized']is False
    assert path.read_bytes()==before
