"""Owner-inbox recovery through the normal daemon and temporary DuckDB stores.

All tasks, actors, generations and callbacks are fictional software fixtures.
Delivery acknowledges a notification; it grants no task or completion authority.
"""
from copy import deepcopy
import hashlib
import json

import pytest

from ipfs_accelerate_py.agent_supervisor.task_sources.control_plane_contracts import content_identity
from ipfs_accelerate_py.agent_supervisor.task_sources.control_plane_migrations import duckdb_available
from ipfs_accelerate_py.agent_supervisor.task_sources.intent_repository import task_authority_spec_cid
from ipfs_accelerate_py.agent_supervisor.todo_daemon.implementation_daemon import (
    DatabaseImplementationAuthorityError,
    DatabaseImplementationDaemon,
)
from test.api.test_agent_supervisor_control_plane_repository import _seed_generation
from test.api.test_agent_supervisor_database_implementation_daemon import _population


pytestmark = pytest.mark.skipif(not duckdb_available(), reason="DuckDB required")
OWNER = "owner:fictional-input-coordinator"
INPUT_KEY = "fictional_owner_selection"
WAITING = "task:cid:001"
INDEPENDENT = "task:cid:002"
METADATA_KEY = "owner_input_recovery_v1"
DIGEST = "sha256:" + hashlib.sha256(b"fictional missing owner input").hexdigest()
_DEFAULT = object()


def _open(tmp_path, *, handler=None, clock=None, calls=None, recovery=_DEFAULT):
    clock = [1_900_000_000_000] if clock is None else clock
    calls = [] if calls is None else calls

    def provider(attempt):
        calls.append(attempt.task_cid)
        return {"status": "ok", "task_cid": attempt.task_cid}

    def effect(attempt, provider_result):
        return {"status": "applied", "task_cid": attempt.task_cid,
                "provider_result": dict(provider_result)}

    options = ({"owner_input_owner_id": OWNER, "owner_input_handler": handler,
                "owner_input_retry_seconds": 30} if recovery is _DEFAULT else dict(recovery))
    return DatabaseImplementationDaemon(
        database_path=tmp_path / "control.duckdb",
        coordination_path=tmp_path / "coordination.duckdb",
        execution_path=tmp_path / "execution.duckdb",
        owner_session_id="session:fictional-owner-input-recovery",
        authority_mode="embedded", task_source_kind="duckdb",
        state_path=None, strategy_path=None, events_path=None, pid_path=None, queue_path=None,
        provider_fn=provider, effect_fn=effect, clock_ms=lambda: clock[0],
        lease_ms=60_000, **options,
    )


def _seed_store(daemon):
    # Reuse the existing generation fixture, supplying the UUID actually made
    # by schema installation rather than its unrelated fixture default UUID.
    with daemon.task_source.intent._connection(write=False) as connection:
        row = connection.execute(
            "SELECT value FROM control_plane_metadata WHERE key = ?", ["database_uuid"],
        ).fetchone()
        database_uuid = str(row[0])
    _seed_generation(
        daemon.database_path, database_uuid=database_uuid,
        birth_id="birth:fictional-owner-input-recovery",
    )


def _binding(daemon):
    with daemon.task_source.intent._connection(write=False) as connection:
        metadata = connection.execute(
            "SELECT value FROM control_plane_metadata WHERE key = ?", ["database_uuid"],
        ).fetchone()
        generation = connection.execute(
            "SELECT generation,schema_revision,database_uuid FROM store_generations "
            "ORDER BY generation DESC LIMIT 1",
        ).fetchone()
    assert str(metadata[0]) == str(generation[2])
    return {"schema": "agent-supervisor/owner-input-store-binding@1",
            "database_uuid": str(metadata[0]), "generation": int(generation[0]),
            "schema_revision": int(generation[1])}


def _request(daemon, task_cid=WAITING):
    task = daemon.task_source.intent.get_task(task_cid)
    return daemon.task_source.request_owner_input(
        task_cid=task_cid, owner_id=OWNER, input_key=INPUT_KEY,
        missing_fields=("original_owner_selection_receipt",),
        observed_input_digest=DIGEST, expected_revision=task["revision"],
    )


def _prepare(daemon, count=1, *, generation=True):
    daemon.materialize_population(_population(count))
    if generation:
        _seed_store(daemon)
    return _request(daemon)


def _state_raw(daemon):
    row = daemon._connection.execute(
        "SELECT value FROM daemon_execution_metadata WHERE key = ?", [METADATA_KEY],
    ).fetchone()
    return None if row is None else str(row["value"])


def _state(daemon):
    raw = _state_raw(daemon)
    return None if raw is None else json.loads(raw)


def _assert_state(daemon, *, cursor, failure_count, retry_after_ms,
                  failed_delivery_id="", error_type=""):
    state = _state(daemon)
    assert set(state) == {"schema", "owner_id", "store_binding", "cursor", "retry_after_ms",
                          "failure_count", "failed_delivery_id", "error_type"}
    assert state == {"schema": "agent-supervisor/owner-input-recovery@1",
                     "owner_id": OWNER, "store_binding": _binding(daemon),
                     "cursor": cursor, "retry_after_ms": retry_after_ms,
                     "failure_count": failure_count,
                     "failed_delivery_id": failed_delivery_id, "error_type": error_type}
    return state


def _revise_task(daemon, *, status=None, body_change=None):
    repo = daemon.task_source.intent
    current = repo.get_task(WAITING)
    body = deepcopy(dict(current["body"]))
    body.update(body_change or {})
    values = {key: deepcopy(current[key]) for key in (
        "task_cid", "task_alias", "goal_cid", "ordinal", "priority", "plan_cid",
        "objective_id", "identity", "dependencies", "outputs", "acceptance", "validations",
    )}
    return repo.upsert_task(
        **values, body=body, status=current["status"] if status is None else status,
        expected_revision=current["revision"],
    )


@pytest.mark.parametrize("recovery", [
    {"owner_input_owner_id": OWNER},
    {"owner_input_handler": lambda _row: True},
    {"owner_input_owner_id": "", "owner_input_handler": lambda _row: True},
    {"owner_input_owner_id": None, "owner_input_handler": lambda _row: True},
    {"owner_input_owner_id": OWNER, "owner_input_handler": True},
])
def test_recovery_configuration_requires_a_complete_owner_handler_pair(tmp_path, recovery):
    daemon = None
    try:
        with pytest.raises(DatabaseImplementationAuthorityError) as error:
            daemon = _open(tmp_path, recovery=recovery)
        assert str(error.value) == "owner-input delivery requires an explicit owner and callable handler"
    finally:
        if daemon is not None:
            daemon.close()


@pytest.mark.parametrize("retry", [0, 3601, True, 1.5, "30"])
def test_recovery_retry_requires_plain_bounded_seconds(tmp_path, retry):
    daemon = None
    try:
        with pytest.raises(DatabaseImplementationAuthorityError) as error:
            daemon = _open(tmp_path, recovery={
                "owner_input_owner_id": OWNER, "owner_input_handler": lambda _row: True,
                "owner_input_retry_seconds": retry,
            })
        assert str(error.value) == "owner-input retry seconds must be an integer in [1, 3600]"
    finally:
        if daemon is not None:
            daemon.close()


@pytest.mark.parametrize("retry", [1, 3600])
def test_recovery_retry_accepts_both_documented_boundaries(tmp_path, retry):
    clock = [1_900_000_000_000]
    daemon = _open(tmp_path, clock=clock, recovery={
        "owner_input_owner_id": OWNER, "owner_input_handler": lambda _row: False,
        "owner_input_retry_seconds": retry,
    })
    try:
        _prepare(daemon)
        recovery = daemon.run_once()["owner_input_recovery"]
        assert recovery["status"] == "deferred"
        assert _state(daemon)["retry_after_ms"] == clock[0] + retry * 1000
        clock[0] = _state(daemon)["retry_after_ms"]
        daemon.run_once()
        assert _state(daemon)["failure_count"] == 2
        assert _state(daemon)["retry_after_ms"] == clock[0] + min(3600, 2 * retry) * 1000
    finally:
        daemon.close()


def test_failed_notification_cannot_stop_an_independent_ready_task(tmp_path):
    clock, calls, notifications = [1_900_000_000_000], [], []

    def fail(notification):
        notifications.append(notification)
        with pytest.raises(TypeError):
            notification["owner_id"] = "owner:changed"
        assert isinstance(notification["missing_fields"], tuple)
        assert not any(isinstance(value, (dict, list)) for value in notification.values())
        raise RuntimeError("fictional callback failure detail")

    daemon = _open(tmp_path, handler=fail, clock=clock, calls=calls)
    try:
        _prepare(daemon, 2)
        before = deepcopy(dict(daemon.task_source.intent.get_task(WAITING)))
        inbox = dict(daemon.task_source.owner_input_handoffs(owner_id=OWNER)[0])
        inbox["missing_fields"] = list(inbox["missing_fields"])
        scope = content_identity(_binding(daemon))
        expected_id = content_identity({"owner_input_handoff": inbox, "delivery_scope": scope})
        result = daemon.run_once()
        recovery = result["owner_input_recovery"]
        assert recovery["status"] == "deferred"
        assert recovery["failed_delivery_id"] == expected_id
        assert recovery["error_type"] == "RuntimeError"
        assert calls == [INDEPENDENT]
        assert daemon.task_source.get(INDEPENDENT).status == "completed"
        assert dict(daemon.task_source.intent.get_task(WAITING)) == before
        assert len(notifications) == 1
        assert notifications[0]["delivery_id"] == expected_id
        assert notifications[0]["delivery_scope"] == scope
        assert notifications[0]["action_authority"] is False
        assert notifications[0]["completion_authority"] is False
        assert "fictional callback failure detail" not in json.dumps(recovery)
        _assert_state(daemon, cursor=0, failure_count=1,
                      retry_after_ms=clock[0] + 30_000,
                      failed_delivery_id=expected_id, error_type="RuntimeError")
    finally:
        daemon.close()


@pytest.mark.parametrize("acknowledgement", [1, "accepted", [True], {"ack": True}])
def test_truthy_notifications_are_not_acknowledged(tmp_path, acknowledgement):
    seen = []

    def deliver(row):
        seen.append(row["delivery_id"])
        return acknowledgement

    daemon = _open(tmp_path, handler=deliver)
    try:
        _prepare(daemon)
        recovery = daemon.run_once()["owner_input_recovery"]
        assert recovery["status"] == "deferred"
        assert recovery["cursor"] == 0
        assert recovery["error_type"] == "not_acknowledged"
        assert len(seen) == 1
        assert _state(daemon)["failed_delivery_id"] == seen[0]
        assert _state(daemon)["failure_count"] == 1
        assert daemon.task_source.get(WAITING).status == "blocked"
    finally:
        daemon.close()


def test_exact_true_acknowledges_once_and_subsequent_pass_is_idle(tmp_path):
    seen = []

    def deliver(row):
        seen.append(row["delivery_id"])
        return True

    daemon = _open(tmp_path, handler=deliver)
    try:
        request = _prepare(daemon)
        before = deepcopy(dict(daemon.task_source.intent.get_task(WAITING)))
        first = daemon.run_once()["owner_input_recovery"]
        assert first["status"] == "delivered"
        assert first["cursor"] == request.global_sequence
        assert first["delivered"] == seen
        _assert_state(daemon, cursor=request.global_sequence, failure_count=0, retry_after_ms=0)
        second = daemon.run_once()["owner_input_recovery"]
        assert second["status"] == "idle"
        assert second["cursor"] == request.global_sequence
        assert len(seen) == 1
        assert dict(daemon.task_source.intent.get_task(WAITING)) == before
    finally:
        daemon.close()


def test_failed_delivery_key_backoff_and_retry_survive_same_sidecar_restart(tmp_path):
    clock, seen = [1_900_000_000_000], []
    acknowledge = [False]

    def deliver(row):
        seen.append(row["delivery_id"])
        return acknowledge[0]

    daemon = _open(tmp_path, handler=deliver, clock=clock)
    try:
        request = _prepare(daemon)
        first = daemon.run_once()["owner_input_recovery"]
        failed_id = first["failed_delivery_id"]
        first_raw = _state_raw(daemon)
        first_deadline = _state(daemon)["retry_after_ms"]
        clock[0] = first_deadline - 1
        pending = daemon.run_once()["owner_input_recovery"]
        assert pending["status"] == "deferred" and pending["retry_pending"] is True
        assert _state_raw(daemon) == first_raw
        assert seen == [failed_id]
        clock[0] = first_deadline
        daemon.run_once()
        second_state = _state(daemon)
        assert seen == [failed_id, failed_id]
        assert second_state["failure_count"] == 2
        assert second_state["retry_after_ms"] == clock[0] + 60_000
        execution_path, before_restart = daemon.execution_path, _state_raw(daemon)
    finally:
        daemon.close()

    replacement = _open(tmp_path, handler=deliver, clock=clock)
    try:
        assert replacement.execution_path == execution_path
        assert _state_raw(replacement) == before_restart
        pending = replacement.run_once()["owner_input_recovery"]
        assert pending["retry_pending"] is True
        assert seen == [failed_id, failed_id]
        acknowledge[0] = True
        clock[0] = second_state["retry_after_ms"]
        delivered = replacement.run_once()["owner_input_recovery"]
        assert delivered["status"] == "delivered"
        assert seen == [failed_id] * 3
        _assert_state(replacement, cursor=request.global_sequence,
                      failure_count=0, retry_after_ms=0)
    finally:
        replacement.close()


def test_acknowledged_prefix_is_durable_and_failed_suffix_is_retried(tmp_path):
    clock, seen = [1_900_000_000_000], []
    reject_second = [True]

    def deliver(row):
        seen.append((row["task_cid"], row["delivery_id"]))
        return not (row["task_cid"] == INDEPENDENT and reject_second[0])

    daemon = _open(tmp_path, handler=deliver, clock=clock)
    try:
        first_request = _prepare(daemon, 3)
        second_request = _request(daemon, INDEPENDENT)
        last_request = _request(daemon, "task:cid:003")
        first = daemon.run_once()["owner_input_recovery"]
        assert first["status"] == "deferred"
        assert first["cursor"] == first_request.global_sequence
        assert len(first["delivered"]) == 1
        assert [item[0] for item in seen] == [WAITING, INDEPENDENT]
        assert first["cursor"] < second_request.global_sequence
        assert _state(daemon)["cursor"] == first_request.global_sequence
        clock[0] = _state(daemon)["retry_after_ms"]
        reject_second[0] = False
        second = daemon.run_once()["owner_input_recovery"]
        assert second["status"] == "delivered"
        assert second["cursor"] == last_request.global_sequence
        assert [item[0] for item in seen] == [WAITING, INDEPENDENT, INDEPENDENT, "task:cid:003"]
        assert seen[1] == seen[2]
        assert _state(daemon)["cursor"] == last_request.global_sequence
        assert all(daemon.task_source.get(cid).status == "blocked"
                   for cid in (WAITING, INDEPENDENT, "task:cid:003"))
    finally:
        daemon.close()


@pytest.mark.parametrize("change", ["task_status", "task_spec"])
def test_stale_current_task_is_skipped_without_delivery_or_cursor_reset(tmp_path, change):
    seen = []
    daemon = _open(tmp_path, handler=lambda row: seen.append(row) or True)
    try:
        request = _prepare(daemon)
        original_spec = task_authority_spec_cid(daemon.task_source.intent.get_task(WAITING))
        if change == "task_status":
            _revise_task(daemon, status="completed")
        else:
            _revise_task(daemon, body_change={"fictional_input_revision": "fixture:v2"})
            assert task_authority_spec_cid(daemon.task_source.intent.get_task(WAITING)) != original_spec
        before = deepcopy(dict(daemon.task_source.intent.get_task(WAITING)))
        recovery = daemon.run_once()["owner_input_recovery"]
        assert recovery["skipped"] == [request.subject_id]
        assert recovery["cursor"] == request.global_sequence
        assert recovery["delivered"] == [] and seen == []
        assert _state(daemon)["cursor"] == request.global_sequence
        assert dict(daemon.task_source.intent.get_task(WAITING)) == before
    finally:
        daemon.close()


@pytest.mark.parametrize("damage", [
    "generation", "schema_revision", "generation_uuid", "metadata_uuid",
    "missing_generation", "missing_metadata_uuid",
])
def test_store_binding_drift_refuses_delivery_and_preserves_recovery_json(tmp_path, damage):
    clock, seen = [1_900_000_000_000], []
    daemon = _open(tmp_path, handler=lambda row: seen.append(row["delivery_id"]) or False,
                   clock=clock)
    try:
        _prepare(daemon)
        daemon.run_once()
        before = _state_raw(daemon)
        clock[0] = _state(daemon)["retry_after_ms"]
        with daemon.task_source.intent._connection(write=True) as connection:
            if damage == "generation":
                connection.execute("UPDATE store_generations SET generation = generation + 1")
            elif damage == "schema_revision":
                connection.execute("UPDATE store_generations SET schema_revision = schema_revision + 1")
            elif damage == "generation_uuid":
                connection.execute("UPDATE store_generations SET database_uuid = ?",
                                   ["22222222-2222-4222-8222-222222222222"])
            elif damage == "metadata_uuid":
                connection.execute("UPDATE control_plane_metadata SET value = ? WHERE key = ?",
                                   ["22222222-2222-4222-8222-222222222222", "database_uuid"])
            elif damage == "missing_generation":
                connection.execute("DELETE FROM store_generations")
            else:
                connection.execute("DELETE FROM control_plane_metadata WHERE key = ?", ["database_uuid"])
        recovery = daemon.run_once()["owner_input_recovery"]
        assert recovery["status"] == "deferred"
        assert recovery["reason"] == "owner_input_unavailable"
        assert recovery["error_type"] == "DatabaseImplementationAuthorityError"
        assert len(seen) == 1
        assert _state_raw(daemon) == before
        assert daemon.task_source.get(WAITING).status == "blocked"
    finally:
        daemon.close()


def test_missing_store_generation_refuses_first_delivery_without_creating_state(tmp_path):
    seen, calls = [], []
    daemon = _open(tmp_path, handler=lambda row: seen.append(row) or True, calls=calls)
    try:
        _prepare(daemon, 2, generation=False)
        with daemon.task_source.intent._connection(write=True) as connection:
            connection.execute("DELETE FROM store_generations")
        assert _state_raw(daemon) is None
        recovery = daemon.run_once()["owner_input_recovery"]
        assert recovery["status"] == "deferred"
        assert recovery["reason"] == "owner_input_unavailable"
        assert recovery["error_type"] == "DatabaseImplementationAuthorityError"
        assert seen == [] and _state_raw(daemon) is None
        assert calls == [INDEPENDENT]
        assert daemon.task_source.get(INDEPENDENT).status == "completed"
        assert daemon.task_source.get(WAITING).status == "blocked"
    finally:
        daemon.close()


def test_owner_change_on_restart_cannot_reset_the_existing_cursor_or_failure(tmp_path):
    clock, seen = [1_900_000_000_000], []
    first = _open(tmp_path, handler=lambda row: seen.append(row) or False, clock=clock)
    try:
        _prepare(first)
        first.run_once()
        before = _state_raw(first)
        clock[0] = _state(first)["retry_after_ms"]
    finally:
        first.close()
    replacement = _open(tmp_path, clock=clock, recovery={
        "owner_input_owner_id": "owner:fictional-different",
        "owner_input_handler": lambda row: seen.append(row) or True,
    })
    try:
        recovery = replacement.run_once()["owner_input_recovery"]
        assert recovery["status"] == "deferred"
        assert recovery["error_type"] == "DatabaseImplementationAuthorityError"
        assert len(seen) == 1 and _state_raw(replacement) == before
    finally:
        replacement.close()


@pytest.mark.parametrize("retained", [False, True])
def test_running_and_retained_custody_precede_owner_inbox_recovery(tmp_path, retained):
    clock, seen, calls = [1_900_000_000_000], [], []
    daemon = _open(tmp_path, handler=lambda row: seen.append(row) or True,
                   clock=clock, calls=calls)
    try:
        _prepare(daemon, 2)
        attempt = daemon.claim_next()
        assert attempt.task_cid == INDEPENDENT
        attempt = daemon.commit_phase(attempt, "context")
        if retained:
            daemon.require_real_execution = True
            clock[0] += 60_001
            daemon.coordinator.expire_task_claim(
                daemon.coordinator.get_task_claim(attempt.claim_id), now_ms=clock[0],
            )
            before_attempt = daemon.get_attempt(attempt.attempt_id).to_dict()
            before_claim = daemon.coordinator.get_task_claim(attempt.claim_id).to_dict()
            before_task = daemon.task_source.get(INDEPENDENT).to_dict()
        before_metadata = _state_raw(daemon)
        result = daemon.run_once()
        assert "owner_input_recovery" not in result
        assert seen == [] and _state_raw(daemon) == before_metadata
        assert daemon.task_source.get(WAITING).status == "blocked"
        if retained:
            assert result["retained_attempts"]
            assert calls == []
            assert daemon.get_attempt(attempt.attempt_id).to_dict() == before_attempt
            assert daemon.coordinator.get_task_claim(attempt.claim_id).to_dict() == before_claim
            assert daemon.task_source.get(INDEPENDENT).to_dict() == before_task
        else:
            assert calls == [INDEPENDENT]
            assert daemon.task_source.get(INDEPENDENT).status == "completed"
    finally:
        daemon.close()


@pytest.mark.parametrize("recovery", [{}, {"owner_input_owner_id": ""},
                                      {"owner_input_owner_id": None}])
def test_disabled_default_does_not_read_deliver_or_persist_owner_inbox(tmp_path, monkeypatch, recovery):
    calls = []
    daemon = _open(tmp_path, recovery=recovery, calls=calls)

    def forbidden(**_kwargs):
        pytest.fail("disabled recovery touched the owner inbox")

    try:
        daemon.materialize_population(_population(1))
        monkeypatch.setattr(daemon.task_source, "consume_owner_input_handoffs", forbidden)
        result = daemon.run_once()
        assert "owner_input_recovery" not in result
        assert _state_raw(daemon) is None
        assert calls == [WAITING]
        assert daemon.task_source.get(WAITING).status == "completed"
    finally:
        daemon.close()


@pytest.mark.parametrize("damage", ["invalid-json", "cursor-bool", "cursor-string", "cursor-negative", "non-object"])
def test_corrupted_recovery_checkpoint_cannot_deliver_or_reset_itself(tmp_path, damage):
    seen = []
    daemon = _open(tmp_path, handler=lambda row: seen.append(row["delivery_id"]) or False)
    try:
        _prepare(daemon)
        daemon.run_once()
        assert len(seen) == 1
        before_task = deepcopy(dict(daemon.task_source.intent.get_task(WAITING)))
        checkpoint = _state(daemon)
        if damage == "invalid-json":
            corrupted = "{"
        elif damage == "non-object":
            corrupted = '["fictional-corrupted-checkpoint"]'
        else:
            checkpoint["cursor"] = {"cursor-bool": True, "cursor-string": "0", "cursor-negative": -1}[damage]
            corrupted = json.dumps(checkpoint, sort_keys=True)
        daemon._connection.execute("UPDATE daemon_execution_metadata SET value = ? WHERE key = ?",
                                   [corrupted, METADATA_KEY])
        result = daemon.run_once()["owner_input_recovery"]
        assert result["status"] == "deferred" and result["reason"] == "owner_input_unavailable"
        assert result["error_type"] == ("JSONDecodeError" if damage == "invalid-json"
                                         else "DatabaseImplementationAuthorityError")
        assert len(seen) == 1 and _state_raw(daemon) == corrupted
        assert dict(daemon.task_source.intent.get_task(WAITING)) == before_task
    finally:
        daemon.close()


def test_store_generation_changed_by_callback_cannot_receive_the_ack_cursor(tmp_path):
    seen, returned, original_checkpoints = [], [], []
    daemon = None
    def deliver(notification):
        seen.append(notification["delivery_id"])
        original_checkpoints.append(_state_raw(daemon))
        with daemon.task_source.intent._connection(write=True) as connection:
            connection.execute("UPDATE store_generations SET generation = generation + 1")
        returned.append(True)
        return True
    daemon = _open(tmp_path, handler=deliver)
    try:
        request = _prepare(daemon)
        before_task = deepcopy(dict(daemon.task_source.intent.get_task(WAITING)))
        before_binding = _binding(daemon)
        result = daemon.run_once()["owner_input_recovery"]
        assert returned == [True] and len(seen) == 1
        assert len(original_checkpoints) == 1 and original_checkpoints[0] is not None
        original = json.loads(original_checkpoints[0])
        assert original["store_binding"] == before_binding
        assert original["cursor"] == 0 < request.global_sequence
        assert _binding(daemon)["generation"] == before_binding["generation"] + 1
        assert result["status"] == "deferred" and result["reason"] == "owner_input_unavailable"
        assert result["error_type"] == "DatabaseImplementationAuthorityError"
        assert result["cursor"] == 0 and result["delivered"] == []
        assert _state_raw(daemon) == original_checkpoints[0]
        second = daemon.run_once()["owner_input_recovery"]
        assert second["error_type"] == "DatabaseImplementationAuthorityError"
        assert len(seen) == 1 and _state_raw(daemon) == original_checkpoints[0]
        assert dict(daemon.task_source.intent.get_task(WAITING)) == before_task
    finally:
        daemon.close()


def test_ack_checkpoint_write_failure_retries_same_id_after_restart(tmp_path, monkeypatch):
    clock, seen, effects, keys = [1_900_000_000_000], [], [], set()
    def deliver(notification):
        key = notification["delivery_id"]
        seen.append(key)
        # Receiver-side dedup fixture; daemon notification is at least once.
        if key not in keys:
            keys.add(key)
            effects.append(key)
        return True
    daemon = _open(tmp_path, handler=deliver, clock=clock)
    try:
        request = _prepare(daemon)
        before_task = deepcopy(dict(daemon.task_source.intent.get_task(WAITING)))
        persist, failures = daemon._persist_owner_input_recovery, []
        def fail_one_ack(state):
            if state["cursor"] > 0 and not failures:
                failures.append(state["cursor"])
                raise OSError("fictional ack checkpoint write failure")
            return persist(state)
        monkeypatch.setattr(daemon, "_persist_owner_input_recovery", fail_one_ack)
        result = daemon.run_once()["owner_input_recovery"]
        assert failures == [request.global_sequence]
        assert len(seen) == len(effects) == 1
        assert result["status"] == "deferred" and result["error_type"] == "OSError"
        assert result["cursor"] == 0 and _state(daemon)["cursor"] == 0
        assert _state(daemon)["failure_count"] == 1
        assert _state(daemon)["retry_after_ms"] == clock[0] + 30_000
        saved, deadline = _state_raw(daemon), _state(daemon)["retry_after_ms"]
        assert dict(daemon.task_source.intent.get_task(WAITING)) == before_task
    finally:
        daemon.close()
    replacement = _open(tmp_path, handler=deliver, clock=clock)
    try:
        assert _state_raw(replacement) == saved
        assert replacement.run_once()["owner_input_recovery"]["retry_pending"] is True
        assert len(seen) == len(effects) == 1
        clock[0] = deadline
        result = replacement.run_once()["owner_input_recovery"]
        assert result["status"] == "delivered" and result["cursor"] == request.global_sequence
        assert seen == [effects[0], effects[0]] and len(effects) == 1
        _assert_state(replacement, cursor=request.global_sequence, failure_count=0, retry_after_ms=0)
        assert dict(replacement.task_source.intent.get_task(WAITING)) == before_task
    finally:
        replacement.close()


def test_owner_input_retry_drives_existing_runner_wait(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.todo_daemon.implementation_daemon_runner import (
        bounded_daemon_wait_timeout,
    )

    clock, attempts = [1_900_000_000_000], []

    def unavailable(row):
        attempts.append(row["delivery_id"])
        raise ConnectionRefusedError("fictional coordinator unavailable")

    daemon = _open(tmp_path, handler=unavailable, clock=clock)
    try:
        _prepare(daemon)
        first = daemon.run_once()
        assert first["owner_input_recovery"]["status"] == "deferred"
        assert first["next_wake_after_seconds"] == 30.0
        assert bounded_daemon_wait_timeout(first, default_timeout=600) == 30.0
        saved = _state_raw(daemon)
        clock[0] += 1250
        pending = daemon.run_once()
        assert pending["owner_input_recovery"]["retry_pending"] is True
        assert pending["next_wake_after_seconds"] == 28.75
        assert bounded_daemon_wait_timeout(pending, default_timeout=600) == 28.75
        assert len(attempts) == 1
        assert _state_raw(daemon) == saved
    finally:
        daemon.close()


def test_owner_input_retry_wake_survives_restart_and_clears_after_ack(tmp_path):
    clock, acknowledge, deliveries = [1_900_000_000_000], [False], []

    def deliver(row):
        deliveries.append(row["delivery_id"])
        return acknowledge[0]

    first = _open(tmp_path, handler=deliver, clock=clock)
    try:
        request = _prepare(first)
        before_task = dict(first.task_source.intent.get_task(WAITING))
        assert first.run_once()["next_wake_after_seconds"] == 30.0
        deadline, saved = _state(first)["retry_after_ms"], _state_raw(first)
    finally:
        first.close()
    replacement = _open(tmp_path, handler=deliver, clock=clock)
    try:
        clock[0] += 10_000
        pending = replacement.run_once()
        assert pending["next_wake_after_seconds"] == 20.0
        assert pending["owner_input_recovery"]["retry_pending"] is True
        assert _state_raw(replacement) == saved
        assert len(deliveries) == 1
        acknowledge[0], clock[0] = True, deadline
        result = replacement.run_once()
        assert result["owner_input_recovery"]["status"] == "delivered"
        assert "next_wake_after_seconds" not in result
        assert len(deliveries) == 2 and deliveries[0] == deliveries[1]
        _assert_state(replacement, cursor=request.global_sequence, failure_count=0, retry_after_ms=0)
        assert dict(replacement.task_source.intent.get_task(WAITING)) == before_task
    finally:
        replacement.close()


@pytest.mark.parametrize("work_ms, expected_wait", [(20_000, 10.0), (40_000, 0.0)])
def test_owner_input_retry_wait_accounts_for_independent_work(tmp_path, monkeypatch, work_ms, expected_wait):
    clock, calls = [1_900_000_000_000], []
    daemon = _open(tmp_path, handler=lambda _row: False, clock=clock, calls=calls)
    provider = daemon._provider_fn

    def elapsed_provider(attempt):
        result = provider(attempt)
        clock[0] += work_ms
        return result

    monkeypatch.setattr(daemon, "_provider_fn", elapsed_provider)
    try:
        _prepare(daemon, count=2)
        before_task = dict(daemon.task_source.intent.get_task(WAITING))
        result = daemon.run_once()
        assert calls == [INDEPENDENT]
        assert result["implementation_result"] is not None
        assert result["next_wake_after_seconds"] == expected_wait
        assert dict(daemon.task_source.intent.get_task(WAITING)) == before_task
    finally:
        daemon.close()


@pytest.mark.parametrize("existing, expected", [
    (10.0, 10.0), (60.0, 30.0), (-5.0, 0.0),
    (None, 30.0), (True, 30.0), (float("nan"), 30.0),
    (float("inf"), 30.0), ("10", 30.0),
    (10 ** 400, 30.0), (-10 ** 400, 0.0),
])
def test_owner_input_retry_preserves_earlier_existing_wake(tmp_path, monkeypatch, existing, expected):
    daemon = _open(tmp_path, handler=lambda _row: False)
    run_impl = daemon._run_once_impl

    def existing_schedule():
        result = run_impl()
        result["next_wake_after_seconds"] = existing
        return result

    monkeypatch.setattr(daemon, "_run_once_impl", existing_schedule)
    try:
        _prepare(daemon)
        result = daemon.run_once()
        assert result["next_wake_after_seconds"] == expected
        assert _state(daemon)["failure_count"] == 1
    finally:
        daemon.close()


def test_foreign_checkpoint_cannot_publish_or_reuse_owner_retry_wake(tmp_path):
    daemon = _open(tmp_path, handler=lambda _row: False)
    try:
        _prepare(daemon)
        assert daemon.run_once()["next_wake_after_seconds"] == 30.0
        state = _state(daemon)
        state["owner_id"] = "owner:fictional-foreign"
        daemon._persist_owner_input_recovery(state)
        saved = _state_raw(daemon)
        result = daemon.run_once()
        assert result["owner_input_recovery"]["reason"] == "owner_input_unavailable"
        assert "next_wake_after_seconds" not in result
        assert _state_raw(daemon) == saved
    finally:
        daemon.close()


@pytest.mark.parametrize("invalid_clock", [True, "clock unavailable", "raises"])
def test_owner_input_retry_clock_failure_preserves_completed_pass(tmp_path, monkeypatch, invalid_clock):
    clock = [1_900_000_000_000]
    daemon = _open(tmp_path, handler=lambda _row: False, clock=clock)
    run_impl = daemon._run_once_impl

    def clock_changes_after_work():
        result = run_impl()
        if invalid_clock == "raises":
            def unavailable_clock():
                raise OSError("fictional clock unavailable")
            monkeypatch.setattr(daemon, "_clock_ms", unavailable_clock)
        else:
            clock[0] = invalid_clock
        return result

    monkeypatch.setattr(daemon, "_run_once_impl", clock_changes_after_work)
    try:
        _prepare(daemon)
        result = daemon.run_once()
        assert result["owner_input_recovery"]["status"] == "deferred"
        assert "next_wake_after_seconds" not in result
        assert _state(daemon)["failure_count"] == 1
    finally:
        daemon.close()


def test_owner_input_retry_large_deadline_remains_bounded(tmp_path):
    from ipfs_accelerate_py.agent_supervisor.todo_daemon.implementation_daemon_runner import (
        bounded_daemon_wait_timeout,
    )

    daemon = _open(tmp_path, handler=lambda _row: False)
    try:
        _prepare(daemon)
        daemon.run_once()
        state = _state(daemon)
        state["retry_after_ms"] = 10 ** 400
        daemon._persist_owner_input_recovery(state)
        saved = _state_raw(daemon)
        result = daemon.run_once()
        assert result["owner_input_recovery"]["retry_pending"] is True
        assert result["next_wake_after_seconds"] == 3600.0
        assert bounded_daemon_wait_timeout(result, default_timeout=600) == 600.0
        assert _state_raw(daemon) == saved
    finally:
        daemon.close()


def test_owner_input_retry_custody_report_failure_clears_transient(tmp_path, monkeypatch):
    from ipfs_accelerate_py.agent_supervisor.todo_daemon.retained_attempt_fairness import (
        RetainedAttemptFairness,
    )

    report = RetainedAttemptFairness.report_custody

    def broken_report(retained):
        report(retained)
        raise RuntimeError("fictional custody report failure")

    daemon = _open(tmp_path, handler=lambda _row: False)
    try:
        _prepare(daemon)
        monkeypatch.setattr(RetainedAttemptFairness, "report_custody", broken_report)
        with pytest.raises(RuntimeError, match="fictional custody report failure"):
            daemon.run_once()
        assert daemon._owner_input_retry_deadline_ms is None
        assert _state(daemon)["failure_count"] == 1
        assert _state(daemon)["retry_after_ms"] == 1_900_000_030_000
    finally:
        daemon.close()


@pytest.mark.parametrize("invalid_clock", [True, -1])
def test_owner_input_failed_clock_cannot_create_retry_checkpoint(tmp_path, invalid_clock):
    clock, snapshots = [1_900_000_000_000], []

    def failed_delivery(_row):
        snapshots.append(_state_raw(daemon))
        clock[0] = invalid_clock
        return False

    daemon = _open(tmp_path, handler=failed_delivery, clock=clock)
    try:
        _prepare(daemon)
        before_task = dict(daemon.task_source.intent.get_task(WAITING))
        daemon._owner_input_retry_deadline_ms = None
        result = daemon._drain_owner_input_handoffs()
        assert len(snapshots) == 1
        assert _state_raw(daemon) == snapshots[0]
        assert daemon._owner_input_retry_deadline_ms is None
        assert result["status"] == "deferred"
        assert result["reason"] == "owner_input_unavailable"
        _assert_state(daemon, cursor=0, failure_count=0, retry_after_ms=0)
        assert dict(daemon.task_source.intent.get_task(WAITING)) == before_task
    finally:
        daemon.close()


# Startup controls use the maintained runner; constructor spies never open stores.
def _owner_input_startup_modules():
    from ipfs_accelerate_py.agent_supervisor.todo_daemon import (
        implementation_daemon as daemon_module,
        implementation_daemon_runner as runner_module,
        native_owner_bootstrap as bootstrap_module,
    )

    return runner_module, daemon_module, bootstrap_module


def _owner_input_startup_argv(tmp_path, *, legacy=False):
    argv = [
        "--todo-path", str(tmp_path / "board.md"),
        "--state-dir", str(tmp_path / "state"),
        "--state-prefix", "fictional-startup",
        "--task-prefix", "## FICTIONAL-",
        "--worktree-root", str(tmp_path / "worktrees"),
        "--once",
    ]
    if not legacy:
        argv.extend([
            "--task-source-kind", "duckdb", "--authority-mode", "embedded",
            "--database-path", str(tmp_path / "control.duckdb"),
            "--coordination-path", str(tmp_path / "coordination.duckdb"),
        ])
    return argv


def _owner_input_startup_spies(monkeypatch, *, bootstrap_values=None):
    runner_module, daemon_module, bootstrap_module = _owner_input_startup_modules()
    calls, captured = [], {}

    def bootstrap(parsed, program):
        calls.append("bootstrap")
        captured["bootstrap_parsed"] = parsed
        captured["bootstrap_program"] = program
        return dict(bootstrap_values or {})

    def database_constructor(**kwargs):
        calls.append("database")
        captured["database_kwargs"] = kwargs
        captured["daemon"] = object()
        return captured["daemon"]

    def legacy_constructor(**kwargs):
        calls.append("legacy")
        captured["legacy_kwargs"] = kwargs
        return object()

    def bind(daemon, parsed, **kwargs):
        calls.append("bind")
        assert daemon is captured["daemon"]
        captured["binding_parsed"] = parsed
        captured["binding_kwargs"] = kwargs

    monkeypatch.setattr(bootstrap_module, "database_owner_bootstrap_kwargs", bootstrap)
    monkeypatch.setattr(daemon_module, "DatabaseImplementationDaemon", database_constructor)
    monkeypatch.setattr(daemon_module, "PortalImplementationDaemon", legacy_constructor)
    monkeypatch.setattr(runner_module, "bind_database_portal_execution_from_args", bind)
    return runner_module, daemon_module, calls, captured


def _owner_input_startup_build(runner_module, builder, parsed, tmp_path, **options):
    if builder == "portal":
        daemon, _context = runner_module.build_portal_implementation_daemon_from_args(
            parsed, repo_root=tmp_path, **options,
        )
        return daemon
    return runner_module.build_database_implementation_daemon_from_args(parsed, **options)


@pytest.mark.parametrize("builder", ["portal", "database"])
def test_owner_input_startup_direct_builders_keep_callback_and_identities(
    tmp_path, monkeypatch, builder,
):
    notifications = []

    def handler(notification):
        notifications.append(notification)
        return True

    native_process = "process:fictional-native-bootstrap"
    native_credentials = object()
    runner_module, daemon_module, calls, captured = _owner_input_startup_spies(
        monkeypatch, bootstrap_values={
            "process_instance_id": native_process,
            "state_owner_bootstrap_credentials": native_credentials,
        },
    )
    parsed = daemon_module.parse_args(_owner_input_startup_argv(tmp_path))
    parsed.owner_session_id = "session:fictional-startup-distinct"
    options = {"owner_input_owner_id": OWNER, "owner_input_handler": handler,
               "owner_input_retry_seconds": 37}
    if builder == "database":
        options["owner_session_id"] = "session:fictional-explicit-builder"
    daemon = _owner_input_startup_build(runner_module, builder, parsed, tmp_path, **options)

    assert daemon is captured["daemon"]
    values = captured["database_kwargs"]
    assert values["owner_input_owner_id"] == OWNER
    assert values["owner_input_handler"] is handler
    assert values["owner_input_retry_seconds"] == 37
    assert values["process_instance_id"] == native_process
    assert values["state_owner_bootstrap_credentials"] is native_credentials
    assert values["owner_session_id"] == (
        "session:fictional-explicit-builder" if builder == "database"
        else "session:fictional-startup-distinct"
    )
    assert captured["bootstrap_parsed"] is parsed
    assert calls == (["bootstrap", "database", "bind"] if builder == "portal"
                     else ["bootstrap", "database"])
    assert notifications == []


@pytest.mark.parametrize("builder", ["portal", "database"])
def test_owner_input_startup_default_constructor_keyword_shape(tmp_path, monkeypatch, builder):
    runner_module, daemon_module, calls, captured = _owner_input_startup_spies(monkeypatch)
    parsed = daemon_module.parse_args(_owner_input_startup_argv(tmp_path))
    common = {
        "database_path", "coordination_path", "state_dir", "state_prefix",
        "owner_session_id", "authority_mode", "task_source_kind", "quack_uri",
        "state_path", "strategy_path", "events_path", "pid_path", "queue_path",
        "require_real_execution", "task_shard_count", "task_shard_index",
        "strict_task_sharding", "execution_slice_task_cids", "execution_slice_task_ids",
    }
    specific = ({"markdown_path", "max_task_attempts", "task_prefix"} if builder == "portal"
                else {"provider_fn", "effect_fn", "validation_fn"})
    for options in ({}, {"owner_input_owner_id": None, "owner_input_handler": None,
                        "owner_input_retry_seconds": 30},
                    {"owner_input_owner_id": "", "owner_input_handler": None,
                     "owner_input_retry_seconds": 30}):
        calls.clear()
        captured.clear()
        _owner_input_startup_build(runner_module, builder, parsed, tmp_path, **options)
        assert set(captured["database_kwargs"]) == common | specific
        assert not any(key.startswith("owner_input_") for key in captured["database_kwargs"])
        assert calls == (["bootstrap", "database", "bind"] if builder == "portal"
                         else ["bootstrap", "database"])


@pytest.mark.parametrize("route", [
    "configured", "base", "namespace", "bootstrap", "namespace-bootstrap",
])
def test_owner_input_startup_runner_factories_forward_same_callback(tmp_path, monkeypatch, route):
    import logging
    from ipfs_accelerate_py.agent_supervisor.core.wrapper_utils import (
        agent_supervisor_namespace_paths,
    )

    runner_module, _daemon_module, _bootstrap_module = _owner_input_startup_modules()
    logger = logging.getLogger("test-owner-input-startup-factories")
    namespace = agent_supervisor_namespace_paths(tmp_path, "fictional_startup")
    paths = {"todo_path": tmp_path / "board.md", "state_dir": tmp_path / "state",
             "worktree_root": tmp_path / "worktrees"}
    forwarded, notifications = [], []

    def handler(notification):
        notifications.append(notification)
        return True

    def run(argv, **kwargs):
        forwarded.append((tuple(argv), kwargs))
        return "fictional-run-result"

    monkeypatch.setattr(runner_module, "run_configured_portal_implementation_daemon", run)

    def make(options):
        base = {"repo_root": tmp_path, "logger": logger, **options}
        if route == "configured":
            return runner_module.ConfiguredImplementationDaemonRunner(**base)
        if route == "base":
            return runner_module.build_configured_implementation_daemon_runner(**base)
        if route == "namespace":
            return runner_module.build_namespace_configured_implementation_daemon_runner(
                **base, namespace_paths=namespace,
            )
        bootstrap = {"ensure_paths": lambda: paths, "task_prefix": "## FICTIONAL-",
                     "state_prefix": "fictional-startup"}
        if route == "namespace-bootstrap":
            return runner_module.build_namespace_daemon_bootstrap_runner(
                **base, **bootstrap, namespace_paths=namespace,
            )
        configured = runner_module.build_configured_implementation_daemon_runner(**base)
        return runner_module.build_configured_daemon_bootstrap_runner(
            runner=configured, **bootstrap,
        )

    options = {"owner_input_owner_id": OWNER, "owner_input_handler": handler,
               "owner_input_retry_seconds": 37}
    for selected in ({}, options):
        configured = make(selected)
        if route in {"bootstrap", "namespace-bootstrap"}:
            assert configured.runner.owner_input_handler is selected.get("owner_input_handler")
            result = configured.run(["--once"])
        else:
            assert configured.owner_input_handler is selected.get("owner_input_handler")
            result = configured.run_configured(["--once"])
        assert result == "fictional-run-result"

    old_argv, old_values = forwarded[0]
    new_argv, new_values = forwarded[1]
    assert old_argv == new_argv
    assert not any(key.startswith("owner_input_") for key in old_values)
    assert {key: value for key, value in new_values.items()
            if not key.startswith("owner_input_")} == old_values
    assert {key: value for key, value in new_values.items()
            if key.startswith("owner_input_")} == options
    assert new_values["owner_input_handler"] is handler
    assert notifications == []


@pytest.mark.parametrize("builder", ["portal", "database"])
@pytest.mark.parametrize("invalid", [
    "owner-only", "handler-only", "handler-not-callable", "retry-zero",
    "retry-over-limit", "retry-bool", "retry-float", "retry-string",
])
def test_owner_input_startup_invalid_options_precede_bootstrap_and_construction(
    tmp_path, monkeypatch, builder, invalid,
):
    import logging

    runner_module, daemon_module, calls, _captured = _owner_input_startup_spies(monkeypatch)
    notifications = []

    def handler(notification):
        notifications.append(notification)
        return True

    options = {"owner_input_owner_id": OWNER, "owner_input_handler": handler}
    if invalid == "owner-only":
        del options["owner_input_handler"]
    elif invalid == "handler-only":
        del options["owner_input_owner_id"]
    elif invalid == "handler-not-callable":
        options["owner_input_handler"] = True
    else:
        options["owner_input_retry_seconds"] = {
            "retry-zero": 0, "retry-over-limit": 3601, "retry-bool": True,
            "retry-float": 1.5, "retry-string": "30",
        }[invalid]
    argv = _owner_input_startup_argv(tmp_path)
    parsed = daemon_module.parse_args(argv)
    expected = ("owner-input retry seconds must be an integer in [1, 3600]"
                if invalid.startswith("retry-") else
                "owner-input delivery requires an explicit owner and callable handler")
    with pytest.raises(DatabaseImplementationAuthorityError) as error:
        _owner_input_startup_build(runner_module, builder, parsed, tmp_path, **options)
    assert str(error.value) == expected
    assert calls == []
    with pytest.raises(DatabaseImplementationAuthorityError) as configured_error:
        configured = runner_module.build_configured_implementation_daemon_runner(
            repo_root=tmp_path, logger=logging.getLogger("test-owner-input-startup-invalid"),
            **options,
        )
        configured.run_configured(argv)
    assert str(configured_error.value) == expected
    assert calls == []
    assert notifications == []


def test_owner_input_startup_legacy_opt_in_refuses_before_constructor(tmp_path, monkeypatch):
    runner_module, daemon_module, calls, _captured = _owner_input_startup_spies(monkeypatch)
    notifications = []

    def handler(notification):
        notifications.append(notification)
        return True

    parsed = daemon_module.parse_args(_owner_input_startup_argv(tmp_path, legacy=True))
    with pytest.raises(DatabaseImplementationAuthorityError) as error:
        runner_module.build_portal_implementation_daemon_from_args(
            parsed, repo_root=tmp_path, owner_input_owner_id=OWNER,
            owner_input_handler=handler, owner_input_retry_seconds=37,
        )
    assert str(error.value) == "owner-input recovery requires a database-authoritative runner"
    assert calls == []
    assert notifications == []


@pytest.mark.parametrize("enter_before_paths", [False, True])
def test_owner_input_startup_bootstrap_and_hook_order_stays_exact(
    tmp_path, monkeypatch, enter_before_paths,
):
    import logging
    from ipfs_accelerate_py.agent_supervisor.core.wrapper_utils import (
        agent_supervisor_namespace_paths,
    )

    runner_module, daemon_module, bootstrap_module = _owner_input_startup_modules()
    events, notifications, values = [], [], {}
    paths = {"todo_path": tmp_path / "board.md", "state_dir": tmp_path / "state",
             "worktree_root": tmp_path / "worktrees"}

    def handler(notification):
        notifications.append(notification)
        return True

    def ensure_paths():
        events.append("paths")
        return paths

    def path_callback(selected):
        assert selected is paths
        events.append("path-callback")

    def hooks_factory(selected):
        assert selected is paths
        events.append("hooks-factory")
        return (
            runner_module.DaemonLoopHook("before", "before: %s",
                                        lambda context: events.append(("before", context.pass_index))),
            runner_module.DaemonLoopHook("after", "after: %s",
                                        lambda context: events.append(("after", context.pass_index))),
        )

    class Daemon:
        def __init__(self, **kwargs):
            events.append("constructor")
            values.update(kwargs)

        def run_once(self):
            events.append("run-once")
            return {"count": 1}

        def close_event_runtime(self):
            events.append("close-runtime")

    def bootstrap(_parsed, _program):
        events.append("native-bootstrap")
        return {}

    monkeypatch.setattr(bootstrap_module, "database_owner_bootstrap_kwargs", bootstrap)
    monkeypatch.setattr(daemon_module, "DatabaseImplementationDaemon", Daemon)
    monkeypatch.setattr(runner_module, "bind_database_portal_execution_from_args",
                        lambda *_args, **_kwargs: events.append("bind"))
    configured = runner_module.build_namespace_daemon_bootstrap_runner(
        repo_root=tmp_path, logger=logging.getLogger("test-owner-input-startup-order"),
        namespace_paths=agent_supervisor_namespace_paths(tmp_path, "fictional_startup"),
        ensure_paths=ensure_paths, task_prefix="## FICTIONAL-", state_prefix="fictional-startup",
        enter_runtime_environment=lambda: events.append("enter-runtime"),
        enter_runtime_before_paths=enter_before_paths, path_callbacks=(path_callback,),
        hooks_factory=hooks_factory, owner_input_owner_id=OWNER, owner_input_handler=handler,
        owner_input_retry_seconds=37,
    )
    configured.run(_owner_input_startup_argv(tmp_path))

    prefix = (["enter-runtime", "paths"] if enter_before_paths else ["paths", "enter-runtime"])
    assert events == prefix + [
        "path-callback", "hooks-factory", "native-bootstrap", "constructor", "bind",
        ("before", 0), "run-once", ("after", 0), "close-runtime",
    ]
    assert values["owner_input_handler"] is handler
    assert values["owner_input_owner_id"] == OWNER
    assert notifications == []


def test_owner_input_startup_configuration_assembly_defers_runtime_validation(tmp_path, monkeypatch):
    import logging
    from ipfs_accelerate_py.agent_supervisor.core.wrapper_utils import (
        agent_supervisor_namespace_paths,
    )

    runner_module, daemon_module, bootstrap_module = _owner_input_startup_modules()
    calls = []

    def forbidden(*_args, **_kwargs):
        calls.append("runtime")
        pytest.fail("configuration assembly must not validate, bootstrap, construct, or deliver")

    monkeypatch.setattr(daemon_module, "_validate_owner_input_recovery_options", forbidden, raising=False)
    monkeypatch.setattr(bootstrap_module, "database_owner_bootstrap_kwargs", forbidden)
    monkeypatch.setattr(daemon_module, "DatabaseImplementationDaemon", forbidden)
    monkeypatch.setattr(daemon_module, "PortalImplementationDaemon", forbidden)
    base = {"repo_root": tmp_path, "logger": logging.getLogger("test-owner-input-startup-pure"),
            "owner_input_owner_id": OWNER, "owner_input_handler": forbidden,
            "owner_input_retry_seconds": 37}
    namespace = agent_supervisor_namespace_paths(tmp_path, "fictional_startup")
    configured = runner_module.ConfiguredImplementationDaemonRunner(**base)
    ordinary = runner_module.build_configured_implementation_daemon_runner(**base)
    namespaced = runner_module.build_namespace_configured_implementation_daemon_runner(
        **base, namespace_paths=namespace,
    )
    bootstrap_options = {
        "ensure_paths": forbidden, "task_prefix": "## FICTIONAL-", "state_prefix": "fictional-startup",
        "enter_runtime_environment": forbidden, "path_callbacks": (forbidden,), "hooks_factory": forbidden,
    }
    bootstrap = runner_module.build_configured_daemon_bootstrap_runner(
        runner=ordinary, **bootstrap_options,
    )
    namespace_bootstrap = runner_module.build_namespace_daemon_bootstrap_runner(
        **base, namespace_paths=namespace, **bootstrap_options,
    )
    assert bootstrap.runner is ordinary
    for selected in (configured, ordinary, namespaced, bootstrap.runner, namespace_bootstrap.runner):
        assert selected.owner_input_owner_id == OWNER
        assert selected.owner_input_handler is forbidden
        assert selected.owner_input_retry_seconds == 37
    assert calls == []


def test_owner_input_startup_normal_configured_runner_recovers_only_blocked_task(tmp_path, monkeypatch):
    import logging

    runner_module, _daemon_module, _bootstrap_module = _owner_input_startup_modules()
    original_build = runner_module.build_portal_implementation_daemon_from_args
    created, prepared, passes, notifications, provider_calls = [], {}, [], [], []

    def handler(notification):
        notifications.append(notification)
        return True

    def forbidden_provider(*_args, **_kwargs):
        provider_calls.append("provider")
        pytest.fail("the blocked-only startup fixture must not invoke a provider or noop")

    def prepare_before_normal_loop(*args, **kwargs):
        daemon, context = original_build(*args, **kwargs)
        created.append(daemon)
        prepared["request"] = _prepare(daemon)
        prepared["task"] = deepcopy(dict(daemon.task_source.intent.get_task(WAITING)))
        monkeypatch.setattr(daemon, "_provider_fn", forbidden_provider)
        run_once = daemon.run_once

        def observe_normal_pass():
            result = run_once()
            passes.append(result)
            return result

        monkeypatch.setattr(daemon, "run_once", observe_normal_pass)
        return daemon, context

    monkeypatch.setattr(runner_module, "build_portal_implementation_daemon_from_args",
                        prepare_before_normal_loop)
    configured = runner_module.build_configured_implementation_daemon_runner(
        repo_root=tmp_path, logger=logging.getLogger("test-owner-input-startup-roundtrip"),
        owner_input_owner_id=OWNER, owner_input_handler=handler, owner_input_retry_seconds=37,
    )
    try:
        configured.run_configured(_owner_input_startup_argv(tmp_path))
        assert len(created) == len(passes) == len(notifications) == 1
        daemon = created[0]
        recovery = passes[0]["owner_input_recovery"]
        assert recovery["status"] == "delivered"
        assert recovery["delivered"] == [notifications[0]["delivery_id"]]
        assert recovery["cursor"] == prepared["request"].global_sequence
        assert notifications[0]["owner_id"] == OWNER
        assert notifications[0]["action_authority"] is False
        assert notifications[0]["completion_authority"] is False
        assert provider_calls == []
        assert passes[0].get("implementation_result") is None
        assert daemon.task_source.get(WAITING).status == "blocked"
        assert dict(daemon.task_source.intent.get_task(WAITING)) == prepared["task"]
        _assert_state(daemon, cursor=prepared["request"].global_sequence,
                      failure_count=0, retry_after_ms=0)
    finally:
        for daemon in created:
            daemon.close()
