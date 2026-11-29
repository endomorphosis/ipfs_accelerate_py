"""Fleet route discovery is configuration-only; membership needs a closed read.

All stores, populations and task identities below are fictional. The native
catalogue observer is mocked: these controls never open DuckDB or start a probe.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from ipfs_accelerate_py.agent_supervisor.rescue import fleet_watchdog as fleet
from ipfs_accelerate_py.agent_supervisor.rescue import native_catalogue_probe as probe
from ipfs_accelerate_py.agent_supervisor.rescue.live_board_probe import MAX_JSON_BYTES


MODULE = "ipfs_accelerate_py.agent_supervisor.rescue.native_catalogue_probe"
TASK_CID = "baguqeerafictionalexacttask"
NOW = 1_000.0


def _board(tmp_path, identifier="legal-scientific"):
    root = tmp_path / identifier
    binding = {
        "board_namespace": "fictional-world-law",
        "plan_root_cid": "baguqeerafictionalplan",
        "repository_tree_id": "baguqeerafictionaltree",
        "population_sha256": "a" * 64,
        "max_age_seconds": 120,
    }
    argv = [
        "/usr/bin/python3", "-m", MODULE,
        "--board", identifier,
        "--database", str(root / "control.duckdb"),
        "--population", str(root / "population.json"),
        "--namespace", binding["board_namespace"],
        "--plan-root-cid", binding["plan_root_cid"],
        "--repository-tree-id", binding["repository_tree_id"],
        "--population-sha256", binding["population_sha256"],
        "--max-age-seconds", "120", "--timeout-seconds", "10",
    ]
    return {
        "id": identifier,
        "cwd": str(root),
        "probe_profile": "native_catalogue",
        "probe": {"argv": argv},
        "native_catalogue_binding": binding,
    }


def _config(tmp_path, *boards):
    return {"state_dir": str(tmp_path / "must-stay-absent"),
            "boards": list(boards) or [_board(tmp_path)]}


def _flag(board, name, value):
    argv = board["probe"]["argv"]
    argv[argv.index(name) + 1] = value


def _expected_route(board):
    argv = board["probe"]["argv"]
    value = lambda name: argv[argv.index(name) + 1]
    return {
        "board_id": board["id"],
        "database_path": value("--database"),
        "population_path": value("--population"),
        "board_namespace": value("--namespace"),
        "plan_root_cid": value("--plan-root-cid"),
        "repository_tree_id": value("--repository-tree-id"),
        "population_sha256": value("--population-sha256"),
        "max_age_seconds": 120.0,
        "timeout_seconds": 10.0,
    }


def _sample(board, *, task_cid=TASK_CID, alias="LIR-FICTIONAL"):
    task = {"task_cid": task_cid, "task_alias": alias,
            "goal_cid": "baguqeerafictionalgoal",
            "plan_cid": board["native_catalogue_binding"]["plan_root_cid"],
            "status": "blocked", "revision": 7}
    return {
        "schema": probe.SCHEMA, "board_id": board["id"],
        "health": "blocked", "complete": False,
        "completion_candidate": False, "busy": False,
        "reason_codes": ["native_catalogue_expected_blocked"],
        "details": {"native_catalogue": {
            "schema": probe.DIAGNOSTIC_SCHEMA,
            **{key: board["native_catalogue_binding"][key] for key in (
                "board_namespace", "plan_root_cid", "repository_tree_id", "population_sha256")},
            "probe_observed_at_epoch": NOW, "checked_at_epoch": NOW,
            "fresh_read": True, "completion_authority": False,
            "activation_state": "not_activated", "executor_health": "not_established",
            "tasks": [task], "task_count": 1, "counts": {"blocked": 1},
            "event_cursor": 11, "store_generation": 3,
            "store_schema_revision": 5, "database_uuid": "fictional-store-uuid",
            "database_and_wal_metadata_unchanged": True,
        }},
    }


def _observer(monkeypatch, boards, samples=None):
    reports = samples or {board["id"]: _sample(board) for board in boards}
    calls = []

    def observe(database_path, population_path, **kwargs):
        calls.append((database_path, population_path, kwargs))
        report = reports[kwargs["board_id"]]
        if isinstance(report, Exception):
            raise report
        return copy.deepcopy(report)

    monkeypatch.setattr(probe, "observe_native_catalogue", observe)
    monkeypatch.setattr(fleet.time, "time", lambda: NOW)
    monkeypatch.setattr(fleet, "command", lambda *a, **k: pytest.fail("configured argv was executed"))
    return calls


def test_discovery_returns_declared_route_without_reads_commands_or_config_mutation(tmp_path, monkeypatch):
    config = _config(tmp_path)
    before = copy.deepcopy(config)
    monkeypatch.setattr(probe, "observe_native_catalogue",
                        lambda *a, **k: pytest.fail("discovery must not read a catalogue"))
    monkeypatch.setattr(fleet, "command", lambda *a, **k: pytest.fail("discovery must not execute argv"))
    result = fleet.discover_task_routes(config)
    assert result["schema"] == "agent-supervisor/task-route-discovery@1"
    assert len(result["candidates"]) == 1
    candidate = result["candidates"][0]
    assert candidate["board_id"] == config["boards"][0]["id"]
    assert candidate["status"] == "configured"
    assert candidate["route"] == _expected_route(config["boards"][0])
    assert config == before
    assert not Path(config["state_dir"]).exists()


@pytest.mark.parametrize("mutation", [
    "relative_executable", "wrong_module", "shell_wrapper", "duplicate_flag", "unknown_flag",
    "missing_value", "relative_database", "relative_population", "board_mismatch",
    "scope_mismatch", "digest_mismatch", "age_mismatch", "missing_binding",
    "nonfinite_age", "negative_timeout", "timeout_over_probe_bound", "bad_digest",
])
def test_discovery_keeps_malformed_native_candidates_invalid(tmp_path, mutation):
    board = _board(tmp_path)
    argv = board["probe"]["argv"]
    if mutation == "relative_executable": argv[0] = "python3"
    elif mutation == "wrong_module": argv[2] = "unrelated.module"
    elif mutation == "shell_wrapper": board["probe"]["argv"] = ["/bin/sh", "-c", "echo forbidden"]
    elif mutation == "duplicate_flag": argv.extend(["--database", "/another/control.duckdb"])
    elif mutation == "unknown_flag": argv.extend(["--execute-owner-command", "true"])
    elif mutation == "missing_value": argv.pop()
    elif mutation == "relative_database": _flag(board, "--database", "control.duckdb")
    elif mutation == "relative_population": _flag(board, "--population", "population.json")
    elif mutation == "board_mismatch": _flag(board, "--board", "other-board")
    elif mutation == "scope_mismatch": board["native_catalogue_binding"]["board_namespace"] = "other"
    elif mutation == "digest_mismatch": board["native_catalogue_binding"]["population_sha256"] = "b" * 64
    elif mutation == "age_mismatch": board["native_catalogue_binding"]["max_age_seconds"] = 60
    elif mutation == "missing_binding": board.pop("native_catalogue_binding")
    elif mutation == "nonfinite_age":
        _flag(board, "--max-age-seconds", "nan")
        board["native_catalogue_binding"]["max_age_seconds"] = float("nan")
    elif mutation == "negative_timeout": _flag(board, "--timeout-seconds", "-1")
    elif mutation == "timeout_over_probe_bound": _flag(board, "--timeout-seconds", "31")
    elif mutation == "bad_digest":
        _flag(board, "--population-sha256", "not-a-sha")
        board["native_catalogue_binding"]["population_sha256"] = "not-a-sha"
    result = fleet.discover_task_routes(_config(tmp_path, board))
    assert len(result["candidates"]) == 1
    assert result["candidates"][0]["status"] == "invalid"
    assert result["candidates"][0].get("reason_code")


def test_unsupported_profiles_are_explicit_and_board_filter_is_exact(tmp_path):
    first, second = _board(tmp_path), _board(tmp_path, "other-board")
    second["probe_profile"] = "legacy"
    result = fleet.discover_task_routes(_config(tmp_path, first, second))
    assert [row["status"] for row in result["candidates"]] == ["configured", "unsupported"]
    filtered = fleet.discover_task_routes(_config(tmp_path, first, second), board_id=first["id"])
    assert [row["board_id"] for row in filtered["candidates"]] == [first["id"]]
    with pytest.raises(ValueError, match="configured"):
        fleet.discover_task_routes(_config(tmp_path, first, second), board_id="absent")


def test_duplicate_board_identifiers_do_not_produce_configured_authority(tmp_path):
    board = _board(tmp_path)
    with pytest.raises(ValueError):
        fleet.discover_task_routes(_config(tmp_path, board, copy.deepcopy(board)))


def test_resolver_observes_directly_and_locates_exact_cid_with_bound_timeout(tmp_path, monkeypatch):
    board = _board(tmp_path)
    calls = _observer(monkeypatch, [board])
    config = _config(tmp_path, board)
    before = copy.deepcopy(config)
    result = fleet.resolve_task_route(config, TASK_CID, timeout_seconds=4)
    assert result["status"] == "located"
    assert len(result["matches"]) == len(result["observations"]) == 1
    assert TASK_CID in json.dumps(result["matches"])
    assert len(calls) == 1
    database, population, kwargs = calls[0]
    assert str(database) == _expected_route(board)["database_path"]
    assert str(population) == _expected_route(board)["population_path"]
    assert 0 < kwargs["timeout_seconds"] <= 4
    assert kwargs["board_id"] == board["id"]
    for key in ("board_namespace", "plan_root_cid", "repository_tree_id", "population_sha256"):
        assert kwargs[key] == board["native_catalogue_binding"][key]
    assert config == before and not Path(config["state_dir"]).exists()


def test_alias_is_not_an_exact_cid_match(tmp_path, monkeypatch):
    board = _board(tmp_path)
    _observer(monkeypatch, [board], {board["id"]: _sample(board, task_cid="baguqeeraother", alias=TASK_CID)})
    result = fleet.resolve_task_route(_config(tmp_path, board), TASK_CID)
    assert result["status"] == "not_in_configured_population"
    assert result["matches"] == []


def test_no_match_requires_all_native_candidates_to_be_observed(tmp_path, monkeypatch):
    boards = [_board(tmp_path), _board(tmp_path, "other-board")]
    reports = {board["id"]: _sample(board, task_cid="baguqeeraother") for board in boards}
    calls = _observer(monkeypatch, boards, reports)
    result = fleet.resolve_task_route(_config(tmp_path, *boards), TASK_CID)
    assert result["status"] == "not_in_configured_population"
    assert result["matches"] == [] and len(calls) == len(result["observations"]) == 2


def test_two_exact_matching_routes_are_ambiguous(tmp_path, monkeypatch):
    boards = [_board(tmp_path), _board(tmp_path, "other-board")]
    _observer(monkeypatch, boards)
    result = fleet.resolve_task_route(_config(tmp_path, *boards), TASK_CID)
    assert result["status"] == "ambiguous" and len(result["matches"]) == 2


@pytest.mark.parametrize("unknown_kind", ["unreadable", "invalid_configuration", "invalid_report"])
def test_one_match_plus_unknown_native_candidate_is_not_unique_location(tmp_path, monkeypatch, unknown_kind):
    boards = [_board(tmp_path), _board(tmp_path, "other-board")]
    reports = {board["id"]: _sample(board) for board in boards}
    if unknown_kind == "unreadable": reports[boards[1]["id"]] = OSError("fictional unavailable store")
    elif unknown_kind == "invalid_configuration": boards[1].pop("native_catalogue_binding")
    else: reports[boards[1]["id"]]["details"]["native_catalogue"]["fresh_read"] = False
    _observer(monkeypatch, boards, reports)
    result = fleet.resolve_task_route(_config(tmp_path, *boards), TASK_CID)
    assert result["status"] == "unavailable"


@pytest.mark.parametrize("mutation", [
    "namespace", "plan", "tree", "digest", "board", "schema", "stale", "future",
    "fresh_false", "generation_missing", "generation_bool", "generation_zero",
    "schema_revision_missing", "database_identity_missing", "metadata_changed", "authority_true",
])
def test_invalid_closed_read_evidence_cannot_establish_membership(tmp_path, monkeypatch, mutation):
    board = _board(tmp_path)
    sample = _sample(board)
    report = sample["details"]["native_catalogue"]
    key_changes = {"namespace": "board_namespace", "plan": "plan_root_cid",
                   "tree": "repository_tree_id", "digest": "population_sha256"}
    if mutation in key_changes: report[key_changes[mutation]] = "wrong"
    elif mutation == "board": sample["board_id"] = "other-board"
    elif mutation == "schema": report["schema"] = "unrecognized/v1"
    elif mutation == "stale": report["probe_observed_at_epoch"] = NOW - 121
    elif mutation == "future": report["probe_observed_at_epoch"] = NOW + 1
    elif mutation == "fresh_false": report["fresh_read"] = False
    elif mutation == "generation_missing": report.pop("store_generation")
    elif mutation == "generation_bool": report["store_generation"] = True
    elif mutation == "generation_zero": report["store_generation"] = 0
    elif mutation == "schema_revision_missing": report.pop("store_schema_revision")
    elif mutation == "database_identity_missing": report.pop("database_uuid")
    elif mutation == "metadata_changed": report["database_and_wal_metadata_unchanged"] = False
    elif mutation == "authority_true": report["completion_authority"] = True
    _observer(monkeypatch, [board], {board["id"]: sample})
    result = fleet.resolve_task_route(_config(tmp_path, board), TASK_CID)
    assert result["status"] == "unavailable" and result["matches"] == []


def test_board_filter_bounds_observation_without_claiming_unselected_stores(tmp_path, monkeypatch):
    boards = [_board(tmp_path), _board(tmp_path, "other-board")]
    calls = _observer(monkeypatch, boards)
    result = fleet.resolve_task_route(_config(tmp_path, *boards), TASK_CID, board_id="other-board")
    assert result["status"] == "located"
    assert len(calls) == 1 and calls[0][2]["board_id"] == "other-board"


def test_shared_deadline_exhaustion_never_starts_the_next_native_observer(tmp_path, monkeypatch):
    boards = [_board(tmp_path), _board(tmp_path, "other-board")]
    clock = [100.0]
    calls = []
    monkeypatch.setattr(fleet.time, "time", lambda: NOW)
    monkeypatch.setattr(fleet.time, "monotonic", lambda: clock[0])

    def observe(database_path, population_path, **kwargs):
        calls.append(kwargs)
        assert len(calls) == 1, "expired shared deadline started another observer"
        assert 0 < kwargs["timeout_seconds"] <= 4
        clock[0] = 104.25  # The first observation returned after the total deadline.
        return _sample(boards[0])

    monkeypatch.setattr(probe, "observe_native_catalogue", observe)
    result = fleet.resolve_task_route(_config(tmp_path, *boards), TASK_CID, timeout_seconds=4)
    assert result["status"] == "unavailable" and result["matches"] == []
    assert len(calls) == 1 and len(result["observations"]) == 2
    assert result["observations"][1]["reason_code"] == "lookup_deadline_exhausted"


@pytest.mark.parametrize("earlier_membership", ["matched", "absent"])
def test_later_probe_cannot_retain_an_expired_earlier_match_or_absence(tmp_path, monkeypatch, earlier_membership):
    boards = [_board(tmp_path), _board(tmp_path, "other-board")]
    boards[0]["native_catalogue_binding"]["max_age_seconds"] = 5
    _flag(boards[0], "--max-age-seconds", "5")
    wall_clock, elapsed, calls = [NOW], [100.0], []
    monkeypatch.setattr(fleet.time, "time", lambda: wall_clock[0])
    monkeypatch.setattr(fleet.time, "monotonic", lambda: elapsed[0])

    def observe(database_path, population_path, **kwargs):
        calls.append(kwargs["board_id"])
        if kwargs["board_id"] == boards[0]["id"]:
            return _sample(boards[0], task_cid=TASK_CID if earlier_membership == "matched" else "baguqeeraother")
        wall_clock[0] = NOW + 6
        elapsed[0] = 101.0  # Within the shared deadline, but the first read is now stale.
        sample = _sample(boards[1], task_cid="baguqeeraother")
        for key in ("checked_at_epoch", "probe_observed_at_epoch"):
            sample["details"]["native_catalogue"][key] = wall_clock[0]
        return sample

    monkeypatch.setattr(probe, "observe_native_catalogue", observe)
    result = fleet.resolve_task_route(_config(tmp_path, *boards), TASK_CID, timeout_seconds=10)
    assert calls == [board["id"] for board in boards]
    assert result["status"] == "unavailable" and result["matches"] == []
    assert result["observations"][0]["status"] == "unavailable"


def test_dependency_boundary_occurrence_is_not_authored_membership_or_worldwide_absence(tmp_path, monkeypatch):
    board = _board(tmp_path)
    sample = _sample(board, task_cid="baguqeeraauthoredother")
    sample["details"]["native_catalogue"]["dependency_boundary"] = {
        "schema": "native-observational-dependency-graph/v1",
        "observed_task_count": 1,
        "observed_tasks": [{"task_cid": TASK_CID, "task_alias": "LIR-BOUNDARY",
                            "status": "blocked", "revision": 7,
                            "observation_role": "direct_prerequisite"}],
        "completion_authority": False, "dispatch_authority": False,
        "observed_task_completion_established": False,
    }
    _observer(monkeypatch, [board], {board["id"]: sample})
    result = fleet.resolve_task_route(_config(tmp_path, board), TASK_CID)
    assert result["status"] == "not_in_configured_population" and result["matches"] == []
    assert result["scope"] == "configured_native_authored_task_populations"
    assert result["absence_scope"] == "declared_authored_tasks_only"
    assert result["dependency_boundary_membership_evaluated"] is False
    assert result["owner_identity_verified"] is result["completion_authority"] is False


@pytest.mark.parametrize("mutation", [
    "report_list", "details_list", "diagnostic_list", "tasks_mapping", "task_not_object",
    "duplicate_cid", "task_count_mismatch", "missing_task_cid", "empty_task_cid",
])
def test_malformed_reports_and_duplicate_population_cids_refuse_location(tmp_path, monkeypatch, mutation):
    board = _board(tmp_path)
    sample = _sample(board)
    diagnostic = sample["details"]["native_catalogue"]
    if mutation == "report_list": sample = []
    elif mutation == "details_list": sample["details"] = []
    elif mutation == "diagnostic_list": sample["details"]["native_catalogue"] = []
    elif mutation == "tasks_mapping": diagnostic["tasks"] = {TASK_CID: diagnostic["tasks"][0]}
    elif mutation == "task_not_object": diagnostic["tasks"] = [TASK_CID]
    elif mutation == "duplicate_cid":
        diagnostic["tasks"].append(copy.deepcopy(diagnostic["tasks"][0]))
        diagnostic["task_count"] = 2
    elif mutation == "task_count_mismatch": diagnostic["task_count"] = 2
    elif mutation == "missing_task_cid": diagnostic["tasks"][0].pop("task_cid")
    elif mutation == "empty_task_cid":
        diagnostic["tasks"].append({**diagnostic["tasks"][0], "task_cid": ""})
        diagnostic["task_count"] = 2
    _observer(monkeypatch, [board], {board["id"]: sample})
    result = fleet.resolve_task_route(_config(tmp_path, board), TASK_CID)
    assert result["status"] == "unavailable" and result["matches"] == []


@pytest.mark.parametrize("mode", ["list", "resolve"])
def test_cli_read_route_branch_precedes_state_locks_heartbeat_and_load_config(tmp_path, monkeypatch, capsys, mode):
    config = _config(tmp_path)
    config_path = tmp_path / "fictional-config.json"
    config_path.write_text(json.dumps(config))
    before = config_path.read_bytes()
    strict_reader, reads = fleet.read_json_object, []
    def read(path, *, reject_duplicate_keys=False):
        reads.append((path, reject_duplicate_keys))
        return strict_reader(path, reject_duplicate_keys=reject_duplicate_keys)
    monkeypatch.setattr(fleet, "read_json_object", read)
    monkeypatch.setattr(fleet, "read_json", lambda *a, **k: pytest.fail("permissive config reader entered"))
    for name in ("load_config", "lock", "run_cycle", "write_json", "write_ducklake_fleet_health"):
        monkeypatch.setattr(fleet, name, lambda *a, **k: pytest.fail("stateful watchdog path entered"))
    from ipfs_accelerate_py.agent_supervisor.rescue import systemd_heartbeat
    monkeypatch.setattr(systemd_heartbeat.SystemdHeartbeat, "from_environment",
                        lambda *a, **k: pytest.fail("heartbeat must not start for route reads"))
    _observer(monkeypatch, config["boards"])
    argv = ["--config", str(config_path), "--route-board", config["boards"][0]["id"]]
    argv += ["--list-task-routes"] if mode == "list" else ["--resolve-task-cid", TASK_CID]
    assert fleet.main(argv) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["candidates"][0]["status"] == "configured" if mode == "list" else output["status"] == "located"
    assert reads == [(config_path, True)] and not Path(config["state_dir"]).exists()
    assert config_path.read_bytes() == before


@pytest.mark.parametrize("mode", ["list", "resolve"])
@pytest.mark.parametrize("duplicate_location", ["top_level", "nested_binding"])
def test_cli_rejects_actual_duplicate_json_keys_before_observation_or_state(tmp_path, monkeypatch, capsys, mode, duplicate_location):
    config = _config(tmp_path)
    raw = json.dumps(config)
    if duplicate_location == "top_level":
        raw = '{"boards": [], ' + raw[1:]
    else:
        original = '"board_namespace": "fictional-world-law"'
        assert original in raw
        raw = raw.replace(original, '"board_namespace": "discarded-other", ' + original, 1)
    config_path = tmp_path / "duplicate-config.json"
    config_path.write_text(raw)
    before = config_path.read_bytes()
    for name in ("read_json", "load_config", "lock", "run_cycle", "write_json", "write_ducklake_fleet_health"):
        monkeypatch.setattr(fleet, name, lambda *a, **k: pytest.fail("duplicate config entered watchdog state"))
    from ipfs_accelerate_py.agent_supervisor.rescue import systemd_heartbeat
    monkeypatch.setattr(systemd_heartbeat.SystemdHeartbeat, "from_environment",
                        lambda *a, **k: pytest.fail("duplicate config started heartbeat"))
    monkeypatch.setattr(probe, "observe_native_catalogue",
                        lambda *a, **k: pytest.fail("duplicate config started catalogue observation"))
    options = ["--list-task-routes"] if mode == "list" else ["--resolve-task-cid", TASK_CID]
    assert fleet.main(["--config", str(config_path), *options]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "unavailable" and result["action_authority"] is False
    assert not Path(config["state_dir"]).exists() and config_path.read_bytes() == before


def test_shared_json_reader_default_retains_legacy_last_key_behavior(tmp_path):
    path = tmp_path / "legacy-json.json"
    path.write_text('{"value": 1, "value": 2, "nested": {"value": 3, "value": 4}}')
    before = path.read_bytes()
    assert fleet.read_json_object(path) == {"value": 2, "nested": {"value": 4}}
    with pytest.raises(ValueError):
        fleet.read_json_object(path, reject_duplicate_keys=True)
    assert path.read_bytes() == before


@pytest.mark.parametrize("mode", ["list", "resolve"])
def test_cli_reports_excessive_json_nesting_without_observation_or_state(tmp_path, monkeypatch, capsys, mode):
    config = _config(tmp_path)
    depth = 10_000  # Bounded bytes; exceeds Python 3.12's separate C decoder limit.
    raw = '{"boards": [], "nested": ' + '[' * depth + '0' + ']' * depth + '}'
    assert len(raw.encode("utf-8")) < MAX_JSON_BYTES
    config_path = tmp_path / "deeply-nested-config.json"
    config_path.write_text(raw)
    before = config_path.read_bytes()
    with pytest.raises(RecursionError):
        fleet.read_json_object(config_path, reject_duplicate_keys=True)
    for name in ("read_json", "load_config", "lock", "run_cycle", "write_json", "write_ducklake_fleet_health"):
        monkeypatch.setattr(fleet, name, lambda *a, **k: pytest.fail("nested config entered watchdog state"))
    from ipfs_accelerate_py.agent_supervisor.rescue import systemd_heartbeat
    monkeypatch.setattr(systemd_heartbeat.SystemdHeartbeat, "from_environment",
                        lambda *a, **k: pytest.fail("nested config started heartbeat"))
    monkeypatch.setattr(probe, "observe_native_catalogue",
                        lambda *a, **k: pytest.fail("nested config started catalogue observation"))
    options = ["--list-task-routes"] if mode == "list" else ["--resolve-task-cid", TASK_CID]
    assert fleet.main(["--config", str(config_path), *options]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "unavailable" and result["action_authority"] is False
    assert not Path(config["state_dir"]).exists() and config_path.read_bytes() == before


@pytest.mark.parametrize("options", [
    ["--list-task-routes", "--apply"],
    ["--resolve-task-cid", TASK_CID, "--apply"],
    ["--list-task-routes", "--resolve-task-cid", TASK_CID],
])
def test_cli_rejects_apply_and_conflicting_route_modes_before_config_or_state(tmp_path, monkeypatch, options):
    monkeypatch.setattr(fleet, "read_json", lambda *a, **k: pytest.fail("invalid options must not read config"))
    monkeypatch.setattr(fleet, "read_json_object", lambda *a, **k: pytest.fail("invalid options must not read config"))
    monkeypatch.setattr(fleet, "load_config", lambda *a, **k: pytest.fail("invalid options entered watchdog"))
    with pytest.raises(SystemExit) as caught:
        fleet.main(["--config", str(tmp_path / "unused.json"), *options])
    assert caught.value.code != 0
