"""Task routes come from an unchanged, real private DuckDB observation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

from ipfs_accelerate_py.agent_supervisor.rescue import fleet_watchdog
from test.api.test_agent_supervisor_native_catalogue_probe import (
    NAMESPACE,
    ROOT,
    TREE,
    catalogue,
)


BOARD_ID = "legal-ir-scientific"
TASK_CID = "baguqeerataska"
ABSENT_CID = "baguqeeramissing"


def _route_config(catalogue):
    database, population = catalogue
    population_sha256 = hashlib.sha256(population.read_bytes()).hexdigest()
    binding = {
        "board_namespace": NAMESPACE,
        "plan_root_cid": ROOT,
        "repository_tree_id": TREE,
        "population_sha256": population_sha256,
        "max_age_seconds": 30,
    }
    return {"boards": [{
        "id": BOARD_ID,
        "cwd": str(Path(__file__).resolve().parents[2]),
        "observation_only": True,
        "probe_profile": "native_catalogue",
        "native_catalogue_binding": binding,
        "probe": {"argv": [
            sys.executable, "-B", "-m",
            "ipfs_accelerate_py.agent_supervisor.rescue.native_catalogue_probe",
            "--board", BOARD_ID,
            "--database", str(database),
            "--population", str(population),
            "--namespace", NAMESPACE,
            "--plan-root-cid", ROOT,
            "--repository-tree-id", TREE,
            "--population-sha256", population_sha256,
            "--max-age-seconds", "30",
            "--timeout-seconds", "10",
        ]},
    }]}


def _snapshot(catalogue):
    """Keep complete task rows and physical files, not just a row count."""
    import duckdb

    database, population = catalogue
    connection = duckdb.connect(str(database), read_only=True)
    try:
        tasks = connection.execute("SELECT * FROM tasks ORDER BY task_cid").fetchall()
    finally:
        connection.close()
    files = {}
    for path in catalogue:
        metadata = path.stat()
        files[str(path)] = (
            path.read_bytes(), metadata.st_mtime_ns, metadata.st_ctime_ns,
            metadata.st_ino, metadata.st_mode, metadata.st_size,
        )
    return tasks, files, Path(str(database) + ".wal").exists()


def _assert_no_authority(result):
    assert result["action_authority"] is False
    assert result["owner_identity_verified"] is False
    assert result["completion_authority"] is False
    assert "recovery_action" not in result


def test_task_route_locates_exact_cid_in_real_readonly_catalogue(catalogue):
    config = _route_config(catalogue)
    before = _snapshot(catalogue)
    assert before[2] is False
    started = time.time()

    result = fleet_watchdog.resolve_task_route(
        config, TASK_CID, board_id=BOARD_ID, timeout_seconds=30,
    )

    assert result["status"] == "located", result
    assert result["task_cid"] == TASK_CID
    assert result["scope"] == "configured_native_authored_task_populations"
    assert len(result["matches"]) == len(result["observations"]) == 1
    match = result["matches"][0]
    assert match["status"] == "matched"
    assert match["board_id"] == BOARD_ID
    assert started <= match["checked_at_epoch"] <= time.time()
    assert match["store"] == {
        "store_generation": 3,
        "store_schema_revision": 5,
        "database_uuid": "test-database-uuid",
        "event_cursor": 7,
    }
    assert match["task"] == {
        "task_cid": TASK_CID,
        "task_alias": "LIR-9001",
        "goal_cid": "baguqeeragoal",
        "plan_cid": ROOT,
        "status": "blocked",
        "revision": 13,
    }
    assert result["observations"] == [{key: value for key, value in match.items()
                                        if key != "route"}]
    route = match["route"]
    assert route["board_id"] == BOARD_ID
    assert route["database_path"] == str(catalogue[0])
    assert route["population_path"] == str(catalogue[1])
    for key, value in config["boards"][0]["native_catalogue_binding"].items():
        assert route[key] == value
    _assert_no_authority(result)
    assert _snapshot(catalogue) == before


def test_task_route_absence_is_population_scoped_and_never_matches_alias(catalogue):
    import duckdb

    database, population = catalogue
    # Give a present task the requested string as its alias; its exact CID is
    # still different. Seal that consistent fixture before the read-only call.
    connection = duckdb.connect(str(database))
    try:
        connection.execute("UPDATE tasks SET task_alias=? WHERE task_cid=?",
                           [ABSENT_CID, TASK_CID])
    finally:
        connection.close()
    population_data = json.loads(population.read_text())
    next(task for task in population_data["tasks"]
         if task["task_cid"] == TASK_CID)["task_alias"] = ABSENT_CID
    population.write_text(json.dumps(population_data))
    config = _route_config(catalogue)
    before = _snapshot(catalogue)
    assert before[2] is False

    result = fleet_watchdog.resolve_task_route(config, ABSENT_CID, timeout_seconds=30)

    assert result["status"] == "not_in_configured_population", result
    assert result["task_cid"] == ABSENT_CID
    assert result["scope"] == "configured_native_authored_task_populations"
    assert result["absence_scope"] == "declared_authored_tasks_only"
    assert result["dependency_boundary_membership_evaluated"] is False
    assert result["matches"] == []
    assert len(result["observations"]) == 1
    observation = result["observations"][0]
    assert observation["board_id"] == BOARD_ID
    assert observation["status"] == "not_in_configured_population"
    assert observation["store"] == {
        "store_generation": 3,
        "store_schema_revision": 5,
        "database_uuid": "test-database-uuid",
        "event_cursor": 7,
    }
    assert "task" not in observation
    _assert_no_authority(result)
    assert _snapshot(catalogue) == before
