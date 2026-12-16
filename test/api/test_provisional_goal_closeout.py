"""Provisional goal closeout follows terminal tasks and does not verify them."""

from ipfs_accelerate_py.agent_supervisor.objectives.goal_completion import (
    plan_provisional_goal_closeout,
    provisional_goal_receipt,
)
from ipfs_accelerate_py.agent_supervisor.task_sources.board_stall_watchdog import (
    CATALOGUE_STORAGE_CAP_BYTES,
    closeout_storage_refusal,
)


def _goal(alias: str, parent: str = "", status: str = "open") -> dict[str, object]:
    return {
        "goal_cid": alias,
        "goal_alias": alias,
        "parent_goal_cid": parent,
        "status": status,
        "revision": 1,
    }


def _task(goal: str, status: str) -> dict[str, str]:
    return {"goal_cid": goal, "status": status}


def test_finished_leaves_and_parents_close_and_blocked_branches_stay_open() -> None:
    goals = [
        _goal("LIR-G000"),
        _goal("LIR-G010", "LIR-G000"),
        _goal("LIR-G070", "LIR-G000"),
        _goal("LIR-G090", "LIR-G010"),
        _goal("LIR-G121", "LIR-G070"),
        _goal("LIR-G123", "LIR-G070"),
    ]
    tasks = [
        _task("LIR-G090", "completed"),
        _task("LIR-G090", "skipped"),
        _task("LIR-G121", "blocked"),
        _task("LIR-G123", "completed"),
    ]
    plan = plan_provisional_goal_closeout(goals, tasks)
    assert [item["goal_alias"] for item in plan] == ["LIR-G090", "LIR-G123", "LIR-G010"]
    receipt = provisional_goal_receipt(plan[0])
    assert receipt["state"] == "provisionally_complete"
    assert receipt["completion_authority"] is False
    assert receipt["admitted"] is False
    assert receipt["legal_acceptance_claimed"] is False
    assert receipt["task_counts"] == {"completed": 1, "skipped": 1}


def test_a_goal_with_no_tasks_and_no_children_stays_open() -> None:
    assert plan_provisional_goal_closeout([_goal("LIR-EMPTY")], []) == []


def test_closeout_refuses_when_the_file_or_the_projected_blocks_meet_the_cap() -> None:
    assert (
        closeout_storage_refusal(
            size=CATALOGUE_STORAGE_CAP_BYTES,
            total_blocks=10,
            free_blocks=10,
            block_size=262144,
            reserve_blocks=2,
        )
        == "storage_cap"
    )
    assert (
        closeout_storage_refusal(
            size=131870720,
            total_blocks=503,
            free_blocks=22,
            block_size=262144,
            reserve_blocks=4,
        )
        == ""
    )
    assert (
        closeout_storage_refusal(
            size=131870720,
            total_blocks=511,
            free_blocks=0,
            block_size=262144,
            reserve_blocks=2,
        )
        == "storage_cap"
    )
