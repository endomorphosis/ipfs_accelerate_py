"""End-to-end supervisor subprocess coverage for the Grok CLI provider."""

from __future__ import annotations

import importlib.util
import io
import os
import sys
from pathlib import Path

from ipfs_accelerate_py import llm_router
from ipfs_accelerate_py.agent_supervisor import grok_cli_runner
from ipfs_accelerate_py.agent_supervisor.todo_daemon.llm import (
    LlmRouterInvocation,
    call_llm_router,
)


def _load_legacy_physical_grok_runner():
    """Load the still-executed flat adapter without the package alias map."""

    runner_path = (
        Path(__file__).resolve().parents[2]
        / "ipfs_accelerate_py"
        / "agent_supervisor"
        / "grok_cli_runner.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_test_legacy_physical_grok_runner",
        runner_path,
    )
    if spec is None or spec.loader is None:
        raise AssertionError("legacy physical Grok runner is not importable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_supervisor_child_routes_grok_through_datasets_router(monkeypatch, tmp_path) -> None:
    fake_grok = tmp_path / "grok"
    fake_grok.write_text(
        """#!/usr/bin/env python3
import json
import pathlib
import sys

args = sys.argv[1:]
prompt_path = pathlib.Path(args[args.index("--prompt-file") + 1])
prompt = prompt_path.read_text(encoding="utf-8")
model = args[args.index("--model") + 1]
print(json.dumps({
    "text": f"supervisor:{model}:{prompt}",
    "stopReason": "EndTurn",
    "sessionId": "supervisor-session",
    "requestId": "supervisor-request",
}))
""",
        encoding="utf-8",
    )
    fake_grok.chmod(0o700)

    for name in (
        "ipfs_accelerate_py_GROK_CLI_CMD",
        "IPFS_ACCELERATE_PY_GROK_CLI_CMD",
        "IPFS_ACCELERATE_AGENT_GROK_BIN",
        "GROK_CLI_CMD",
        "GROK_BIN",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("IPFS_DATASETS_PY_GROK_CLI_CMD", str(fake_grok))
    monkeypatch.setenv("IPFS_DATASETS_PY_ROUTER_CACHE", "0")
    monkeypatch.setenv("IPFS_DATASETS_PY_ROUTER_RESPONSE_CACHE", "0")
    monkeypatch.setattr(
        llm_router,
        "_host_cli_binary",
        lambda name: "/opt/host/grok" if name == "grok" else None,
    )

    assert llm_router.find_grok_cli() == str(fake_grok)

    config = LlmRouterInvocation(
        repo_root=Path(__file__).resolve().parents[2],
        provider="grok",
        model_name="grok-4.6",
        allow_local_fallback=False,
        timeout_seconds=15,
        timeout_grace_seconds=2,
        max_new_tokens=16,
        python_executable=sys.executable,
        required_effective_providers=("grok_cli",),
    )

    assert call_llm_router("child-smoke", config) == "supervisor:grok-4.6:child-smoke"


def test_grok_agent_runner_forwards_resolved_launch_policy(
    monkeypatch,
    tmp_path,
) -> None:
    captured: dict[str, object] = {}

    class FakeProcess:
        def __init__(self, cmd, **kwargs):
            self.stdout = io.StringIO("")
            self.stderr = io.StringIO("")
            self.returncode = 0

        def wait(self):
            return self.returncode

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(kwargs["env"])
        prompt_path = Path(cmd[cmd.index("--prompt-file") + 1])
        captured["prompt"] = prompt_path.read_text(encoding="utf-8")
        return FakeProcess(cmd, **kwargs)

    monkeypatch.setattr(grok_cli_runner.sys, "stdin", io.StringIO("repair the board"))
    monkeypatch.setattr(
        grok_cli_runner,
        "_select_grok_isolation_backend",
        lambda **_kwargs: grok_cli_runner.GROK_ISOLATION_GROK_SANDBOX,
    )
    monkeypatch.setattr(grok_cli_runner.subprocess, "Popen", fake_popen)

    result = grok_cli_runner.main(
        [
            "--workspace",
            str(tmp_path),
            "--grok-bin",
            "/bin/true",
            "--model",
            "grok-4.6",
            "--max-turns",
            "1234",
            "--permission-mode",
            "acceptEdits",
            "--mode",
            "agent",
        ]
    )

    assert result == 0
    assert captured["prompt"] == "repair the board"
    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert cmd[cmd.index("--model") + 1] == "grok-4.6"
    assert cmd[cmd.index("--max-turns") + 1] == "1234"
    assert cmd[cmd.index("--permission-mode") + 1] == "acceptEdits"
    assert cmd[cmd.index("--output-format") + 1] == "streaming-json"
    assert "--always-approve" in cmd


def test_grok_agent_runner_emits_private_body_free_failure_receipt(
    monkeypatch,
    tmp_path,
) -> None:
    legacy_runner = _load_legacy_physical_grok_runner()

    class FailedProcess:
        stdout = io.StringIO("")
        stderr = io.StringIO(
            '{"error":{"message":"authentication failed",'
            '"api_key":"xai-private-sentinel-4427"},"http_status":401}\n'
        )

        @staticmethod
        def wait():
            return 19

    read_fd, write_fd = os.pipe()
    monkeypatch.setenv(
        legacy_runner.TRUSTED_FAILURE_RECEIPT_FD_ENV,
        str(write_fd),
    )
    monkeypatch.setattr(legacy_runner.sys, "stdin", io.StringIO("repair"))
    monkeypatch.setattr(
        legacy_runner.subprocess,
        "Popen",
        lambda cmd, **kwargs: FailedProcess(),
    )
    try:
        result = legacy_runner.main(
            [
                "--workspace",
                str(tmp_path),
                "--grok-bin",
                "/bin/true",
                "--mode",
                "agent",
            ]
        )
        receipt = os.read(read_fd, 4096).decode("utf-8")
    finally:
        os.close(read_fd)
        try:
            os.close(write_fd)
        except OSError:
            pass

    parsed = __import__(
        "ipfs_accelerate_py.llm_router",
        fromlist=["parse_agent_cli_failure_receipt"],
    ).parse_agent_cli_failure_receipt(receipt)
    assert result == 19
    assert parsed is not None
    assert parsed[0].kind.value == "authentication_failure"
    assert parsed[2].value == "no_activity"
    assert "xai-private-sentinel-4427" not in receipt


def test_unpinned_supervisor_child_switches_exact_cli_models_once(tmp_path, monkeypatch):
    """Exercise both native argv builders with local executables and no credentials."""
    from ipfs_accelerate_py.agent_supervisor.todo_daemon.llm import call_llm_router_with_receipt

    log = tmp_path / "models.txt"
    for name, source in {
        "grok": """
record(args[args.index('--model') + 1])
assert Path(args[args.index('--prompt-file') + 1]).read_text() == 'test default'
print('quota exhausted', file=sys.stderr)
sys.exit(1)
""",
        "codex": """
record(args[args.index('-m') + 1])
assert sys.stdin.read().strip() == 'test default'
if '--output-last-message' in args:
    Path(args[args.index('--output-last-message') + 1]).write_text('second provider')
print('second provider')
""",
    }.items():
        cli = tmp_path / name
        cli.write_text(
            f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\nargs = sys.argv[1:]\n"
            f"def record(model):\n    with Path({str(log)!r}).open('a') as out: print(model, file=out)\n"
            + source
        )
        cli.chmod(0o700)

    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.defpath)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ipfs_accelerate_py_GROK_CLI_CMD", str(tmp_path / "grok"))
    monkeypatch.setenv("ipfs_accelerate_py_CODEX_MODEL", "unrelated-direct-model")
    monkeypatch.setenv("ipfs_accelerate_py_ROUTER_RESPONSE_CACHE", "0")
    invocation = LlmRouterInvocation(
        repo_root=tmp_path, python_executable=sys.executable, timeout_seconds=30,
    )
    text, receipt = call_llm_router_with_receipt("test default", invocation)
    assert text == "second provider"
    assert log.read_text().splitlines() == ["grok-4.7", "gpt-6.1-terra"]
    assert receipt.effective_provider == "codex_cli"
