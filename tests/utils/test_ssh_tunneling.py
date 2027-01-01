"""Verify how the database demo starts Dask processes in uv environments."""

import shlex
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from gtsfm.utils.ssh_tunneling import SSHTunnelManager
from scripts import local_scheduler_db_remote_worker_demo as demo


@pytest.mark.parametrize(
    "configured,override",
    [(None, None), ("/srv/gtsfm/.venv/bin/python", None), ("/old/python", "/srv/Falcon team's/.venv/bin/python")],
)
def test_tunnel_interpreters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, configured: str | None, override: str | None
) -> None:
    """The scheduler uses this interpreter and SSH preserves the selected worker path as one argument."""
    config = tmp_path / "cluster.yaml"
    config.write_text(
        "scheduler: {port: 8788, dashboard: 8787}\n"
        "database: {host: localhost, port: 5432, database: postgres}\n"
        + (f"remote_python: {configured}\n" if configured else "")
    )
    monkeypatch.setenv("SSH_USERNAME", "tester")
    monkeypatch.setenv("DASK_WORKERS", '{"falcon": 9001}')
    monkeypatch.setenv("POSTGRES_USER", "tester")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test-only")
    monkeypatch.delenv("GTSFM_REMOTE_PYTHON", raising=False)
    if override:
        monkeypatch.setenv("GTSFM_REMOTE_PYTHON", override)
    manager = SSHTunnelManager(str(config))
    with (
        patch("gtsfm.utils.ssh_tunneling.time.sleep"),
        patch.object(manager, "check_port_in_use", return_value=True),
        patch("gtsfm.utils.ssh_tunneling.subprocess.Popen") as launch,
    ):
        manager.start_dask_scheduler()
        manager.start_remote_workers()
        manager.cleanup()
    scheduler, worker = launch.call_args_list
    assert scheduler.args[0][:3] == [sys.executable, "-m", "distributed.cli.dask_scheduler"]
    assert not worker.kwargs.get("shell")
    ssh = worker.args[0]
    assert ssh[0] == "ssh" and ssh[-2] == "tester@falcon"
    command = shlex.split(ssh[-1])
    assert command[:5] == [
        "exec",
        override or configured or sys.executable,
        "-m",
        "distributed.cli.dask_worker",
        "tcp://localhost:8788",
    ]
    assert command[command.index("--contact-address") + 1] == "tcp://localhost:9001"


def test_demo_uses_shared_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the configured worker count and clean up the manager on interruption."""
    manager = Mock()
    manager.config = {"database": {}, "workers": {"falcon": 9001}}
    manager.setup_complete_infrastructure.return_value = 8788
    monkeypatch.setattr(demo, "load_dotenv", Mock())
    monkeypatch.setattr(demo, "SSHTunnelManager", Mock(return_value=manager))
    run = Mock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(demo, "run_test_computation", run)

    demo.main()

    run.assert_called_once_with({}, 8788, 1)
    manager.cleanup.assert_called_once_with()


def test_busy_port_preserves_existing_service() -> None:
    """Refuse to start the demo if another job already owns the worker port."""
    manager = SSHTunnelManager(
        {
            "username": "tester",
            "scheduler": {"port": 8786, "dashboard": 8787},
            "workers": {"falcon": 9001},
            "database": {"port": 5432},
        }
    )
    with (
        patch.object(manager, "check_port_in_use", side_effect=lambda port: port == 9001),
        patch("gtsfm.utils.ssh_tunneling.subprocess.Popen") as launch,
        patch("os.kill") as kill,
        pytest.raises(RuntimeError, match="9001 is in use"),
    ):
        manager.setup_ssh_tunnels()
    launch.assert_not_called()
    kill.assert_not_called()
