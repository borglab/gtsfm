"""Check SSH forwarding without relying on an SSH server in CI."""

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest
from distributed.deploy.ssh import Scheduler

from gtsfm.utils.ssh_cluster import TunneledSSHCluster, _ForwardedScheduler


def test_scheduler_separates_remote_and_local_addresses() -> None:
    """The worker keeps the exact remote port while the client uses a free local port."""
    scheduler = _ForwardedScheduler("falcon", {}, {})
    scheduler.address = "tcp://127.0.0.1:32123"
    listener = Mock()
    listener.get_port.return_value = 43123
    scheduler.connection = Mock(forward_local_port=AsyncMock(return_value=listener))
    with patch.object(Scheduler, "start", new_callable=AsyncMock):
        asyncio.run(scheduler.start())
    scheduler.connection.forward_local_port.assert_awaited_once_with("127.0.0.1", 0, "127.0.0.1", 32123)
    assert scheduler.address == "tcp://127.0.0.1:32123"
    assert scheduler.external_address == "tcp://127.0.0.1:43123"


@pytest.mark.parametrize(
    "hosts,dashboard",
    [(["falcon"], ":0"), (["falcon", "eagle"], ":0"), (["falcon", "falcon"], "0.0.0.0:8787")],
)
def test_invalid_tunnel_fails_before_ssh(hosts: list[str], dashboard: str) -> None:
    """Reject cross-host loopback routing and public dashboard bindings."""
    with pytest.raises(ValueError, match="same host|loopback"):
        TunneledSSHCluster(hosts, "/env/bin/python", scheduler_options={"dashboard_address": dashboard})


def test_dashboard_uses_actual_forwarded_port(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Studio link should point at the local forward even when Dask changes the remote port."""
    from distributed.deploy.spec import SpecCluster

    def start(cluster: SpecCluster, **kwargs: dict) -> None:
        """Stand in for Dask allocating ports during startup."""
        assert kwargs["scheduler"]["options"]["kwargs"]["host"] == "127.0.0.1"
        assert kwargs["workers"][0]["options"]["kwargs"]["host"] == "127.0.0.1"
        cluster.scheduler_info = {"services": {"dashboard": 39999}}
        cluster.scheduler = Mock()

    monkeypatch.setattr(SpecCluster, "__init__", start)
    forward = Mock(return_value=51111)
    monkeypatch.setattr(SpecCluster, "sync", forward)
    cluster = TunneledSSHCluster(["falcon", "falcon"], "/env/bin/python")
    forward.assert_called_once_with(cluster.scheduler.forward, 39999)
    assert cluster.dashboard_link == "http://127.0.0.1:51111/status"
