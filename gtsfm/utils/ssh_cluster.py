"""Dask SSH deployment for a scheduler and workers on one remote machine."""

import json
import shlex
from typing import Any

from distributed.comm import get_address_host_port
from distributed.deploy.spec import SpecCluster
from distributed.deploy.ssh import Scheduler, Worker
from distributed.utils import format_dashboard_link

_LOOPBACK = "127.0.0.1"


class _ForwardedScheduler(Scheduler):
    """Keep Dask's remote address for workers and advertise a local forward to the client."""

    async def forward(self, port: int) -> int:
        """Forward one remote loopback port over the scheduler's verified SSH session.

        Args:
            port: Actual port bound by Dask on the remote machine.

        Returns:
            A free local port, released when the SSH connection closes.
        """
        listener = await self.connection.forward_local_port(_LOOPBACK, 0, _LOOPBACK, port)
        return listener.get_port()

    async def start(self) -> None:
        """Open the RPC forward before SpecCluster tries to contact the scheduler."""
        await super().start()
        host, port = get_address_host_port(self.address)
        if host != _LOOPBACK:
            raise ValueError(f"Expected remote Dask scheduler on loopback, got {self.address}")
        self.external_address = f"tcp://{_LOOPBACK}:{await self.forward(port)}"


class TunneledSSHCluster(SpecCluster):
    """Use Dask's SSH scheduler and worker classes with loopback-only port forwarding."""

    def __init__(
        self,
        hosts: list[str],
        remote_python: str,
        scheduler_options: dict[str, Any] | None = None,
        worker_options: dict[str, Any] | None = None,
        connect_options: dict[str, Any] | None = None,
    ) -> None:
        """Start a single-host cluster using the same SSH alias for all processes.

        Args:
            hosts: Scheduler followed by one or more entries for the same host.
            remote_python: Absolute path to the remote uv interpreter.
            scheduler_options: Dask scheduler arguments, including optional remote ports.
            worker_options: Dask worker arguments, including n_workers per entry.
            connect_options: AsyncSSH options common to the scheduler and workers.
        """
        if len(hosts) < 2 or len(set(hosts)) != 1:
            raise ValueError("SSH tunneling requires the scheduler and all workers on the same host")
        if not remote_python.startswith("/"):
            raise ValueError("Specify the absolute remote Python path for SSH tunneling")
        scheduler = dict(scheduler_options or {})
        dashboard = str(scheduler.get("dashboard_address") or ":0")
        host, _, port = dashboard.rpartition(":")
        if host not in ("", "localhost", _LOOPBACK) or not port.isdecimal() or int(port) > 65535:
            raise ValueError("Use a loopback dashboard address such as 127.0.0.1:0")
        scheduler.setdefault("port", 0)
        scheduler.update(host=_LOOPBACK, dashboard_address=f"{_LOOPBACK}:{port}")
        worker = dict(worker_options or {}, host=_LOOPBACK)
        # distributed.deploy.ssh embeds JSON in a single-quoted remote shell argument.
        if "'" in json.dumps([worker, scheduler]):
            raise ValueError("Dask SSH options cannot contain single quotes")
        common = {
            "address": hosts[0],
            "connect_options": connect_options or {},
            "remote_python": shlex.quote(remote_python),
        }
        self._dashboard_url = ""
        super().__init__(
            scheduler={"cls": _ForwardedScheduler, "options": {**common, "kwargs": scheduler}},
            workers={i: {"cls": Worker, "options": {**common, "kwargs": worker}} for i in range(len(hosts) - 1)},
            name="TunneledSSHCluster",
        )
        try:
            dashboard_port = self.scheduler_info["services"].get("dashboard")
            if dashboard_port:
                local_port = self.sync(self.scheduler.forward, dashboard_port)
                self._dashboard_url = format_dashboard_link(_LOOPBACK, local_port)
        except Exception:
            self.close()
            raise

    @property
    def dashboard_link(self) -> str:
        """Return the local dashboard URL for Studio and the CLI."""
        return self._dashboard_url
