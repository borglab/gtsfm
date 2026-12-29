"""SSH Tunnel Management Module for GTSfM Distributed Computing.

This module provides the SSHTunnelManager class and utility functions for setting up
and managing SSH tunnels between local and remote machines in a distributed GTSfM
computing environment. It handles:

- SSH tunnel establishment for Dask scheduler and worker communication
- PostgreSQL database tunneling for distributed database access
- Dask scheduler and worker process management
- Port conflict resolution and cleanup
- Process lifecycle management with proper cleanup on exit

The module is designed to work with YAML configuration files that specify cluster
topology, connection parameters, and service ports.

Authors: Zongyue Liu
"""

import atexit
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import yaml  # type: ignore
from dotenv import load_dotenv

import gtsfm.utils.logger as logger_utils

# Look for .env in the same directory as the config files
load_dotenv(os.path.join(os.path.dirname(__file__), "../configs/.env"), override=True)


logger = logger_utils.get_logger()


class SSHTunnelManager:
    """Manages SSH tunnels and Dask cluster infrastructure"""

    def __init__(self, config_file: str | Dict[str, Any]) -> None:
        """Initialize the SSH tunnel manager.

        Args:
            config_file: Path to the cluster YAML file or an already loaded configuration.

        Returns:
            None

        Raises:
            FileNotFoundError: If the configuration file cannot be found
            yaml.YAMLError: If the configuration file contains invalid YAML
        """
        self.config = config_file if isinstance(config_file, dict) else self._load_config(config_file)
        self.processes: List[subprocess.Popen] = []
        atexit.register(self.cleanup)

    def _load_config(self, config_file: str) -> Dict[str, Any]:
        """Load configuration from YAML file and merge with environment variables

        Args:
            config_file: Path to the YAML configuration file

        Returns:
            Dictionary containing the parsed configuration with env vars injected
        """
        try:
            with open(config_file, "r") as file:
                config = yaml.safe_load(file)

            # Override with environment variables if they exist
            if "SSH_USERNAME" in os.environ:
                config["username"] = os.environ["SSH_USERNAME"]

            database = config["database"]
            for key in ("host", "port", "database", "user", "password"):
                variable = f"POSTGRES_{key.upper()}"
                if variable in os.environ:
                    database[key] = os.environ[variable]
                if not database.get(key):
                    raise ValueError(f"Missing database setting {variable}")
            database["port"] = int(database["port"])

            if "DASK_WORKERS" in os.environ:
                config["workers"] = json.loads(os.environ["DASK_WORKERS"])

            return config
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            raise

    def check_port_in_use(self, port: int) -> bool:
        """Check if a port is in use

        Args:
            port: The port number to check

        Returns:
            True if the port is in use, False otherwise
        """
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            return s.connect_ex(("localhost", port)) == 0

    def kill_process_on_port(self, port: int) -> bool:
        """Terminate any process currently using the specified port.

        Uses `lsof` to identify processes using the port and sends SIGTERM to terminate them.

        Args:
            port: Port number to free up

        Returns:
            True if processes were successfully terminated or no processes found,
            False if termination failed
        """
        try:
            result = subprocess.run(["lsof", "-i", f":{port}", "-t"], capture_output=True, text=True)
            pids = result.stdout.strip().split("\n")

            if not pids or (len(pids) == 1 and not pids[0]):
                return True  # No processes found

            for pid in pids:
                if pid:
                    logger.info(f"Killing process {pid} using port {port}")
                    try:
                        os.kill(int(pid), signal.SIGTERM)
                    except ProcessLookupError:
                        continue

            max_wait = 10  # seconds
            for i in range(max_wait):
                time.sleep(1)
                if not self.check_port_in_use(port):
                    logger.info(f"Port {port} successfully freed after {i + 1} seconds")
                    return True

            # If still in use, try SIGKILL
            logger.warning(f"Port {port} still in use after SIGTERM, trying SIGKILL...")
            result = subprocess.run(["lsof", "-i", f":{port}", "-t"], capture_output=True, text=True)
            pids = result.stdout.strip().split("\n")
            for pid in pids:
                if pid:
                    try:
                        os.kill(int(pid), signal.SIGKILL)
                    except ProcessLookupError:
                        continue

            # Final check
            time.sleep(2)
            return not self.check_port_in_use(port)

        except Exception as e:
            logger.error(f"Error killing process on port {port}: {e}")
            return False

    def cleanup(self) -> None:
        """
        Terminate all started processes.

        Args:
            None

        Returns:
            None
        """
        if not self.processes:
            return
        for p in reversed(self.processes):
            if p and p.poll() is None:
                try:
                    p.terminate()
                    p.wait(timeout=5)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
        self.processes.clear()
        logger.info("All SSH tunnel processes cleaned up.")

    def setup_ssh_tunnels(self) -> None:
        """
        Establish SSH tunnels for all configured workers.

        Creates bidirectional SSH tunnels that allow:
        - Remote workers to connect back to the local Dask scheduler
        - Remote workers to access the local PostgreSQL database
        - Local machine to connect to remote worker ports

        Args:
            None

        Returns:
            None

        Raises:
            RuntimeError: If any required ports cannot be freed or SSH tunnel creation fails
        """
        username = self.config["username"]
        scheduler_port = self.config["scheduler"]["port"]
        workers = self.config["workers"]  # Now a dict {hostname: port}
        db_port = str(self.config["database"]["port"])

        # Free up ports if needed
        ports_to_check = [scheduler_port, self.config["scheduler"]["dashboard"]] + list(workers.values())

        for port in ports_to_check:
            if self.check_port_in_use(port):
                logger.info(f"Port {port} is in use. Attempting to free it...")
                if not self.kill_process_on_port(port):
                    raise RuntimeError(f"Failed to free port {port}")
                time.sleep(3)

        # Establish SSH tunnels for each worker
        for hostname, worker_port in workers.items():
            server_address = f"{username}@{hostname}"

            logger.info(f"Establishing SSH tunnel to {hostname}...")
            ssh_tunnel_cmd = [
                "ssh",
                "-N",
                "-o",
                "ExitOnForwardFailure=yes",
                "-R",
                f"{scheduler_port}:localhost:{scheduler_port}",
                "-R",
                f"{db_port}:localhost:{db_port}",
                "-L",
                f"{worker_port}:localhost:{worker_port}",
                server_address,
            ]

            ssh_tunnel_proc = subprocess.Popen(ssh_tunnel_cmd)
            self.processes.append(ssh_tunnel_proc)
            time.sleep(3)
            if ssh_tunnel_proc.poll() is not None:
                raise RuntimeError(f"SSH tunnel to {hostname} exited during startup")
            logger.info(f"SSH tunnel established. Process ID: {ssh_tunnel_proc.pid}")

    def start_dask_scheduler(self) -> subprocess.Popen:
        """
        Start the Dask scheduler process on localhost.

        Starts a Dask scheduler bound to localhost with dashboard and performs
        health checks to ensure it starts successfully.

        Args:
            None

        Returns:
            subprocess.Popen: The subprocess.Popen object for the Dask scheduler process

        Raises:
            RuntimeError: If the scheduler fails to start within the timeout period
        """
        scheduler_port = self.config["scheduler"]["port"]
        dashboard_port = self.config["scheduler"]["dashboard"]

        logger.info("Starting Dask scheduler...")
        dask_scheduler_cmd = [
            sys.executable,
            "-m",
            "distributed.cli.dask_scheduler",
            "--host",
            "localhost",
            "--port",
            str(scheduler_port),
            "--dashboard-address",
            f"localhost:{dashboard_port}",
        ]

        dask_scheduler_proc = subprocess.Popen(dask_scheduler_cmd)
        self.processes.append(dask_scheduler_proc)
        logger.info(f"Dask scheduler started. Process ID: {dask_scheduler_proc.pid}")

        time.sleep(5)

        max_retries = 10
        for i in range(max_retries):
            if self.check_port_in_use(scheduler_port):
                logger.info(f"Scheduler health check passed on attempt {i + 1}")
                break
            logger.info(f"Waiting for scheduler to start... attempt {i + 1}/{max_retries}")
            time.sleep(2)
        else:
            raise RuntimeError("Scheduler failed to start properly")

        return dask_scheduler_proc

    def start_remote_workers(self) -> List[subprocess.Popen]:
        """
        Start Dask worker processes on all configured remote servers.

        Use the remote checkout's uv interpreter directly so non-interactive SSH
        sessions do not need shell activation.

        Args:
            None

        Returns:
            List[subprocess.Popen]: List of subprocess.Popen objects for the remote worker processes

        Note:
            Workers are started without timeout to allow long-running computations.
            Death timeout set to 300 seconds for better stability.
        """
        username = self.config["username"]
        scheduler_port = self.config["scheduler"]["port"]
        workers = self.config["workers"]  # Now a dict {hostname: port}
        worker_processes = []
        remote_python = os.environ.get("GTSFM_REMOTE_PYTHON") or self.config.get("remote_python") or sys.executable

        for hostname, worker_port in workers.items():
            server_address = f"{username}@{hostname}"

            logger.info(f"Starting Dask worker on remote server {hostname}...")
            worker_cmd = [
                remote_python,
                "-m",
                "distributed.cli.dask_worker",
                f"tcp://localhost:{scheduler_port}",
                "--listen-address",
                f"tcp://127.0.0.1:{worker_port}",
                "--contact-address",
                f"tcp://localhost:{worker_port}",
                "--death-timeout",
                "300",
                "--lifetime",
                "7200",
                "--nanny-port",
                "0",
            ]
            # SSH passes the command through the remote shell, even with a local argv list.
            remote_cmd = ["ssh", "-tt", "--", server_address, "exec " + shlex.join(worker_cmd)]
            dask_worker_proc = subprocess.Popen(remote_cmd)
            self.processes.append(dask_worker_proc)
            worker_processes.append(dask_worker_proc)
            logger.info(f"Remote Dask worker started on {hostname}. Process ID: {dask_worker_proc.pid}")
            logger.info(f"  - Worker will listen on localhost:{worker_port}")
            logger.info(f"  - Connecting to scheduler at tcp://localhost:{scheduler_port}")
            time.sleep(5)  # Increased wait time for worker to stabilize

        return worker_processes

    def setup_complete_infrastructure(self) -> int:
        """
        Set up the complete distributed infrastructure in sequence.

        Performs the full setup process:
        1. Establishes SSH tunnels to all workers
        2. Starts the local Dask scheduler
        3. Starts remote Dask workers

        Args:
            None

        Returns:
            int: The port number on which the Dask scheduler is listening

        Raises:
            RuntimeError: If any step of the infrastructure setup fails
        """
        logger.info("Setting up SSH tunnels...")
        self.setup_ssh_tunnels()

        self.start_dask_scheduler()

        logger.info("Starting remote workers...")
        self.start_remote_workers()

        scheduler_port = self.config["scheduler"]["port"]
        logger.info(f"Infrastructure setup complete. Scheduler at localhost:{scheduler_port}")
        return scheduler_port


# Convenience functions for backward compatibility
def setup_cluster_infrastructure(config: Dict[str, Any]) -> Tuple[int, List[subprocess.Popen]]:
    """Legacy function for backward compatibility with existing code.

    Args:
        config: Configuration dictionary with cluster settings

    Returns:
        Tuple containing:
        - Scheduler port number
        - List of managed subprocess.Popen objects

    Note:
        This function is maintained for backward compatibility.
        New code should use SSHTunnelManager directly.
    """
    manager = SSHTunnelManager(config)
    scheduler_port = manager.setup_complete_infrastructure()
    return scheduler_port, manager.processes


# Global instance for simple usage
_tunnel_manager: Optional[SSHTunnelManager] = None


def get_tunnel_manager(config_file: str) -> SSHTunnelManager:
    """
    Get or create global tunnel manager instance.

    Args:
        config_file: Path to YAML configuration file

    Returns:
        SSHTunnelManager: The global tunnel manager instance
    """
    global _tunnel_manager
    if _tunnel_manager is None:
        _tunnel_manager = SSHTunnelManager(config_file)
    return _tunnel_manager
