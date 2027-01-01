"""Tests for the Modal workspace import path."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest


def test_modal_app_import_in_container_does_not_need_a_local_checkout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    monkeypatch.delenv("GTSFM_SOURCE_ROOT", raising=False)
    monkeypatch.delenv("GTSFM_REMOTE_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("visualization.modal_app", None)

    modal_app = importlib.import_module("visualization.modal_app")

    assert modal_app.app.name == "gtsfm-studio"
    assert modal_app.gtsfm_workspace is not None


def test_modal_app_import_locally_requires_a_source_checkout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MODAL_IS_REMOTE", raising=False)
    monkeypatch.delenv("GTSFM_SOURCE_ROOT", raising=False)
    monkeypatch.delenv("GTSFM_REMOTE_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("visualization.modal_app", None)

    with pytest.raises(RuntimeError, match="GTSFM_SOURCE_ROOT must point to a GTSFM source checkout"):
        importlib.import_module("visualization.modal_app")


def test_modal_source_mount_excludes_mutable_netvlad_checkpoints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Keep runtime weight downloads out of the source snapshot sent to Modal."""
    from modal.file_pattern_matcher import FilePatternMatcher

    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    sys.modules.pop("visualization.modal_app", None)
    modal_app = importlib.import_module("visualization.modal_app")
    ignored = FilePatternMatcher(*modal_app.THIRDPARTY_EXCLUDES)
    source = tmp_path / "hloc" / "netvlad.py"
    weights = tmp_path / "hloc" / "weights" / "VGG16-NetVLAD-Pitts30K.mat"
    weights.parent.mkdir(parents=True)
    source.write_text("# Model implementation\n")
    weights.write_bytes(b"partially downloaded checkpoint")

    assert not ignored(source)
    assert ignored(weights)
    weights.write_bytes(b"changed during packaging")
    assert ignored(weights)


class _FakeRequest:
    def __init__(self, method: str, path: str) -> None:
        self.method = method
        self.url = type("URL", (), {"path": path})()


def test_modal_workspace_allows_unauthenticated_catalog_and_scene_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    sys.modules.pop("visualization.modal_app", None)
    from visualization.modal_app import _is_public_workspace_read

    assert _is_public_workspace_read(_FakeRequest("GET", "/api/configuration"))
    assert _is_public_workspace_read(_FakeRequest("GET", "/api/samples"))
    assert _is_public_workspace_read(_FakeRequest("GET", "/api/scenes"))
    assert _is_public_workspace_read(_FakeRequest("GET", "/data/run/points3D.txt"))
    assert not _is_public_workspace_read(_FakeRequest("POST", "/api/jobs"))
    assert not _is_public_workspace_read(_FakeRequest("GET", "/api/jobs"))


def test_terminal_volume_reload_retries_until_results_are_visible(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Retry a failed terminal sync before treating the result volume as current."""
    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    sys.modules.pop("visualization.modal_app", None)
    modal_app = importlib.import_module("visualization.modal_app")
    output = tmp_path / "runs" / "completed"
    result = output / "results" / "points3D.txt"
    payload = {
        "id": "completed",
        "name": "completed",
        "status": "completed",
        "output_root": str(output),
        "spec": {},
    }

    class ResultVolume:
        def __init__(self) -> None:
            self.reloads = 0

        def reload(self) -> None:
            self.reloads += 1
            if self.reloads == 1:
                raise RuntimeError("Volume is temporarily unavailable")
            result.parent.mkdir(parents=True)
            result.write_text("1 0 0 0 255 0 0\n", encoding="utf-8")

    volume = ResultVolume()
    monkeypatch.setattr(modal_app, "workspace", volume)
    monkeypatch.setattr(modal_app, "job_state", {"__job_ids__": ["completed"], "completed": payload})
    manager = modal_app.ModalJobManager(tmp_path)

    first = manager.get("completed")
    assert first.status == "running"
    assert not result.exists()
    assert "Result sync is retrying" in first.log_tail[-1]

    assert manager.get("completed").status == "completed"
    assert result.read_text(encoding="utf-8") == "1 0 0 0 255 0 0\n"
    manager.list()
    assert volume.reloads == 2


@pytest.mark.parametrize("device", ["cpu", "cuda:1", "rocm:0"])
def test_modal_rejects_device_choices_it_cannot_honor_before_spawning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, device: str
) -> None:
    """Reject unsupported devices before committing inputs or allocating a GPU."""
    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    sys.modules.pop("visualization.modal_app", None)
    modal_app = importlib.import_module("visualization.modal_app")
    monkeypatch.setattr(modal_app, "job_state", {})
    manager = modal_app.ModalJobManager(tmp_path)

    with pytest.raises(ValueError, match="runs on cuda:0"):
        manager.start({"execution_target": "local", "hardware": device})
    assert manager.list() == []


@pytest.mark.parametrize("device,hardware", [("L4", "cuda:0"), ("CPU", "cpu")])
def test_terminal_state_is_published_only_after_volume_commit(monkeypatch, tmp_path, device, hardware):
    """A polling control service cannot download an uncommitted terminal result."""
    monkeypatch.setenv("GTSFM_MODAL_GPU", device)

    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    for name in ("HF_HOME", "TORCH_HOME", "TORCH_EXTENSIONS_DIR", "XDG_CACHE_HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    sys.modules.pop("visualization.modal_app", None)
    modal_app = importlib.import_module("visualization.modal_app")
    events = []
    payload = {"id": "finished", "status": "completed", "live_root": str(tmp_path / "live")}
    job = SimpleNamespace(status="completed", live_root=payload["live_root"], public=lambda: dict(payload))

    class State(dict):
        def __setitem__(self, key, value):
            events.append(("publish", value["status"]))
            super().__setitem__(key, value)

    class Volume:
        def commit(self):
            events.append(("commit", None))

    class Manager:
        def start(self, spec, *, job_id):
            assert spec["hardware"] == hardware

        def get(self, job_id):
            return job

    monkeypatch.setattr(modal_app, "workspace", Volume())
    monkeypatch.setattr(modal_app, "job_state", State())
    monkeypatch.setattr(modal_app, "WORKSPACE_MOUNT", str(tmp_path))
    monkeypatch.setattr(modal_app, "JobManager", lambda *args, **kwargs: Manager())

    assert modal_app.gtsfm_reconstruction.local("finished", {})["status"] == "completed"
    assert events == [("commit", None), ("publish", "completed")]


def test_result_download_waits_for_successful_volume_reload(monkeypatch, tmp_path):
    """Persistent volume reload failure must not produce an empty success archive."""
    from fastapi.testclient import TestClient

    from visualization.app import create_app

    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    sys.modules.pop("visualization.modal_app", None)
    modal_app = importlib.import_module("visualization.modal_app")
    payload = {"id": "finished", "status": "completed", "output_root": str(tmp_path / "runs" / "finished"), "spec": {}}

    class Volume:
        def reload(self):
            raise RuntimeError("Volume is temporarily unavailable")

    monkeypatch.setattr(modal_app, "workspace", Volume())
    monkeypatch.setattr(modal_app, "job_state", {"__job_ids__": ["finished"], "finished": payload})
    manager = modal_app.ModalJobManager(tmp_path)
    with TestClient(create_app(tmp_path, job_manager=manager)) as client:
        response = client.get("/api/jobs/finished/results")
        assert response.status_code == 409
        assert "after the run completes" in response.json()["error"]


def test_current_deployment_is_the_only_reusable_configuration(monkeypatch, tmp_path):
    """A superseded deployment cannot provide the hardware behind the current endpoint."""
    import threading

    from visualization import modal_deployment

    monkeypatch.setattr(modal_deployment, "find_source_root", lambda: tmp_path)
    monkeypatch.setattr(modal_deployment, "source_identity", lambda _: {"fingerprint": "current"})
    manager = modal_deployment.ModalDeploymentManager(lambda *_: {})
    scheduled = []

    class Thread:
        def __init__(self, *, target, args, **kwargs):
            scheduled.append(args[0])

        def start(self):
            pass

    monkeypatch.setattr(threading, "Thread", Thread)
    first = manager.start("ak-test", "as-test", "L4")
    assert manager.start("ak-test", "as-test", "L4")["id"] == first["id"]
    with pytest.raises(ValueError, match="workspace setup is active"):
        manager.start("ak-test", "as-test", "L40S")
    scheduled[-1].status = "completed"
    second = manager.start("ak-test", "as-test", "L40S")
    scheduled[-1].status = "completed"

    assert second["id"] != first["id"]
    third = manager.start("ak-test", "as-test", "L4")
    assert third["id"] != first["id"]
    scheduled[-1].status = "completed"
    cpu = manager.start("ak-test", "as-test", "CPU", cpu=2, memory_mb=8192)
    assert cpu["gpu"] == "CPU"
    assert cpu["id"] != third["id"]
    assert len(scheduled) == 4


def test_eager_gpu_status_and_native_cancellation_survive_controller_restart(monkeypatch, tmp_path):
    """The submit reply cannot overwrite early GPU progress or lose its call handle."""

    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    sys.modules.pop("visualization.modal_app", None)
    modal_app = importlib.import_module("visualization.modal_app")
    state = {}
    calls = []

    def spawn(job_id, spec):
        assert "api_key" not in spec
        state[job_id] = {**state[job_id], "status": "running", "log_tail": ["gpu began"]}
        return SimpleNamespace(object_id="fc-test")

    class Call:
        def get(self, *, timeout):
            raise TimeoutError

        def cancel(self, *, terminate_containers):
            assert terminate_containers
            calls.append("cancelled")

    def from_id(call_id):
        assert call_id == "fc-test"
        return Call()

    monkeypatch.setattr(modal_app, "job_state", state)
    monkeypatch.setattr(modal_app, "workspace", SimpleNamespace(commit=lambda: None, reload=lambda: None))
    monkeypatch.setattr(modal_app, "gtsfm_reconstruction", SimpleNamespace(spawn=spawn))
    monkeypatch.setattr(modal_app.modal, "FunctionCall", SimpleNamespace(from_id=from_id))

    manager = modal_app.ModalJobManager(tmp_path)
    created = manager.start({"hardware": "cuda:0", "api_key": "should-stay-local"})
    restored = modal_app.ModalJobManager(tmp_path)
    assert restored.get(created["id"]).public()["log_tail"] == ["gpu began"]
    with pytest.raises(ValueError, match="already running"):
        restored.start({"hardware": "cuda:0"})
    assert restored.cancel(created["id"])["status"] == "cancelled"
    assert calls == ["cancelled"]


def test_gpu_call_delivered_after_stop_does_not_start_reconstruction(monkeypatch):
    """A queued call can allocate after the controller has accepted Stop."""
    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    sys.modules.pop("visualization.modal_app", None)
    modal_app = importlib.import_module("visualization.modal_app")
    stopped = {"id": "cold-job", "status": "cancelled"}
    monkeypatch.setattr(modal_app, "job_state", {"cancel:cold-job": stopped})
    monkeypatch.setattr(
        modal_app, "JobManager", lambda *_args, **_kwargs: pytest.fail("Late GPU call started a runner")
    )

    assert modal_app.gtsfm_reconstruction.local("cold-job", {}) == stopped


def test_cpu_workspace_dispatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A CPU workspace advertises and dispatches only CPU reconstructions."""
    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    monkeypatch.setenv("GTSFM_MODAL_GPU", "CPU")
    sys.modules.pop("visualization.modal_app", None)
    app = importlib.import_module("visualization.modal_app")
    catalog = app.modal_worker_hardware()
    assert catalog["accelerator_count"] == 0
    assert catalog["platform"]["cuda"] is None
    assert [device["id"] for device in catalog["devices"]] == ["cpu"]
    assert not catalog["devices"][0]["supports_gaussian_splatting"]
    worker = Mock()
    worker.spawn.return_value = SimpleNamespace(object_id="fc-cpu")
    monkeypatch.setattr(app, "gtsfm_reconstruction", worker)
    monkeypatch.setattr(app, "job_state", {})
    monkeypatch.setattr(app, "workspace", Mock())
    manager = app.ModalJobManager(tmp_path)
    with pytest.raises(ValueError, match="runs on cpu"):
        manager.start({"hardware": "cuda:0"})
    for splat in ("gsplat", "anysplat"):
        with pytest.raises(ValueError, match="requires a GPU"):
            manager.start({"hardware": "cpu", "splat_implementation": splat})
    worker.spawn.assert_not_called()
    created = manager.start({"hardware": "cpu", "splat_implementation": "none"})
    worker.spawn.assert_called_once()
    assert worker.spawn.call_args.args[1]["hardware"] == "cpu"
    assert created["command"] == ["modal", "gtsfm_cpu_job", created["id"]]


@pytest.mark.parametrize("choice,expected_gpu", [("CPU", None), ("L4", "L4")])
def test_modal_worker_resource_request(monkeypatch: pytest.MonkeyPatch, choice: str, expected_gpu: str | None) -> None:
    """Verify the actual Modal resource request separately from the device shown in Studio."""
    import modal

    register = modal.App.function
    requests = []

    def capture(app: modal.App, *args: Any, **kwargs: Any) -> Any:
        """Record requested resources while keeping Modal's real function registration."""
        requests.append(kwargs.get("gpu"))
        return register(app, *args, **kwargs)

    monkeypatch.setenv("MODAL_IS_REMOTE", "1")
    monkeypatch.setenv("GTSFM_MODAL_GPU", choice)
    monkeypatch.setattr(modal.App, "function", capture)
    sys.modules.pop("visualization.modal_app", None)
    importlib.import_module("visualization.modal_app")
    assert requests == [expected_gpu, None]


def test_discover_modal_endpoint_closes_client_on_success_and_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise _discover_modal_endpoint with a real Modal _Client through close() on success and failure."""
    import asyncio
    import warnings

    from modal.client import _Client
    from modal.exception import AuthError
    from modal_proto import api_pb2

    from visualization.app import _discover_modal_endpoint

    created_clients: list[_Client] = []

    class _FakeStub:
        def __init__(self, *, fail: bool) -> None:
            self._fail = fail

        async def AppList(self, _request: api_pb2.AppListRequest) -> api_pb2.AppListResponse:
            if self._fail:
                raise AuthError("bad token")
            return api_pb2.AppListResponse(
                apps=[
                    api_pb2.AppListResponse.AppListItem(
                        app_id="ap-123",
                        name="gtsfm-studio",
                        description="gtsfm-studio",
                        state=api_pb2.APP_STATE_DEPLOYED,
                    )
                ]
            )

        async def AppGetLayout(self, _request: api_pb2.AppGetLayoutRequest) -> api_pb2.AppGetLayoutResponse:
            return api_pb2.AppGetLayoutResponse(
                app_layout=api_pb2.AppLayout(
                    objects=[
                        api_pb2.Object(
                            object_id="fu-123",
                            function_handle_metadata=api_pb2.FunctionHandleMetadata(
                                function_name="gtsfm_workspace",
                                web_url="https://example--gtsfm-studio-gtsfm-workspace.modal.run/",
                            ),
                        )
                    ]
                )
            )

    def _make_from_credentials(*, fail: bool):
        async def _from_credentials(token_id: str, token_secret: str) -> _Client:
            client = _Client("https://modal.test", api_pb2.CLIENT_TYPE_CLIENT, (token_id, token_secret))
            client._control_plane_stub = _FakeStub(fail=fail)
            created_clients.append(client)
            return client

        return staticmethod(_from_credentials)

    monkeypatch.setattr(_Client, "from_credentials", _make_from_credentials(fail=False))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = asyncio.run(_discover_modal_endpoint("ak-test", "as-test"))

    assert result == {
        "endpoint": "https://example--gtsfm-studio-gtsfm-workspace.modal.run",
        "app_name": "gtsfm-studio",
        "function_name": "gtsfm_workspace",
    }
    assert created_clients[-1]._closed is True
    assert not [w for w in caught if w.category.__name__ == "InternalAPIWarning"]

    monkeypatch.setattr(_Client, "from_credentials", _make_from_credentials(fail=True))
    with pytest.raises(ValueError, match="Modal rejected the token ID or secret."):
        asyncio.run(_discover_modal_endpoint("ak-bad", "as-bad"))
    assert created_clients[-1]._closed is True


def test_modal_deployment_preserves_profile_and_env_image_builder_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Use 2026.10 only as fallback when neither env nor the active Modal profile sets image_builder_version."""
    from visualization import modal_deployment

    captured_envs: list[dict[str, str]] = []

    class _FakeProcess:
        stdout = iter(())

        def wait(self) -> int:
            return 0

    def _fake_popen(_command: list[str], *, env: dict[str, str], **_kwargs) -> _FakeProcess:
        captured_envs.append(dict(env))
        return _FakeProcess()

    monkeypatch.setattr(modal_deployment.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(
        modal_deployment,
        "source_identity",
        lambda _root: {"commit": "abc1234", "dirty": False, "fingerprint": "fp-1"},
    )
    monkeypatch.delenv("MODAL_IMAGE_BUILDER_VERSION", raising=False)
    monkeypatch.delenv("MODAL_PROFILE", raising=False)

    manager = modal_deployment.ModalDeploymentManager(lambda *_args: {"endpoint": "https://example.modal.run"})

    def _run_once() -> dict[str, str]:
        deployment = modal_deployment.ModalDeployment(
            id="deploy-1", gpu="L4", token_id="ak-test", token_secret="as-test"
        )
        manager._run(deployment, tmp_path)
        return captured_envs[-1]

    # 1. No env var and no Modal config file -> falls back to 2026.10.
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "missing.toml"))
    env_default = _run_once()
    assert env_default["MODAL_IMAGE_BUILDER_VERSION"] == "2026.10"
    assert env_default["GTSFM_SOURCE_COMMIT"] == "abc1234"
    assert env_default["GTSFM_SOURCE_DIRTY"] == "0"
    assert env_default["GTSFM_SOURCE_FINGERPRINT"] == "fp-1"

    # 2. Active Modal profile specifies image_builder_version -> do not override it via env.
    config_file = tmp_path / "modal.toml"
    config_file.write_text(
        '[default]\nactive = false\n\n[custom]\nactive = true\nimage_builder_version = "2025.06"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(config_file))
    env_profile = _run_once()
    assert "MODAL_IMAGE_BUILDER_VERSION" not in env_profile

    # 3. Explicit MODAL_IMAGE_BUILDER_VERSION env var -> preserved verbatim.
    monkeypatch.setenv("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
    env_explicit = _run_once()
    assert env_explicit["MODAL_IMAGE_BUILDER_VERSION"] == "2025.06"
