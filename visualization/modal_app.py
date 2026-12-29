"""Modal deployment definition for the GTSFM workspace.

This file is evaluated by ``modal deploy`` on the user's machine. It packages
the current checkout and exposes the same FastAPI workspace used locally.
"""

from __future__ import annotations

import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

import modal

from visualization.job_history import public_spec
from visualization.runtime import JobManager, ManagedJob, _utc_now


def _is_public_workspace_read(request: object) -> bool:
    """Allow the browser viewer to load catalogs and reconstruction files."""

    method = str(getattr(request, "method", "")).upper()
    path = str(getattr(getattr(request, "url", None), "path", "") or "")
    if method not in {"GET", "HEAD"}:
        return False
    if path.startswith("/data/"):
        return True
    return path in {
        "/api/configuration",
        "/api/hardware",
        "/api/samples",
        "/api/scenes",
        "/api/setup",
    }


IS_MODAL_RUNTIME = os.environ.get("MODAL_IS_REMOTE") == "1" or not modal.is_local()
# GTSFM_SOURCE_ROOT is a path on the user's machine and is valid only while
# `modal deploy` packages the checkout. Modal imports this module again inside
# the container, where the packaged source lives under /root instead.
SOURCE_ROOT = (
    Path("/root") if IS_MODAL_RUNTIME else Path(os.environ.get("GTSFM_SOURCE_ROOT", Path.cwd())).expanduser().resolve()
)
# Keep the existing deployment field for saved GPU profiles. CPU explicitly requests no accelerator.
DEVICE = os.environ.get("GTSFM_MODAL_GPU", "L40S")
CPU_ONLY = DEVICE == "CPU"
WORKER_HARDWARE = "cpu" if CPU_ONLY else "cuda:0"
WORKER_NAME = "gtsfm_cpu_job" if CPU_ONLY else "gtsfm_gpu_job"
MODAL_CPU = float(os.environ.get("GTSFM_MODAL_CPU", "8"))
MODAL_MEMORY_MB = int(os.environ.get("GTSFM_MODAL_MEMORY_MB", "65536"))
# One derived bearer key protects the workspace API. The local deploy process
# uses it to create a Modal Secret, which injects the same GTSFM_API_KEY into
# the remote container. Modal account credentials are never mounted here.
WORKSPACE_API_KEY = os.environ.get("GTSFM_API_KEY", "")
# Do not expose this path through image-build environment variables. Modal
# extends registry images before mounting Volumes, and tools such as uv/pip may
# eagerly create cache directories from those variables. A non-empty mount
# target makes the container fail before the application can start.
WORKSPACE_MOUNT = "/mnt/gtsfm-studio"
if not IS_MODAL_RUNTIME and not (SOURCE_ROOT / "pyproject.toml").is_file():
    raise RuntimeError("GTSFM_SOURCE_ROOT must point to a GTSFM source checkout")
if not IS_MODAL_RUNTIME and not WORKSPACE_API_KEY:
    raise RuntimeError("GTSFM_API_KEY is required for a protected remote workspace")
if not 1 <= MODAL_CPU <= 32:
    raise RuntimeError("GTSFM_MODAL_CPU must be between 1 and 32")
if not 4096 <= MODAL_MEMORY_MB <= 524288:
    raise RuntimeError("GTSFM_MODAL_MEMORY_MB must be between 4096 and 524288")

SOURCE_EXCLUDES = [
    "**/.git/**",
    "**/__pycache__/**",
    "**/*.pyc",
    "**/.DS_Store",
    "**/node_modules/**",
    "**/demo/**",
    "**/demos/**",
    "**/examples/**",
    "**/*.ipynb",
]
# NetVLAD downloads checkpoints here at runtime. They are not source and may be
# changing while a local experiment and a Modal deployment run concurrently.
THIRDPARTY_EXCLUDES = [*SOURCE_EXCLUDES, "**/assets/**", "**/hloc/weights/**"]

RUNTIME_ENV = {
    # Modal's Python layer can leave CC/CXX pointing at clang even though the
    # source-build image installs GCC. Native dependencies need an explicit
    # compiler selection.
    "CC": "/usr/bin/gcc",
    "CXX": "/usr/bin/g++",
    "PYTHONPATH": "/root",
    "GTSFM_MODAL_GPU": DEVICE,
    "GTSFM_MODAL_CPU": str(MODAL_CPU),
    "GTSFM_MODAL_MEMORY_MB": str(MODAL_MEMORY_MB),
}


def _build_workspace_images() -> tuple[modal.Image, modal.Image]:
    """Build and mount local sources only during deployment."""

    source_env = {
        key: os.environ[key]
        for key in ("GTSFM_SOURCE_COMMIT", "GTSFM_SOURCE_DIRTY", "GTSFM_SOURCE_FINGERPRINT")
        if key in os.environ
    }
    base_image = (
        modal.Image.debian_slim(python_version="3.12")
        if CPU_ONLY
        else modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12").entrypoint([])
    )
    worker_image = (
        base_image.apt_install(
            "build-essential",
            "git",
            "graphviz",
            "libegl1",
            "libgl1",
            "libglib2.0-0",
            "libgomp1",
            "libx11-6",
            "ninja-build",
        )
        .env(RUNTIME_ENV)
        .uv_sync(str(SOURCE_ROOT), groups=[], frozen=True, extra_options="--no-default-groups")
    )

    worker_image = (
        worker_image.env(source_env)
        .add_local_dir(SOURCE_ROOT / "gtsfm", "/root/gtsfm", ignore=SOURCE_EXCLUDES)
        .add_local_dir(SOURCE_ROOT / "visualization", "/root/visualization", ignore=SOURCE_EXCLUDES)
        .add_local_dir(SOURCE_ROOT / "thirdparty", "/root/thirdparty", ignore=THIRDPARTY_EXCLUDES)
    )

    # Browser traffic, health checks, uploads, status polling, and file downloads
    # do not require CUDA. Keep them on a small CPU image so they cannot wake or
    # hold a reconstruction worker. Only ``gtsfm_reconstruction`` below uses worker_image.
    control_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "certifi",
            "fastapi>=0.116,<1.0",
            "hydra-core==1.3.2",
            "pillow>=9.0.0",
            "python-multipart>=0.0.20,<1.0",
            "pyyaml",
            "uvicorn[standard]>=0.35,<1.0",
        )
        .env(RUNTIME_ENV)
        .env(source_env)
        .add_local_dir(SOURCE_ROOT / "gtsfm", "/root/gtsfm", ignore=SOURCE_EXCLUDES)
        .add_local_dir(SOURCE_ROOT / "visualization", "/root/visualization", ignore=SOURCE_EXCLUDES)
    )
    return worker_image, control_image


# Container hydration uses the deployed images, without local source mounts.
if IS_MODAL_RUNTIME:
    worker_image = modal.Image.debian_slim(python_version="3.12")
    control_image = modal.Image.debian_slim(python_version="3.12")
else:
    worker_image, control_image = _build_workspace_images()

app = modal.App("gtsfm-studio")
workspace = modal.Volume.from_name("gtsfm-studio-data", create_if_missing=True)
job_state = modal.Dict.from_name("gtsfm-studio-jobs", create_if_missing=True)
# Modal imports this definition both locally and inside its containers. Object
# dependencies must have the same shape in both environments, even though the
# deployed Secret's value is injected only when the function runs.
workspace_secret = modal.Secret.from_dict({"GTSFM_API_KEY": WORKSPACE_API_KEY})


def _cancelled_job(job_id: str) -> dict[str, Any] | None:
    """Read the controller's durable stop record independently of worker progress."""
    return job_state.get(f"cancel:{job_id}")


@app.function(
    image=worker_image,
    name=WORKER_NAME,
    gpu=None if CPU_ONLY else DEVICE,
    cpu=MODAL_CPU,
    memory=MODAL_MEMORY_MB,
    timeout=24 * 60 * 60,
    startup_timeout=30 * 60,
    max_containers=1,
    # Release the reconstruction worker promptly when the job completes.
    scaledown_window=2,
    # The target is intentionally absent from the image. Modal requires Volume
    # mount paths to be empty before the container starts.
    volumes={WORKSPACE_MOUNT: workspace},
)
def gtsfm_reconstruction(job_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Run exactly one reconstruction on the selected device and publish lightweight state."""
    if cancelled := _cancelled_job(job_id):
        return cancelled

    os.environ.update(
        {
            "HF_HOME": f"{WORKSPACE_MOUNT}/cache/huggingface",
            "TORCH_HOME": f"{WORKSPACE_MOUNT}/cache/torch",
            "TORCH_EXTENSIONS_DIR": f"{WORKSPACE_MOUNT}/cache/torch-extensions",
            "XDG_CACHE_HOME": f"{WORKSPACE_MOUNT}/cache",
        }
    )
    manager = JobManager(Path(WORKSPACE_MOUNT) / "results", restore_history=False)
    worker_spec = dict(spec)
    worker_spec["execution_target"] = "local"
    worker_spec["hardware"] = WORKER_HARDWARE

    def publish(payload: Mapping[str, Any]) -> None:
        state = dict(payload)
        preview = Path(str(state.get("live_root", ""))) / "live_splats.ply"
        if preview.is_file():
            state["_modal_preview_version"] = preview.stat().st_mtime_ns
        job_state[job_id] = state

    try:
        manager.start(worker_spec, job_id=job_id)
        last_committed_preview_version = 0
        while True:
            if cancelled := _cancelled_job(job_id):
                manager.shutdown()
                return cancelled
            job = manager.get(job_id)
            if job is None:
                raise RuntimeError("Modal worker lost the active job")
            payload = job.public()
            preview_path = Path(job.live_root) / "live_splats.ply"
            preview_version = preview_path.stat().st_mtime_ns if preview_path.is_file() else 0
            if preview_version > last_committed_preview_version:
                # Make the bytes visible to the CPU control service before its
                # job-state notification advertises this preview version.
                workspace.commit()
                last_committed_preview_version = preview_version
            if job.status not in {"queued", "running"}:
                # The control service may download results as soon as it sees
                # completion. Publish it only after the Volume commit finishes.
                workspace.commit()
                publish(job.public())
                return job.public()
            publish(payload)
            time.sleep(1)
    except Exception as exc:
        failed = {
            "id": job_id,
            "name": str(spec.get("name") or "gtsfm-run"),
            "status": "failed",
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "output_root": str(Path(WORKSPACE_MOUNT) / "results" / "runs" / job_id),
            "live_root": str(Path(WORKSPACE_MOUNT) / "results" / ".gtsfm" / "live" / job_id),
            "spec": public_spec(dict(spec)),
            "command": ["gtsfm", "runner"],
            "return_code": None,
            "error": str(exc),
            "log_tail": [str(exc)],
            "pid": None,
            "remote": None,
            "has_live_preview": False,
            "has_final_splat": False,
        }
        publish(failed)
        raise


class ModalJobManager(JobManager):
    """CPU-side job controller that dispatches only pipelines to the reconstruction Function."""

    def __init__(self, results_root: Path) -> None:
        super().__init__(results_root, restore_history=False)
        self._calls: dict[str, str] = {}
        self._preview_versions: dict[str, int] = {}
        self._terminal_reloads: set[str] = set()
        self._restore_jobs()

    def _restore_jobs(self) -> None:
        for job_id in (job_state.get("__job_ids__") or [])[-100:]:
            payload = job_state.get(job_id)
            if isinstance(payload, dict):
                job = self._restore_payload(payload)
                # Older workspaces wrote the call ID in the worker's status record.
                call_id = job_state.get(f"call:{job_id}") or payload.get("_modal_call_id")
                if call_id:
                    self._calls[job.id] = str(call_id)

    def _restore_payload(self, payload: Mapping[str, Any]) -> ManagedJob:
        job_id = str(payload["id"])
        job = self._jobs.get(job_id)
        if job is None:
            job = ManagedJob(
                id=job_id,
                name=str(payload.get("name") or "gtsfm-run"),
                status=str(payload.get("status") or "queued"),
                created_at=str(payload.get("created_at") or _utc_now()),
                updated_at=str(payload.get("updated_at") or _utc_now()),
                output_root=str(payload.get("output_root") or self.results_root / "runs" / job_id),
                live_root=str(payload.get("live_root") or self.runtime_root / "live" / job_id),
                spec=public_spec(dict(payload.get("spec") or {})),
                command=list(payload.get("command") or ["modal", WORKER_NAME, job_id]),
            )
            self._jobs[job_id] = job
        job.status = str(payload.get("status") or job.status)
        job.updated_at = str(payload.get("updated_at") or job.updated_at)
        job.output_root = str(payload.get("output_root") or job.output_root)
        job.live_root = str(payload.get("live_root") or job.live_root)
        job.return_code = payload.get("return_code")
        job.error = str(payload["error"]) if payload.get("error") else None
        job.log_tail = [str(line) for line in payload.get("log_tail") or []][-250:]
        return job

    def _sync(self, job: ManagedJob) -> ManagedJob:
        """Read published state and make committed results visible to the web service."""
        with self._lock:
            payload = _cancelled_job(job.id) or job_state.get(job.id)
            if not isinstance(payload, dict):
                return job
            job = self._restore_payload(payload)
            call_id = self._calls.get(job.id)
            if job.status in {"queued", "running"} and call_id:
                try:
                    completed = modal.FunctionCall.from_id(call_id).get(timeout=0)
                except TimeoutError:
                    pass
                except Exception as exc:
                    job.status = "failed"
                    job.error = f"Modal worker failed: {exc}"
                    job.updated_at = _utc_now()
                    job.log_tail.append(job.error)
                    del job.log_tail[:-250]
                    job_state[job.id] = job.public()
                else:
                    if isinstance(completed, dict):
                        job = self._restore_payload(completed)

            preview_version = int(payload.get("_modal_preview_version") or 0)
            terminal = job.status not in {"queued", "running"}
            if preview_version > self._preview_versions.get(job.id, 0) or (
                terminal and job.id not in self._terminal_reloads
            ):
                try:
                    workspace.reload()
                except Exception as exc:
                    if job.status == "completed":
                        job.status = "running"
                    job.log_tail.append(f"Result sync is retrying: {exc}")
                    del job.log_tail[:-250]
                else:
                    self._preview_versions[job.id] = preview_version
                    if terminal:
                        self._terminal_reloads.add(job.id)
            return job

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            self._sync(job)
        return super().list()

    def get(self, job_id: str) -> ManagedJob | None:
        job = super().get(job_id)
        return self._sync(job) if job is not None else None

    def start(self, spec: Mapping[str, Any], *, job_id: str | None = None) -> dict[str, Any]:
        if str(spec.get("execution_target") or "local") != "local":
            raise ValueError("The Modal control service only accepts local worker specifications")
        if str(spec.get("hardware") or WORKER_HARDWARE) != WORKER_HARDWARE:
            raise ValueError(f"This Modal workspace runs on {WORKER_HARDWARE}. Select the matching device.")
        if CPU_ONLY and (
            spec.get("splat_implementation") in {"gsplat", "anysplat"}
            or spec.get("run_gs")
            or spec.get("job_type") == "splat"
        ):
            raise ValueError("Gaussian splatting requires a GPU. Select No splats for a CPU-only run.")
        job_id = job_id or uuid.uuid4().hex[:12]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", job_id):
            raise ValueError("Job ID contains unsupported characters")
        name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(spec.get("name") or "gtsfm-run")).strip("-.") or "gtsfm-run"
        worker_spec = public_spec(dict(spec))
        worker_spec["hardware"] = WORKER_HARDWARE
        if worker_spec.get("splat_implementation") == "anysplat":
            worker_spec["config_name"] = "anysplat"
        now = _utc_now()
        job = ManagedJob(
            id=job_id,
            name=name,
            status="queued",
            created_at=now,
            updated_at=now,
            output_root=str(self.results_root / "runs" / f"{name}-{job_id}"),
            live_root=str(self.runtime_root / "live" / job_id),
            spec=worker_spec,
            command=["modal", WORKER_NAME, job_id],
        )
        # A workspace has one control container serving concurrent requests.
        # Keep admission and dispatch under one lock so they share a single slot.
        with self._lock:
            if job_id in self._jobs:
                raise ValueError("Job ID already exists")
            if any(self._sync(known).status in {"queued", "running"} for known in self._jobs.values()):
                raise ValueError("A Modal reconstruction is already running. Stop it or wait for it to finish.")
            self._jobs[job_id] = job
            try:
                workspace.commit()
                job_state[job_id] = job.public()
                known_ids = list(job_state.get("__job_ids__") or [])
                job_state["__job_ids__"] = [item for item in known_ids if item != job_id][-99:] + [job_id]
                call = gtsfm_reconstruction.spawn(job_id, worker_spec)
                self._calls[job_id] = call.object_id
                # The worker can already be publishing. Keep the controller's
                # durable cancellation handle separate from that status.
                job_state[f"call:{job_id}"] = call.object_id
            except Exception as exc:
                job.status = "failed"
                job.error = f"Unable to start Modal worker: {exc}"
                job.updated_at = _utc_now()
                job_state[job_id] = job.public()
            return job.public()

    def cancel(self, job_id: str) -> dict[str, Any]:
        """Stop the active call and persist the terminal state for the workspace."""
        with self._lock:
            job = self.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if job.status not in {"queued", "running"}:
                return job.public()
            job.status = "cancelled"
            job.updated_at = _utc_now()
            job.error = None
            job.log_tail.append("Modal cancellation requested.")
            del job.log_tail[:-250]
            cancelled = job.public()
            # A cold allocation may still be delivered after the provider
            # acknowledges cancellation. The worker must see Stop before launch.
            job_state[f"cancel:{job_id}"] = cancelled
            call_id = self._calls.get(job_id)
            if call_id:
                modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)
            job_state[job_id] = cancelled
            return cancelled


def modal_worker_hardware() -> dict[str, Any]:
    """Describe the configured worker without allocating it for inspection."""

    return {
        "summary": f"Modal {DEVICE} worker configured",
        "devices": [
            {
                "id": WORKER_HARDWARE,
                "kind": "cpu" if CPU_ONLY else "cuda",
                "index": None if CPU_ONLY else 0,
                "label": f"Modal {DEVICE}",
                "status": "available",
                "memory": None,
                "details": "Allocated only while a reconstruction is running",
                "supports_gaussian_splatting": not CPU_ONLY,
            }
        ],
        "accelerator_count": 0 if CPU_ONLY else 1,
        "platform": {
            "system": "Linux",
            "machine": "x86_64",
            "python": "3.12",
            "torch": None,
            "cuda": None if CPU_ONLY else "12.8",
        },
    }


@app.function(
    image=control_image,
    cpu=1,
    memory=2048,
    timeout=24 * 60 * 60,
    startup_timeout=5 * 60,
    max_containers=1,
    scaledown_window=2 * 60,
    volumes={WORKSPACE_MOUNT: workspace},
    secrets=[workspace_secret],
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(label="gtsfm-workspace")
def gtsfm_workspace():
    """Serve control-plane HTTP traffic on CPU and dispatch pipelines to the selected worker."""

    import hmac

    from fastapi import Request
    from fastapi.responses import JSONResponse

    # Function secrets are available here, after Modal has hydrated the
    # function. Checking at module import time causes every worker to crash
    # before Modal gets a chance to inject the value.
    workspace_api_key = os.environ.get("GTSFM_API_KEY", "")
    if not workspace_api_key:
        raise RuntimeError("The Modal workspace secret GTSFM_API_KEY was not injected")

    from visualization.app import create_app

    manager = ModalJobManager(Path(WORKSPACE_MOUNT) / "results")
    web_app = create_app(
        f"{WORKSPACE_MOUNT}/results",
        job_manager=manager,
        hardware_provider=modal_worker_hardware,
    )

    @web_app.middleware("http")
    async def protect_internet_workspace(request: Request, call_next):
        provided = request.headers.get("Authorization", "")
        if _is_public_workspace_read(request):
            return await call_next(request)
        if request.url.path.startswith(("/api/", "/data/")) and not hmac.compare_digest(
            provided, f"Bearer {workspace_api_key}"
        ):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        return await call_next(request)

    return web_app
