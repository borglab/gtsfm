#!/usr/bin/env python3
"""FastAPI workspace server for GTSFM reconstruction and visualization."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import os
import re
import shutil
import tarfile
import tempfile
import urllib.error
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import Annotated, Any
from urllib.parse import quote, urlparse

import uvicorn
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask
from starlette.middleware.gzip import GZipMiddleware
from starlette.websockets import WebSocketDisconnect

from visualization.datasets import IMAGE_SUFFIXES, dataset_fingerprint
from visualization.datasets import extract_input_archive as _extract_input_archive
from visualization.execution import ExecutionConfiguration, ExecutionStore
from visualization.experiments import experiment_details, validate_import
from visualization.modal_account import ModalAccount, profile_credentials
from visualization.modal_deployment import ModalDeploymentManager, modal_workspace_api_key
from visualization.photos import ScenePhotos
from visualization.reconstruction import point_count, result_revision, splat_count
from visualization.runtime import (
    JobManager,
    configuration_parameter_schema,
    configuration_schema,
    detect_hardware,
    install_optional_setup,
    setup_status,
)
from visualization.samples import SampleDownloadError, prepare_sample, sample_catalog

PACKAGE_ROOT = Path(__file__).resolve().parent
STATIC_ROOT = PACKAGE_ROOT / "static"
TEMPLATE_ROOT = PACKAGE_ROOT / "templates"
SPLAT_EXPORT_FORMATS = {"ply"}
_LOG_LEVEL_MESSAGE = re.compile(r"\b(?:DEBUG|INFO|WARNING|ERROR|CRITICAL):\s*(.+)$")
_PIPELINE_STATUS_MARKERS = (
    "gtsfm:",
    "running vggt",
    "gaussian",
    "splat",
    "partition",
    "cluster optimization",
    "bundle adjustment",
    "image pair retrieval",
    "sceneoptimizer",
)


class RemoteInspectRequest(BaseModel):
    """Credentials for inspecting an already-deployed remote workspace."""

    endpoint: str = ""
    api_key: str = ""
    remote_provider: str = "modal"


class ModalDiscoverRequest(BaseModel):
    """Modal account credentials used only for endpoint discovery."""

    token_id: str = ""
    token_secret: str = ""
    profile: str = ""


class ModalConnectRequest(BaseModel):
    """Select a native Modal profile or request browser authorization."""

    profile: str = ""
    sign_in: bool = False


class ModalDeployRequest(ModalDiscoverRequest):
    """Modal credentials and GPU choice for a managed deployment."""

    gpu: str = "L40S"
    cpu: float = 8
    memory_mb: int = 65536
    force: bool = False


class RunRequest(BaseModel):
    """Typed core fields plus provider/loader-specific run options."""

    model_config = ConfigDict(extra="allow")

    name: str = "my-scene"
    sample_id: str = ""
    dataset_dir: str = ""
    images_dir: str = ""
    loader: str
    config_name: str = "vggt"
    splat_implementation: str = "gsplat"
    execution_target: str = "local"
    hardware: str = "cpu"
    max_run_minutes: int = Field(default=60, ge=1, le=1440)


class SplatRequest(BaseModel):
    scene: str
    gaussian_splatting_config_name: str = "base_gs"
    gs_max_steps: int = Field(default=7000, ge=1)


def analyze_image_dataset(root: Path) -> dict[str, int | float]:
    """Read image headers and return lightweight inputs for runtime estimation."""

    image_count = 0
    image_bytes = 0
    total_pixels = 0
    max_width = 0
    max_height = 0
    if root.is_dir():
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            try:
                with Image.open(path) as image:
                    width, height = image.size
                if width <= 0 or height <= 0:
                    continue
                image_count += 1
                image_bytes += path.stat().st_size
                total_pixels += width * height
                max_width = max(max_width, width)
                max_height = max(max_height, height)
            except (OSError, UnidentifiedImageError):
                continue
    total_megapixels = total_pixels / 1_000_000
    return {
        "image_count": image_count,
        "image_bytes": image_bytes,
        "total_megapixels": round(total_megapixels, 2),
        "average_megapixels": round(total_megapixels / image_count, 2) if image_count else 0,
        "max_width": max_width,
        "max_height": max_height,
    }


def _remember_upload(upload_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Keep the exact selected root, including archives whose root contains only images/."""
    fingerprint = dataset_fingerprint(Path(payload["path"]))
    for existing in previous_uploads(upload_root.parent):
        if existing["id"] != payload["id"] and existing.get("fingerprint") == fingerprint:
            shutil.rmtree(upload_root)
            return {**existing, "reused": True}
    payload["fingerprint"] = fingerprint
    metadata = {
        "name": payload["name"],
        "relative_root": Path(payload["path"]).relative_to(upload_root).as_posix(),
        "fingerprint": fingerprint,
    }
    upload_root.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    return payload


def previous_uploads(uploads_root: Path) -> list[dict[str, Any]]:
    """Discover durable uploads, including folders saved before the catalog existed."""
    if not uploads_root.is_dir():
        return []
    items = []
    for root in uploads_root.iterdir():
        if root.is_symlink() or not root.is_dir() or not re.fullmatch(r"[0-9a-f]{12}", root.name):
            continue
        try:
            metadata = {}
            metadata_path = root.with_suffix(".json")
            if metadata_path.is_file() and not metadata_path.is_symlink():
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                dataset = (root / metadata["relative_root"]).resolve()
                name = str(metadata["name"])
            else:
                children = list(root.iterdir())
                dataset = children[0] if len(children) == 1 and children[0].is_dir() else root
                name = dataset.name if dataset != root else f"Upload {root.name}"
            if not dataset.is_dir() or not dataset.resolve().is_relative_to(root.resolve()):
                continue
            entries = list(dataset.rglob("*"))
            if any(path.is_symlink() for path in entries):
                continue
            files = [path for path in entries if path.is_file()]
            if not files:
                continue
            items.append(
                {
                    "id": root.name,
                    "name": name,
                    "path": str(dataset.resolve()),
                    "file_count": len(files),
                    "bytes": sum(path.stat().st_size for path in files),
                    "uploaded_at": root.stat().st_mtime,
                    "fingerprint": metadata.get("fingerprint"),
                    "analysis": analyze_image_dataset(dataset),
                }
            )
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(items, key=lambda item: (item["uploaded_at"], item["id"]), reverse=True)


async def _discover_modal_endpoint(token_id: str, token_secret: str) -> dict[str, str]:
    """Find the deployed GTSFM web function in the token's default Modal environment."""

    from modal.client import _Client
    from modal.exception import AuthError
    from modal.exception import ConnectionError as ModalConnectionError
    from modal.exception import PermissionDeniedError
    from modal_proto import api_pb2

    client = None
    try:
        client = await _Client.from_credentials(token_id, token_secret)
        response = await client._stub.AppList(api_pb2.AppListRequest(environment_name=""))
        candidates: list[tuple[int, str, str, str]] = []
        live_states = {
            api_pb2.APP_STATE_DEPLOYED,
            api_pb2.APP_STATE_DETACHED,
            api_pb2.APP_STATE_EPHEMERAL,
            api_pb2.APP_STATE_INITIALIZING,
        }
        for deployed_app in response.apps:
            app_name = str(deployed_app.name or deployed_app.description or "")
            app_text = f"{deployed_app.name} {deployed_app.description}".lower()
            if "gtsfm" not in app_text or deployed_app.state not in live_states:
                continue
            layout = await client._stub.AppGetLayout(api_pb2.AppGetLayoutRequest(app_id=deployed_app.app_id))
            for item in layout.app_layout.objects:
                if not item.HasField("function_handle_metadata"):
                    continue
                metadata = item.function_handle_metadata
                url = str(metadata.web_url or "").rstrip("/")
                if not url.startswith("https://"):
                    continue
                function_name = str(metadata.function_name or "")
                function_text = function_name.lower()
                score = 10
                if any(word in function_text for word in ("workspace", "studio", "web", "app")):
                    score += 5
                if "gtsfm" in function_text:
                    score += 3
                candidates.append((score, url, app_name or "gtsfm", function_name or "web"))
        if not candidates:
            raise ValueError(
                "No deployed GTSFM web app was found in this Modal workspace. "
                "Deploy the GTSFM Modal app first, then try again."
            )
        _, endpoint, app_name, function_name = max(candidates, key=lambda item: item[0])
        return {"endpoint": endpoint, "app_name": app_name, "function_name": function_name}
    except (AuthError, PermissionDeniedError) as exc:
        raise ValueError("Modal rejected the token ID or secret.") from exc
    except ModalConnectionError as exc:
        raise ValueError("Unable to reach Modal while discovering the endpoint.") from exc
    finally:
        if client is not None:
            await client.close()


def _find_splats_file(scene_dir: Path, base_dir: Path) -> Path | None:
    current = scene_dir
    while True:
        candidate = current / "gaussian_splats.ply"
        if candidate.exists():
            try:
                candidate.relative_to(base_dir)
                return candidate
            except ValueError:
                return None
        if current == base_dir or current.parent == current:
            break
        current = current.parent
    return None


def _result_files(base_dir: Path, scan_root: Path) -> tuple[list[Path], list[Path], dict[str, float]]:
    """Index geometry files and modification times under one results scope.

    Args:
        base_dir: Root used for public catalog paths.
        scan_root: Results subtree to scan.

    Returns:
        Sparse geometry files, Gaussian files, and modification times by directory.
    """
    points_files: list[Path] = []
    splats_files: list[Path] = []
    latest: dict[Path, float] = {}
    for directory, children, filenames in os.walk(scan_root, followlinks=False):
        children[:] = [name for name in children if name != ".gtsfm"]
        parent = Path(directory)
        for name in filenames:
            path = parent / name
            try:
                modified = path.stat(follow_symlinks=False).st_mtime
            except OSError:
                continue  # A running job may remove a temporary file during discovery.
            latest[parent] = max(latest.get(parent, modified), modified)
            if name == "points3D.txt":
                points_files.append(path)
            elif name == "gaussian_splats.ply":
                splats_files.append(path)
    for directory in sorted(latest, key=lambda path: len(path.parts), reverse=True):
        modified = latest[directory]
        while directory != base_dir:
            directory = directory.parent
            latest[directory] = max(latest.get(directory, modified), modified)
    return (
        points_files,
        splats_files,
        {path.relative_to(base_dir).as_posix(): modified for path, modified in latest.items()},
    )


def discover_results(base_dir: Path, *, scan_root: Path | None = None) -> dict[str, Any]:
    """Catalog saved sparse reconstructions and splats.

    Args:
        base_dir: Root of the routes serving geometry and source photos.
        scan_root: Optional experiment directory within the routed results.

    Returns:
        Geometry entries and directory modification times relative to the routed root.
    """
    scan_root = scan_root or base_dir
    if not scan_root.is_relative_to(base_dir):
        return {"base_dir": str(base_dir), "count": 0, "items": [], "directory_modified_at": {}}

    scenes: list[dict[str, Any]] = []
    photos = ScenePhotos(base_dir)
    splats_attached_to_scene: set[Path] = set()
    points_files, splats_files, directory_times = _result_files(base_dir, scan_root)
    for points_file in points_files:
        parent = points_file.parent
        images_file = parent / "images.txt"
        if not images_file.exists():
            continue
        if ".gtsfm" in points_file.parts:
            continue
        count = point_count(parent)
        if count == 0:
            continue
        try:
            camera_count = len(photos.names(parent))
        except (OSError, ValueError):
            camera_count = 0
        rel = parent.relative_to(base_dir).as_posix()
        parts = rel.split("/")
        label = "/".join(parts[-3:]) if len(parts) >= 3 else rel
        splats_path = _find_splats_file(parent, scan_root)
        if splats_path is not None and splat_count(splats_path) == 0:
            splats_path = None
        splats_url = None
        if splats_path is not None:
            splats_attached_to_scene.add(splats_path)
            splats_url = f"/data/{quote(splats_path.relative_to(base_dir).as_posix())}"
        scenes.append(
            {
                "kind": "scene",
                "label": label,
                "rel_path": rel,
                "point_count": count,
                "modified_at": points_file.stat().st_mtime,
                "revision": result_revision([points_file, images_file, parent / "cameras.txt", splats_path]),
                "camera_count": camera_count,
                "can_splatify": camera_count > 0 and (parent / "cameras.txt").is_file(),
                "points": f"/data/{quote(rel)}/points3D.txt",
                "images": f"/data/{quote(rel)}/images.txt",
                "cameras": f"/data/{quote(rel)}/cameras.txt" if (parent / "cameras.txt").is_file() else None,
                "splats": splats_url,
                "splat_rel_path": splats_path.relative_to(base_dir).as_posix() if splats_path else None,
            }
        )
    for splats_file in splats_files:
        if splats_file in splats_attached_to_scene or ".gtsfm" in splats_file.parts:
            continue
        count = splat_count(splats_file)
        if count == 0:
            continue
        rel_splat = splats_file.relative_to(base_dir).as_posix()
        scenes.append(
            {
                "kind": "splat",
                "splat_count": count,
                "modified_at": splats_file.stat().st_mtime,
                "revision": result_revision([splats_file]),
                "label": rel_splat,
                "rel_path": rel_splat,
                "points": None,
                "images": None,
                "splats": f"/data/{quote(rel_splat)}",
                "splat_rel_path": rel_splat,
            }
        )
    scenes.sort(key=lambda item: item["rel_path"] or "")
    return {
        "base_dir": str(base_dir),
        "count": len(scenes),
        "items": scenes,
        "directory_modified_at": directory_times,
    }


def find_scenes(base_dir: Path) -> list[dict[str, Any]]:
    """Recursively find COLMAP reconstructions and standalone splat files."""
    return discover_results(base_dir)["items"]


def _download_filename(value: str) -> str:
    safe = "".join(character if character.isalnum() or character in {"-", "_", "."} else "-" for character in value)
    return safe.strip("-._") or "gaussian-splats"


def _export_splat(source: Path, export_format: str, name: str) -> FileResponse:
    """Return a saved Gaussian-splat PLY."""

    normalized_format = export_format.lower().lstrip(".")
    if normalized_format not in SPLAT_EXPORT_FORMATS:
        raise HTTPException(status_code=400, detail=f"Unsupported splat format: {export_format}")
    if not source.is_file() or source.suffix.lower() != ".ply":
        raise HTTPException(status_code=404, detail="Gaussian splat PLY was not found")

    filename = f"{_download_filename(name)}.ply"
    return FileResponse(source, media_type="application/octet-stream", filename=filename)


def _job_splats_file(output_root: Path) -> Path | None:
    """Prefer the run-level Gaussian export over individual partition exports.

    Args:
        output_root: Directory containing one run's returned results.

    Returns:
        The shallowest Gaussian export, or None if no export exists.
    """
    return min(
        output_root.rglob("gaussian_splats.ply"),
        key=lambda path: (len(path.relative_to(output_root).parts), path.as_posix()),
        default=None,
    )


def _live_state(manager: JobManager, resolved_base: Path, job_id: str) -> dict[str, object]:
    job = manager.get(job_id)
    if job is None:
        raise KeyError(job_id)
    status_path = manager.live_root(job_id) / "status.json"
    payload: dict[str, object] = {
        "job_id": job_id,
        "job_status": job.status,
        "stage": "pipeline",
        "progress": None,
    }
    for raw_line in reversed(job.log_tail):
        match = _LOG_LEVEL_MESSAGE.search(raw_line)
        message = (match.group(1) if match else raw_line).strip()
        lowered = message.lower()
        if message and any(marker in lowered for marker in _PIPELINE_STATUS_MARKERS):
            payload["message"] = message
            break
    if "message" not in payload:
        payload["message"] = "Waiting for the reconstruction pipeline to report its first stage…"
    if status_path.exists():
        try:
            loaded = json.loads(status_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                payload.update(loaded)
        except (OSError, json.JSONDecodeError):
            pass
    # A remote status receipt can arrive before its files have been downloaded.
    # Only advertise resources that this Studio host can actually serve.
    for name in ("preview_url", "preview_version", "final_url"):
        payload.pop(name, None)
    payload["job_id"] = job_id
    payload["job_status"] = job.status
    dask_path = manager.live_root(job_id) / "dask.json"
    if dask_path.exists():
        try:
            dask_status = json.loads(dask_path.read_text(encoding="utf-8"))
            if isinstance(dask_status, dict):
                payload["dask"] = dask_status
        except (OSError, json.JSONDecodeError):
            pass
    preview_path = manager.live_root(job_id) / "live_splats.ply"
    if preview_path.exists():
        version = preview_path.stat().st_mtime_ns
        payload["preview_url"] = f"/api/jobs/{job_id}/live-splats?v={version}"
        payload["preview_version"] = version
    final_file = _job_splats_file(Path(job.output_root))
    if final_file:
        rel = final_file.relative_to(resolved_base).as_posix()
        payload["final_url"] = f"/data/{quote(rel)}"
    return payload


def _websocket_authorized(websocket: WebSocket) -> bool:
    expected = os.environ.get("GTSFM_API_KEY")
    if not expected:
        return True
    provided = websocket.query_params.get("token", "")
    return hmac.compare_digest(provided, expected)


def create_app(
    base_dir: Path | str = "results",
    *,
    job_manager: JobManager | None = None,
    hardware_provider: Callable[[], dict[str, Any]] = detect_hardware,
    execution_store: ExecutionStore | None = None,
) -> FastAPI:
    """Create an isolated FastAPI workspace for ``base_dir``."""

    resolved_base = Path(base_dir).expanduser().resolve()
    manager = job_manager or JobManager(Path(base_dir))
    configurations = execution_store or ExecutionStore()
    modal_account = ModalAccount()

    @asynccontextmanager
    async def lifespan(_app):
        yield
        modal_account.close()
        await asyncio.to_thread(manager.shutdown)

    modal_deployments = ModalDeploymentManager(
        lambda token_id, token_secret: asyncio.run(_discover_modal_endpoint(token_id, token_secret))
    )
    app = FastAPI(
        title="GTSFM Studio API",
        version="0.2.0",
        description="Local and remote Structure-from-Motion workspace API.",
        lifespan=lifespan,
    )
    app.state.gtsfm_jobs = manager
    app.state.modal_deployments = modal_deployments
    app.state.results_dir = resolved_base
    photos = ScenePhotos(resolved_base)

    @app.middleware("http")
    async def add_response_headers(request: Request, call_next):
        response = await call_next(request)
        # Revalidate static assets with their ETag instead of downloading the engine on every visit.
        cache_control = "no-cache" if request.url.path.startswith("/static/") else "no-store"
        response.headers.setdefault("Cache-Control", cache_control)
        return response

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"error": "Invalid request", "details": exc.errors()}, status_code=422)

    def require_api_key(authorization: Annotated[str | None, Header()] = None) -> None:
        expected = os.environ.get("GTSFM_API_KEY")
        if expected and not hmac.compare_digest(authorization or "", f"Bearer {expected}"):
            raise HTTPException(status_code=401, detail="Unauthorized")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        return HTMLResponse((TEMPLATE_ROOT / "index.html").read_text(encoding="utf-8"))

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> FileResponse:
        return FileResponse(STATIC_ROOT / "brand" / "bee-favicon.png", media_type="image/png")

    @app.get("/api/scenes")
    def list_scenes() -> dict[str, Any]:
        return discover_results(resolved_base)

    @app.post("/api/scenes/splatify", status_code=202, dependencies=[Depends(require_api_key)])
    def splatify_scene(payload: SplatRequest) -> dict[str, Any]:
        try:
            return manager.start(
                {
                    **payload.model_dump(),
                    "name": f"{Path(payload.scene).name}-splats",
                    "job_type": "splat",
                    "splat_implementation": "gsplat",
                    "execution_target": "local",
                }
            )
        except (OSError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/photos")
    def scene_photos(scene: str) -> dict[str, Any]:
        try:
            return photos.manifest(scene)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail="Unable to resolve scene photos") from exc

    @app.get("/api/photos/image")
    def scene_photo(request: Request, scene: str, index: int, size: int = 256) -> Response:
        if size not in {256, 1600}:
            raise HTTPException(status_code=422, detail="Photo size must be 256 or 1600")
        try:
            path = photos.image_source(scene, index)
            etag = photos.etag(path, size)
            headers = {"ETag": etag, "Cache-Control": "private, max-age=3600"}
            if request.headers.get("if-none-match") == etag:
                return Response(status_code=304, headers=headers)
            return Response(photos.resized(path, size, etag), media_type="image/jpeg", headers=headers)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(status_code=400, detail="Unable to read scene photo") from exc

    @app.get("/api/splats/export")
    def export_saved_splat(path: str, format: str = "ply") -> FileResponse:
        source = (resolved_base / path).resolve()
        try:
            source.relative_to(resolved_base)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Splat path is outside the results workspace") from exc
        return _export_splat(source, format, source.parent.name)

    @app.get("/api/configuration")
    def get_configuration() -> dict[str, Any]:
        return configuration_schema()

    @app.get("/api/configuration/parameters")
    def get_configuration_parameters(
        config_name: str = "vggt",
        loader: str = "olsson",
        gaussian_splatting_config_name: str = "base_gs",
        splat_implementation: str = "gsplat",
    ) -> dict[str, Any]:
        try:
            return configuration_parameter_schema(
                config_name,
                loader,
                gaussian_splatting_config_name,
                splat_implementation == "gsplat",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/hardware")
    def get_hardware() -> dict[str, Any]:
        return hardware_provider()

    @app.get("/api/setup")
    def get_setup_status() -> dict[str, Any]:
        return setup_status(manager.results_root)

    @app.post("/api/setup/{check_id}/install", dependencies=[Depends(require_api_key)])
    def install_setup_check(check_id: str) -> dict[str, Any]:
        try:
            return install_optional_setup(check_id, manager.results_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/samples")
    def get_samples() -> dict[str, Any]:
        return {"items": sample_catalog(manager.runtime_root / "samples")}

    @app.post("/api/samples/{sample_id}/prepare", dependencies=[Depends(require_api_key)])
    def prepare_github_sample(sample_id: str) -> dict[str, Any]:
        try:
            prepared = prepare_sample(sample_id, manager.runtime_root / "samples")
            prepared["analysis"] = analyze_image_dataset(Path(prepared["path"]))
            return prepared
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Sample not found") from exc
        except SampleDownloadError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/uploads", dependencies=[Depends(require_api_key)])
    def list_uploads() -> dict[str, Any]:
        return {"items": previous_uploads(manager.runtime_root / "uploads")}

    @app.get("/api/uploads/{upload_id}/preview", dependencies=[Depends(require_api_key)])
    def preview_upload(upload_id: str, index: int = 0) -> FileResponse:
        """Show actual source photographs from a managed upload.

        Args:
            upload_id: Managed input identifier, never an arbitrary filesystem path.
            index: Zero-based photograph index.

        Returns:
            Original source photograph for the selected capture.
        """
        if not re.fullmatch(r"[0-9a-f]{12}", upload_id) or not 0 <= index <= 2:
            raise HTTPException(status_code=404, detail="Photograph not found")
        root = manager.runtime_root / "uploads" / upload_id
        if not root.is_dir() or root.is_symlink():
            raise HTTPException(status_code=404, detail="Photograph not found")
        images = [
            path
            for path in sorted(root.rglob("*"))
            if path.is_file()
            and not path.is_symlink()
            and path.suffix.lower() in IMAGE_SUFFIXES
            and path.resolve().is_relative_to(root.resolve())
        ]
        if index >= len(images):
            raise HTTPException(status_code=404, detail="Photograph not found")
        return FileResponse(images[index])

    @app.post("/api/uploads", dependencies=[Depends(require_api_key)])
    def upload_input_folder(
        files: Annotated[list[UploadFile], File()], manifest: Annotated[str, Form()] = "[]"
    ) -> dict[str, Any]:
        """Store a browser-selected input folder inside the managed workspace."""

        try:
            manifest_payload = json.loads(manifest)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="The uploaded folder manifest is invalid") from exc
        if not files or not isinstance(manifest_payload, list) or len(files) != len(manifest_payload):
            raise HTTPException(status_code=400, detail="Drop a folder containing at least one file")

        relative_paths: list[PurePosixPath] = []
        for raw_path in manifest_payload:
            if not isinstance(raw_path, str):
                raise HTTPException(status_code=400, detail="The uploaded folder contains an invalid path")
            relative = PurePosixPath(raw_path.replace("\\", "/"))
            if relative.is_absolute() or not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
                raise HTTPException(status_code=400, detail=f"Unsafe path in uploaded folder: {raw_path}")
            relative_paths.append(relative)

        upload_id = uuid.uuid4().hex[:12]
        upload_root = manager.runtime_root / "uploads" / upload_id
        file_count = 0
        total_bytes = 0
        try:
            for uploaded_file, relative in zip(files, relative_paths, strict=True):
                destination = upload_root.joinpath(*relative.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("wb") as output:
                    shutil.copyfileobj(uploaded_file.file, output)
                file_count += 1
                total_bytes += destination.stat().st_size
        except (OSError, ValueError) as exc:
            shutil.rmtree(upload_root, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"Unable to store the input folder: {exc}") from exc
        finally:
            for uploaded_file in files:
                uploaded_file.file.close()

        common_root = relative_paths[0].parts[0]
        preserves_folder = all(len(path.parts) > 1 and path.parts[0] == common_root for path in relative_paths)
        dataset_root = upload_root / common_root if preserves_folder else upload_root
        return _remember_upload(
            upload_root,
            {
                "id": upload_id,
                "name": common_root if preserves_folder else "Selected files",
                "path": str(dataset_root),
                "file_count": file_count,
                "bytes": total_bytes,
                "analysis": analyze_image_dataset(dataset_root),
            },
        )

    @app.post("/api/uploads/archive", dependencies=[Depends(require_api_key)])
    def upload_input_archive(archive: Annotated[UploadFile, File()]) -> dict[str, Any]:
        """Receive a streamed folder archive from another GTSFM workspace."""

        upload_id = uuid.uuid4().hex[:12]
        upload_root = manager.runtime_root / "uploads" / upload_id
        archive_path = manager.runtime_root / "uploads" / f"{upload_id}.tar"
        upload_root.mkdir(parents=True, exist_ok=True)
        try:
            with archive_path.open("wb") as output:
                shutil.copyfileobj(archive.file, output)
            file_count, total_bytes = _extract_input_archive(archive_path, upload_root)
            if not file_count:
                raise ValueError("The uploaded archive contains no files")
        except (OSError, tarfile.TarError, ValueError) as exc:
            shutil.rmtree(upload_root, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"Unable to store the input archive: {exc}") from exc
        finally:
            archive.file.close()
            archive_path.unlink(missing_ok=True)
        return _remember_upload(
            upload_root,
            {
                "id": upload_id,
                "name": Path(archive.filename or "dataset").stem,
                "path": str(upload_root),
                "file_count": file_count,
                "bytes": total_bytes,
                "analysis": analyze_image_dataset(upload_root),
            },
        )

    @app.post("/api/remote/inspect")
    def inspect_remote(payload: RemoteInspectRequest) -> dict[str, Any]:
        endpoint = payload.endpoint.rstrip("/")
        parsed_endpoint = urlparse(endpoint)
        if parsed_endpoint.scheme not in {"http", "https"} or not parsed_endpoint.netloc:
            raise HTTPException(status_code=400, detail="Enter a valid http(s) remote workspace URL")
        try:
            hardware = manager._remote_json(f"{endpoint}/api/hardware", payload.api_key)
            configuration = manager._remote_json(f"{endpoint}/api/configuration", payload.api_key)
            return {"hardware": hardware, "configuration": configuration}
        except (ValueError, urllib.error.URLError, TimeoutError) as exc:
            raise HTTPException(status_code=400, detail=f"Unable to inspect remote workspace: {exc}") from exc

    @app.get("/api/modal/account", dependencies=[Depends(require_api_key)])
    def modal_account_status() -> dict[str, Any]:
        """Show native profile names and connection state without credentials."""
        return modal_account.public()

    @app.post("/api/modal/connect", dependencies=[Depends(require_api_key)])
    async def connect_modal_account(payload: ModalConnectRequest) -> dict[str, Any]:
        """Use an existing local account or open Modal's browser authorization."""
        return await modal_account.connect(payload.profile, sign_in=payload.sign_in)

    def modal_credentials(payload: ModalDiscoverRequest) -> tuple[str, str]:
        """Resolve account credentials on the server for normal browser connections."""
        if payload.token_id or payload.token_secret:
            if not payload.token_id.startswith("ak-") or not payload.token_secret.startswith("as-"):
                raise ValueError("Provide both valid Modal credentials, or select a native profile.")
            return payload.token_id, payload.token_secret
        credentials = profile_credentials(payload.profile or modal_account.public()["profile"])
        return credentials.token_id, credentials.token_secret

    @app.post("/api/modal/discover", dependencies=[Depends(require_api_key)])
    async def discover_modal_endpoint(payload: ModalDiscoverRequest) -> dict[str, str]:
        try:
            token_id, token_secret = modal_credentials(payload)
            discovered = await _discover_modal_endpoint(token_id, token_secret)
            discovered["api_key"] = modal_workspace_api_key(token_id, token_secret)
            return discovered
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/modal/deploy", status_code=202, dependencies=[Depends(require_api_key)])
    def deploy_modal_workspace(payload: ModalDeployRequest) -> dict[str, Any]:
        try:
            token_id, token_secret = modal_credentials(payload)
            options = {}
            active_modal = any(
                job["status"] in {"queued", "running"}
                and job.get("spec", {}).get("execution_target") == "remote"
                and job.get("spec", {}).get("remote_connection", "api") == "api"
                for job in manager.list()
            )
            if active_modal:
                options["allow_update"] = False
            if payload.force:
                options["force"] = True
            return modal_deployments.start(
                token_id,
                token_secret,
                payload.gpu,
                cpu=payload.cpu,
                memory_mb=payload.memory_mb,
                **options,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/modal/deploy/{deployment_id}", dependencies=[Depends(require_api_key)])
    def modal_deployment_status(deployment_id: str) -> dict[str, Any]:
        deployment = modal_deployments.get(deployment_id)
        if deployment is None:
            raise HTTPException(status_code=404, detail="Modal deployment not found")
        return deployment

    @app.post("/api/modal/deploy/{deployment_id}/cancel", dependencies=[Depends(require_api_key)])
    def cancel_modal_deployment(deployment_id: str) -> dict[str, Any]:
        try:
            return modal_deployments.cancel(deployment_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Modal deployment not found") from exc

    @app.get("/api/execution-configurations", dependencies=[Depends(require_api_key)])
    def list_execution_configurations() -> dict:
        try:
            return {"items": configurations.list()}
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"Unable to read saved configurations: {exc}") from exc

    @app.put("/api/execution-configurations", dependencies=[Depends(require_api_key)])
    def save_execution_configuration(payload: ExecutionConfiguration) -> dict:
        try:
            return configurations.save(payload)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"Unable to save configuration: {exc}") from exc

    @app.delete("/api/execution-configurations/{name:path}", dependencies=[Depends(require_api_key)])
    def delete_execution_configuration(name: str) -> dict:
        try:
            configurations.delete(name)
            return {"deleted": name}
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"Unable to delete configuration: {exc}") from exc

    @app.post("/api/experiments/import", dependencies=[Depends(require_api_key)])
    def import_experiment(payload: dict[str, Any]) -> dict[str, Any]:
        """Load a shared experiment's scientific settings without executing it."""
        try:
            return {"settings": validate_import(payload)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/experiments/{job_id}", dependencies=[Depends(require_api_key)])
    def inspect_experiment(job_id: str) -> dict[str, Any]:
        """Return configuration, provenance, metrics and geometry for one run."""
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Experiment not found")
        root = Path(job.output_root).resolve()
        return experiment_details(job, discover_results(resolved_base, scan_root=root)["items"])

    @app.get("/api/experiments/{job_id}/export", dependencies=[Depends(require_api_key)])
    def export_experiment(job_id: str) -> Response:
        """Download the reproducible experiment record alongside its measured results."""
        details = inspect_experiment(job_id)
        payload = {**details["provenance"], "configuration": details["configuration"], "metrics": details["metrics"]}
        return Response(
            json.dumps(payload, indent=2, allow_nan=False),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="gtsfm-experiment-{job_id}.json"'},
        )

    @app.get("/api/jobs", dependencies=[Depends(require_api_key)])
    def list_jobs() -> dict[str, Any]:
        return {"items": manager.list()}

    @app.post("/api/jobs", status_code=202, dependencies=[Depends(require_api_key)])
    def start_job(payload: RunRequest) -> dict[str, Any]:
        spec = payload.model_dump()
        try:
            if spec.get("sample_id") and spec.get("execution_target") != "remote":
                spec["dataset_dir"] = prepare_sample(str(spec["sample_id"]), manager.runtime_root / "samples")["path"]
            return manager.start(spec)
        except (KeyError, SampleDownloadError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/jobs/{job_id}/results", dependencies=[Depends(require_api_key)])
    def download_job_results(job_id: str, include_images: bool = False) -> FileResponse:
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status != "completed":
            raise HTTPException(status_code=409, detail="Results are available after the run completes")
        temporary = Path(tempfile.mkdtemp(dir=manager.runtime_root))
        archive_path = temporary / "results.tar"
        try:
            with tarfile.open(archive_path, "w") as archive:
                root = Path(job.output_root).resolve()
                for path in sorted(root.rglob("*")):
                    if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root):
                        archive.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
                if include_images:
                    included = set()
                    for model in root.rglob("images.txt"):
                        scene = model.parent
                        for camera_id, name in photos.records(scene):
                            source_name = photos.source_name(scene, camera_id, name)
                            image = photos.source(photos.roots(scene), source_name)
                            if image is not None and source_name not in included:
                                archive.add(image, arcname=f"source-images/{source_name}", recursive=False)
                                included.add(source_name)
        except BaseException:
            shutil.rmtree(temporary)
            raise
        return FileResponse(
            archive_path, filename=f"{job.name}-results.tar", background=BackgroundTask(shutil.rmtree, temporary)
        )

    @app.get("/api/jobs/{job_id}/splat", dependencies=[Depends(require_api_key)])
    def download_job_splat(job_id: str, format: str = "ply") -> FileResponse:
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        final_file = _job_splats_file(Path(job.output_root))
        if final_file is None:
            raise HTTPException(status_code=404, detail="This run has no Gaussian splat result")
        return _export_splat(final_file, format, job.name)

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(require_api_key)])
    def get_job(job_id: str) -> dict[str, Any]:
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job.public()

    @app.get("/api/jobs/{job_id}/diagnostic-prompt", dependencies=[Depends(require_api_key)])
    def get_diagnostic_prompt(job_id: str) -> dict[str, str]:
        try:
            return {"prompt": manager.diagnostic_prompt(job_id)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc

    @app.post("/api/jobs/{job_id}/retry", status_code=202, dependencies=[Depends(require_api_key)])
    def retry_job(job_id: str) -> dict[str, Any]:
        try:
            return manager.retry(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(require_api_key)])
    def cancel_job(job_id: str) -> dict[str, Any]:
        try:
            return manager.cancel(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc

    @app.get("/api/jobs/{job_id}/live", dependencies=[Depends(require_api_key)])
    def get_live_state(job_id: str) -> dict[str, object]:
        try:
            return _live_state(manager, resolved_base, job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc

    @app.get("/api/jobs/{job_id}/live-splats", dependencies=[Depends(require_api_key)])
    def get_live_splats(job_id: str) -> FileResponse:
        if manager.get(job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found")
        preview_path = manager.live_root(job_id) / "live_splats.ply"
        if not preview_path.is_file():
            raise HTTPException(status_code=404, detail="Live splats are not ready")
        return FileResponse(preview_path, media_type="application/octet-stream")

    @app.websocket("/api/events/jobs")
    async def job_events(websocket: WebSocket) -> None:
        if not _websocket_authorized(websocket):
            await websocket.close(code=1008, reason="Unauthorized")
            return
        await websocket.accept()
        previous = ""
        try:
            while True:
                payload = {"items": manager.list()}
                fingerprint = json.dumps(payload, sort_keys=True, default=str)
                if fingerprint != previous:
                    await websocket.send_json(payload)
                    previous = fingerprint
                try:
                    await asyncio.wait_for(websocket.receive_text(), timeout=0.5)
                except TimeoutError:
                    pass
        except WebSocketDisconnect:
            return

    @app.websocket("/api/events/jobs/{job_id}")
    async def live_job_events(websocket: WebSocket, job_id: str) -> None:
        if not _websocket_authorized(websocket):
            await websocket.close(code=1008, reason="Unauthorized")
            return
        if manager.get(job_id) is None:
            await websocket.close(code=1008, reason="Job not found")
            return
        await websocket.accept()
        previous = ""
        try:
            while True:
                job = manager.get(job_id)
                if job is None:
                    await websocket.close(code=1008, reason="Job not found")
                    return
                payload = {"job": job.public(), "live": _live_state(manager, resolved_base, job_id)}
                fingerprint = json.dumps(payload, sort_keys=True, default=str)
                if fingerprint != previous:
                    await websocket.send_json(payload)
                    previous = fingerprint
                try:
                    await asyncio.wait_for(websocket.receive_text(), timeout=0.35)
                except TimeoutError:
                    pass
        except WebSocketDisconnect:
            return

    @app.get("/data/{subpath:path}", include_in_schema=False)
    def serve_data(subpath: str) -> FileResponse:
        path = (resolved_base / subpath).resolve()
        try:
            path.relative_to(resolved_base)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Path is outside the results workspace") from exc
        if not path.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(path)

    # Compress assets only; live API streams must never wait for a compression buffer.
    app.mount("/static", GZipMiddleware(StaticFiles(directory=STATIC_ROOT), minimum_size=1024), name="static")
    return app


app = create_app(Path(os.environ.get("RESULTS_DIR", "results")))


def main() -> None:
    parser = argparse.ArgumentParser(description="GTSFM browser workspace")
    parser.add_argument("--base", "-b", default="results", help="Results directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", "-p", type=int, default=5173)
    args = parser.parse_args()
    uvicorn.run(create_app(args.base), host=args.host, port=args.port, access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
