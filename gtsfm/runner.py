"""Base class for runner that executes SfM."""

import argparse
import json
import logging
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Optional, cast

import hydra
from dask import config as dask_config
from dask.distributed import Client, LocalCluster, SSHCluster
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

import gtsfm.utils.logger as logger_utils
from gtsfm.cluster_optimizer import Multiview
from gtsfm.loader.configuration import add_loader_args, build_loader_overrides
from gtsfm.utils.configuration import log_full_configuration
from gtsfm.utils.dask_stats import publish as publish_dask_stats

# Register GTSFM's longer communication defaults without overriding an
# explicit DASK_CONFIG/YAML/environment value loaded by Dask at startup.
_dask_project_defaults = {
    "distributed": {
        "scheduler": {"worker-ttl": None},
        # Tolerate long event-loop stalls (bulk image loads, the in-process global frontend) without
        # tearing down the client<->scheduler/worker comms. With the 30s defaults these comms close
        # mid-run on large single-node scenes, surfacing as CommClosedError / "lost dependencies".
        "comm": {"timeouts": {"connect": "300s", "tcp": "300s"}},
    }
}
# Let Dask's native collector reapply YAML/environment values after registering
# project defaults. This preserves the complete nested configuration tree.
dask_config.update_defaults(_dask_project_defaults)
dask_config.update(dask_config.config, dask_config.collect())

logger = logger_utils.get_logger()

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent.parent
_LOCAL_CLUSTER_TARGETS = {"distributed.LocalCluster", "dask.distributed.LocalCluster"}
_TUNNELED_SSH_TARGET = "gtsfm.utils.ssh_cluster.TunneledSSHCluster"
_SSH_CLUSTER_TARGETS = {"distributed.SSHCluster", "dask.distributed.SSHCluster", _TUNNELED_SSH_TARGET}

if TYPE_CHECKING:
    from gtsfm.scene_optimizer import SceneOptimizer


def _shutdown_dask_client(client: Client) -> None:
    """Release a Dask cluster without letting teardown mask the pipeline result.

    Distributed can time out while joining a worker that it has already
    terminated. At that point reconstruction is over and raising the teardown
    timeout would incorrectly mark a successful run as failed (or hide the
    original pipeline exception). Make one short best-effort close after a
    failed graceful shutdown and report cleanup problems as warnings only.
    """

    try:
        client.shutdown()
        return
    except Exception as exc:  # cleanup must not replace the pipeline outcome
        logger.warning("Dask shutdown did not finish cleanly; forcing the client closed: %s", exc)

    try:
        client.close(timeout=2)
    except Exception as exc:  # the containing process will release remaining children
        logger.warning("Dask client force-close did not finish before process exit: %s", exc)


class GtsfmRunner:
    def __init__(self, override_args=None) -> None:
        argparser: argparse.ArgumentParser = self.construct_argparser()
        self.parsed_args, self._hydra_cli_overrides = argparser.parse_known_args(args=override_args)
        # Native constructors own local_directory. Only manual and legacy clusters
        # inherit this scratch setting, which SSH must be able to JSON-serialize.
        if self.parsed_args.dask_tmpdir:
            config_path = self.parsed_args.cluster_config
            if not config_path or not self._load_cluster_config(config_path).get("_target_"):
                scratch = DEFAULT_OUTPUT_ROOT / self.parsed_args.dask_tmpdir
                dask_config.set({"temporary_directory": str(scratch)})

        # Configure the logging system
        log_level = getattr(logging, self.parsed_args.log.upper(), None)
        if log_level is not None:
            logger.setLevel(log_level)

        # Build the Dask client before importing/constructing SceneOptimizer to reduce
        # chances of creating CUDA contexts in the parent process before workers spawn.
        self.scene_optimizer: Optional["SceneOptimizer"] = None
        self._io_worker: Optional[str] = None

    def construct_argparser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="GTSFM Runner")

        parser.add_argument(
            "--config_name",
            type=str,
            default="sift_front_end",
            help="Master config, including back-end configuration. Options include `unified_config.yaml`,"
            " `sift_front_end.yaml`, `deep_front_end.yaml`, etc.",
        )

        # Loader configuration
        add_loader_args(parser)

        # Phase 1 flags: Global Descriptor, Retriever, Graph Partitioner
        parser.add_argument(
            "--global_descriptor_config_name",
            type=str,
            default=None,
            help="Override flag for global descriptor (choose from among gtsfm/configs/global_descriptor).",
        )
        parser.add_argument(
            "--retriever_config_name",
            type=str,
            default=None,
            help="Override flag for retriever (choose from among gtsfm/configs/retriever).",
        )
        parser.add_argument(
            "--max_frame_lookahead",
            type=int,
            default=None,
            help="Maximum number of consecutive frames to consider for matching/co-visibility.",
        )
        parser.add_argument(
            "--num_matched",
            type=int,
            default=None,
            help="Number of K potential matches to provide per query. These are the top `K` matches per query.",
        )
        parser.add_argument(
            "--graph_partitioner",
            type=str,
            choices=["single", "binary", "metis"],
            help="Graph partitioner preset to use (see gtsfm/configs/graph_partitioner). "
            "If omitted, each config's default applies.",
        )
        parser.add_argument(
            "--share_intrinsics", action="store_true", help="Shares the intrinsics between all the cameras."
        )

        # Cluster Optimizers
        # MVO flags
        parser.add_argument(
            "--correspondence_generator_config_name",
            type=str,
            default=None,
            help="Override flag for correspondence generator (choose from among gtsfm/configs/correspondence).",
        )
        parser.add_argument(
            "--verifier_config_name",
            type=str,
            default=None,
            help="Override flag for verifier (choose from among gtsfm/configs/verifier).",
        )
        parser.add_argument("--run_mvs", action="store_true", help="Run dense MVS reconstruction")
        parser.add_argument("--run_gs", action="store_true", help="Run Gaussian Splatting")
        parser.add_argument(
            "--gaussian_splatting_config_name",
            type=str,
            default="base_gs",
            help="Override flag for your own gaussian splatting implementation.",
        )
        parser.add_argument(
            "--gs_max_steps",
            type=int,
            default=None,
            help="Override the Gaussian Splatting training iteration count.",
        )
        parser.add_argument(
            "--gaussian_splatting_override",
            action="append",
            default=[],
            help="Typed Hydra override for the selected Gaussian splatting preset. May be repeated.",
        )

        # Logging and output configuration
        parser.add_argument(
            "--output_root",
            type=str,
            default=DEFAULT_OUTPUT_ROOT,
            help="Root directory. Results, plots and metrics will be stored in subdirectories,"
            " e.g. {output_root}/results",
        )
        parser.add_argument(
            "-l",
            "--log",
            choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
            default="INFO",  # Set a default level
            help="Set the logging level",
        )

        # SSH Cluster setup
        parser.add_argument(
            "--cluster_config",
            type=str,
            default=None,
            help="config listing IP worker addresses for the cluster,"
            " first worker is used as scheduler and should contain the dataset",
        )
        parser.add_argument(
            "--num_retry_cluster_connection",
            type=int,
            default=3,
            help="Number of times to retry cluster connection if it fails.",
        )

        # Dask configuration
        parser.add_argument(
            "--num_workers", type=int, default=1, help="Number of workers to start (processes, by default)."
        )
        parser.add_argument("--threads_per_worker", type=int, default=1, help="Number of threads per each worker.")
        parser.add_argument(
            "--worker_memory_limit", type=str, default="32GB", help="Memory limit per worker, e.g. `16GB`"
        )
        parser.add_argument("--dashboard_port", type=str, default=":8787", help="dask dashboard port number")
        parser.add_argument(
            "--dask_tmpdir",
            type=str,
            default=None,
            help="tmp directory for dask workers, uses dask's default (/tmp) if not set",
        )

        return parser

    def _compose_scene_config(self) -> DictConfig:
        """Compose the scene configuration with the selected presets and CLI overrides."""
        logger.info(f"📁 Config File: {self.parsed_args.config_name}")
        with hydra.initialize_config_module(config_module="gtsfm.configs", version_base=None):
            overrides = ["+output_root=" + str(self.parsed_args.output_root)]
            if self.parsed_args.share_intrinsics:
                overrides.append("cluster_optimizer.multiview_optimizer.bundle_adjustment_module.shared_calib=True")

            # Loader-related overrides centralized in gtsfm.loader.configuration
            overrides.extend(
                build_loader_overrides(self.parsed_args, default_max_resolution=self.parsed_args.max_resolution)
            )

            if name := self.parsed_args.graph_partitioner:
                overrides.append(f"+graph_partitioner={name}")
                # Hydra merges config groups. Clear inherited options when switching implementations,
                # before applying explicit CLI overrides to the selected preset.
                original = hydra.compose(self.parsed_args.config_name).get("graph_partitioner")
                preset = hydra.compose(f"graph_partitioner/{name}").graph_partitioner
                if original and original._target_ != preset._target_:
                    overrides.extend(f"~graph_partitioner.{key}" for key in original if key not in preset)

            if getattr(self, "_hydra_cli_overrides", None):
                overrides.extend(self._hydra_cli_overrides)

            main_cfg = hydra.compose(
                config_name=self.parsed_args.config_name,
                overrides=overrides,
            )
        self._set_frontend_overwrites(main_cfg)
        return main_cfg

    def _construct_scene_optimizer(self) -> "SceneOptimizer":
        """Construct the scene optimizer from the effective configuration."""
        from gtsfm.scene_optimizer import SceneOptimizer

        main_cfg = self._compose_scene_config()
        log_full_configuration(main_cfg, logger)
        logger.info("⏳ Instantiating ..")
        scene_optimizer: SceneOptimizer = instantiate(main_cfg)

        # Override retriever.
        if (retriever_config_name := self.parsed_args.retriever_config_name) is not None:
            with hydra.initialize_config_module(config_module="gtsfm.configs.retriever", version_base=None):
                retriever_cfg = hydra.compose(retriever_config_name)
                logger.info(f"🔄 Applying Retriever Override: {retriever_config_name}")
                scene_optimizer.image_pairs_generator._retriever = instantiate(retriever_cfg.retriever)
                OmegaConf.update(main_cfg, "image_pairs_generator.retriever", retriever_cfg.retriever, merge=False)

        # Override global descriptor.
        if (global_descriptor_config_name := self.parsed_args.global_descriptor_config_name) is not None:
            with hydra.initialize_config_module(config_module="gtsfm.configs.global_descriptor", version_base=None):
                global_descriptor_cfg = hydra.compose(global_descriptor_config_name)
                logger.info(f"🔄 Applying Global Descriptor Override: {global_descriptor_config_name}")
                scene_optimizer.image_pairs_generator._global_descriptor = instantiate(
                    global_descriptor_cfg.global_descriptor
                )
                OmegaConf.update(
                    main_cfg,
                    "image_pairs_generator.global_descriptor",
                    global_descriptor_cfg.global_descriptor,
                    merge=False,
                )

        # Set retriever specific params if specified with CLI.
        retriever = scene_optimizer.image_pairs_generator._retriever
        if self.parsed_args.max_frame_lookahead is not None:
            try:
                retriever.set_max_frame_lookahead(self.parsed_args.max_frame_lookahead)
                logger.info(f"🔄 Setting max_frame_lookahead: {self.parsed_args.max_frame_lookahead}")
                OmegaConf.update(
                    main_cfg,
                    "image_pairs_generator.retriever.max_frame_lookahead",
                    self.parsed_args.max_frame_lookahead,
                    merge=False,
                )
            except Exception as e:
                logger.warning(f"⚠️ Failed to set max_frame_lookahead: {e}")
        if self.parsed_args.num_matched is not None:
            try:
                retriever.set_num_matched(self.parsed_args.num_matched)
                logger.info(f"🔄 Setting num_matched: {self.parsed_args.num_matched}")
                OmegaConf.update(
                    main_cfg, "image_pairs_generator.retriever.num_matched", self.parsed_args.num_matched, merge=False
                )
            except Exception as e:
                logger.warning(f"⚠️ Failed to set num_matched: {e}")

        # Set flags for the MVO cluster optimizer if applicable.
        cluster_optimizer_is_multiview = isinstance(scene_optimizer.cluster_optimizer, Multiview)

        if cluster_optimizer_is_multiview:
            self._set_mvo_overwrites(scene_optimizer, main_cfg)

        self._set_gaussian_splatting_overwrite(scene_optimizer, main_cfg)

        scene_optimizer._config_snapshot = main_cfg

        return scene_optimizer

    def _set_frontend_overwrites(self, main_cfg: DictConfig) -> None:
        """Apply selected frontend presets before constructing any cached optimizer.

        Args:
            main_cfg: Composed scene configuration, including an optional optimizer cacher.
        """
        optimizer_path = "cluster_optimizer"
        if "optimizer" in main_cfg.cluster_optimizer:
            optimizer_path += ".optimizer"
        estimator_path = "two_view_estimator"
        estimator = OmegaConf.select(main_cfg, f"{optimizer_path}.{estimator_path}")
        if estimator is not None and "two_view_estimator_obj" in estimator:
            estimator_path += ".two_view_estimator_obj"
        for argument, module, destination, source in (
            (
                "correspondence_generator_config_name",
                "correspondence",
                "correspondence_generator",
                "CorrespondenceGenerator",
            ),
            ("verifier_config_name", "verifier", f"{estimator_path}.verifier", "verifier"),
        ):
            name = getattr(self.parsed_args, argument)
            if name is None:
                continue
            path = f"{optimizer_path}.{destination}"
            if OmegaConf.select(main_cfg, path) is None:
                raise ValueError(f"The selected reconstruction model does not support {argument}")
            with hydra.initialize_config_module(config_module=f"gtsfm.configs.{module}", version_base=None):
                preset = hydra.compose(name)
            OmegaConf.update(main_cfg, path, preset[source], merge=False)
            logger.info("Applying %s preset: %s", module, name)

    def _set_mvo_overwrites(self, scene_optimizer: "SceneOptimizer", main_cfg) -> None:
        """Set MVO-specific overwrites based on CLI flags."""
        multiview_optimizer = cast(Multiview, scene_optimizer.cluster_optimizer)

        # Configure Multiview-specific toggles based on CLI flags.
        if not self.parsed_args.run_mvs:
            multiview_optimizer.dense_multiview_optimizer = None
            logger.info("🔄 Disabled Multiview dense MVS optimizer via CLI flag --run_mvs=False")
            OmegaConf.update(main_cfg, "cluster_optimizer.dense_multiview_optimizer", None, merge=False)

    def _set_gaussian_splatting_overwrite(self, scene_optimizer: "SceneOptimizer", main_cfg) -> None:
        """Attach the selected optimizer to any reconstruction backend that supports splatting."""

        cluster_optimizer = scene_optimizer.cluster_optimizer
        target_optimizer = getattr(cluster_optimizer, "_optimizer", cluster_optimizer)
        gs_optimizer_config_path = (
            "cluster_optimizer.optimizer.gaussian_splatting_optimizer"
            if target_optimizer is not cluster_optimizer
            else "cluster_optimizer.gaussian_splatting_optimizer"
        )
        if self.parsed_args.run_gs:
            if not hasattr(target_optimizer, "gaussian_splatting_optimizer"):
                raise ValueError(
                    f"The selected reconstruction model ({type(target_optimizer).__name__}) does not support "
                    "iterative Gaussian splatting. Choose VGGT or a multiview configuration."
                )
            if (gs_config_name := self.parsed_args.gaussian_splatting_config_name) is not None:
                with hydra.initialize_config_module(
                    config_module="gtsfm.configs.gaussian_splatting", version_base=None
                ):
                    gs_cfg = hydra.compose(
                        gs_config_name,
                        overrides=list(self.parsed_args.gaussian_splatting_override or []),
                    )
                    logger.info(f"🔄 Applying Gaussian Splatting Override: " f"{gs_config_name}")
                    if self.parsed_args.gs_max_steps is not None:
                        OmegaConf.update(
                            gs_cfg,
                            "gaussian_splatting_optimizer.cfg.max_steps",
                            self.parsed_args.gs_max_steps,
                            merge=False,
                        )
                        logger.info("🔄 Setting Gaussian Splatting max steps: %d", self.parsed_args.gs_max_steps)
                    target_optimizer.gaussian_splatting_optimizer = instantiate(gs_cfg.gaussian_splatting_optimizer)
                    OmegaConf.update(
                        main_cfg,
                        gs_optimizer_config_path,
                        gs_cfg.gaussian_splatting_optimizer,
                        merge=False,
                    )
        else:
            if hasattr(target_optimizer, "gaussian_splatting_optimizer"):
                target_optimizer.gaussian_splatting_optimizer = None
                logger.info("🔄 Disabled Gaussian Splatting optimizer via CLI flag --run_gs=False")

    @staticmethod
    def _cluster_config_path(cluster_config: str) -> Path:
        """Resolve a legacy config name or an explicit local YAML path."""
        requested = Path(cluster_config).expanduser()
        candidates = (
            [requested]
            if requested.is_absolute()
            else [requested, DEFAULT_OUTPUT_ROOT / "gtsfm" / "configs" / requested]
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise ValueError(f"Dask cluster config was not found: {cluster_config}")

    @classmethod
    def _load_cluster_config(cls, cluster_config: str):
        """Load one OmegaConf document and reject empty/non-mapping YAML."""
        path = cls._cluster_config_path(cluster_config)
        try:
            config = OmegaConf.load(path)
        except Exception as exc:
            raise ValueError(f"Unable to load Dask cluster config {path}: {exc}") from exc
        if not OmegaConf.is_dict(config):
            raise ValueError(f"Dask cluster config must be a YAML mapping: {path}")
        return config

    @classmethod
    def _cluster_config_is_local(cls, cluster_config: str | None) -> bool:
        """Return whether the cluster YAML selects a native local Dask cluster."""
        if not str(cluster_config or "").strip():
            return False
        config = cls._load_cluster_config(str(cluster_config))
        return str(config.get("_target_") or "").strip() in _LOCAL_CLUSTER_TARGETS

    def setup_ssh_cluster_with_retries(self):
        """Sets up SSH Cluster allowing multiple retries upon connection failures."""
        config = self._load_cluster_config(self.parsed_args.cluster_config)
        target = str(config.get("_target_") or "").strip()
        if target:
            raise ValueError(
                f"Unsupported Dask cluster target {target!r}; use distributed.LocalCluster for local YAML "
                "or the legacy workers list for SSH/GPU clusters"
            )
        try:
            workers = list(config["workers"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Legacy Dask cluster config must define a non-empty workers list") from exc
        if not workers:
            raise ValueError("Legacy Dask cluster config must define a non-empty workers list")
        scheduler = workers[0]
        # Detect GPU cluster configuration
        is_gpu_cluster = any("gpus" in w or "gpu_memory_pool" in w for w in workers)

        connected = False
        retry_count = 0

        while retry_count < self.parsed_args.num_retry_cluster_connection and not connected:
            logger.info(f"Connecting to the cluster: attempt {retry_count + 1}")
            logger.info(f"Using {scheduler} as scheduler")
            logger.info(f"Using {len(workers)} workers")

            if is_gpu_cluster:
                logger.info("🎮 GPU cluster configuration detected")

            try:
                if is_gpu_cluster:
                    cluster = self._create_local_cuda_cluster(workers)
                    logger.info("🎮 GPU cluster created successfully")
                else:
                    cluster = SSHCluster(
                        [scheduler] + workers,
                        scheduler_options={"dashboard_address": self.parsed_args.dashboard_port},
                        worker_options={
                            "n_workers": self.parsed_args.num_workers,
                            "nthreads": self.parsed_args.threads_per_worker,
                            "memory_limit": self.parsed_args.worker_memory_limit,
                        },
                    )
                connected = True
                return cluster, config
            except Exception as e:
                logger.info(f"Worker failed to start: {str(e)}")
                retry_count += 1

        if not connected:
            raise ValueError(
                f"Connection to cluster could not be established after {self.parsed_args.num_retry_cluster_connection}"
                " attempts. Aborting..."
            )
        return cluster, config

    def _create_local_cuda_cluster(self, workers):
        """Create LocalCUDACluster for single multi-GPU machine with SLURM.

        SLURM automatically sets CUDA_VISIBLE_DEVICES, so we don't need to
        manually configure GPU IDs. We just need to tell dask-cuda how many
        workers to create and their memory limits.

        Args:
            workers: List of worker configuration dicts with GPU settings

        Returns:
            LocalCUDACluster configured for the specified GPUs
        """
        try:
            from dask_cuda import LocalCUDACluster
        except ImportError:
            raise ImportError("GPU clusters require dask-cuda. Run uv sync --locked --extra multi-gpu.")

        n_workers = len(workers)

        # Get configuration from first worker (assuming uniform config)
        use_ucx = workers[0].get("use_ucx", False)
        protocol = "ucx" if use_ucx else "tcp"
        rmm_pool_size = workers[0].get("gpu_memory_pool", None)
        device_memory_limit = workers[0].get("system_memory", "10GB")

        logger.info(f"🎮 Creating LocalCUDACluster with {n_workers} workers")
        logger.info(f"📌 SLURM CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
        logger.info(f"📌 Protocol: {protocol} | RMM pool: {rmm_pool_size} | Device memory: {device_memory_limit}")

        cluster_kwargs = {
            "n_workers": n_workers,
            "protocol": protocol,
            "device_memory_limit": device_memory_limit,
            "threads_per_worker": 1,  # One thread per GPU worker
            "dashboard_address": self.parsed_args.dashboard_port,
        }

        # Only add rmm_pool_size if RMM is available and requested
        if rmm_pool_size is not None:
            logger.warning("RMM pool size is not supported in this version of GTSFM.")

        # Add UCX-specific settings if enabled
        if use_ucx:
            cluster_kwargs.update(
                {
                    "enable_tcp_over_ucx": True,
                    "enable_nvlink": True,
                    "enable_infiniband": False,
                }
            )

        cluster = LocalCUDACluster(**cluster_kwargs)
        logger.info("✅ LocalCUDACluster created successfully")

        return cluster

    def _create_dask_client(self):
        if self.parsed_args.cluster_config:
            config = self._load_cluster_config(self.parsed_args.cluster_config)
            target = str(config.get("_target_") or "").strip()
            if target in _LOCAL_CLUSTER_TARGETS | _SSH_CLUSTER_TARGETS:
                # Hydra owns constructor resolution and Dask owns validation of
                # constructor kwargs. Do not merge manual form defaults here.
                cluster = instantiate(config, _convert_="all")
                client = None
                try:
                    # Remote loopback worker addresses are only reachable through the scheduler.
                    client = (
                        Client(cluster, direct_to_workers=False) if target == _TUNNELED_SSH_TARGET else Client(cluster)
                    )
                    if target in _SSH_CLUSTER_TARGETS:
                        client.wait_for_workers(1, timeout=60)
                        self._io_worker = next(iter(client.scheduler_info()["workers"]))
                        client.forward_logging()
                except Exception:
                    if client is not None:
                        _shutdown_dask_client(client)
                    try:
                        cluster.close()
                    except Exception as cleanup_exc:
                        logger.warning("Unable to clean up failed native Dask cluster: %s", cleanup_exc)
                    raise
            else:
                # Legacy SSH and dask-cuda worker YAML remains unchanged.
                cluster, config = self.setup_ssh_cluster_with_retries()
                client = Client(cluster)

                workers = list(config["workers"])
                unique_hosts = {w if isinstance(w, str) else w["host"] for w in workers}

                if len(unique_hosts) > 1:
                    self._io_worker = list(client.scheduler_info()["workers"].keys())[0]
                else:
                    logger.info("🖥️  Single-machine multi-GPU cluster")
                    logger.info("   All workers can access data locally")

                client.forward_logging()
        else:
            # Case 1: Single Local Machine
            local_cluster_kwargs = {
                "n_workers": self.parsed_args.num_workers,
                "threads_per_worker": self.parsed_args.threads_per_worker,
                "dashboard_address": self.parsed_args.dashboard_port,
            }
            if self.parsed_args.worker_memory_limit is not None:
                local_cluster_kwargs["memory_limit"] = self.parsed_args.worker_memory_limit
            cluster = LocalCluster(**local_cluster_kwargs)
            client = Client(cluster)

        # Display Dask dashboard URL before processing starts
        print(f"\n🚀 Dask Dashboard available at: {client.dashboard_link}")
        return client

    def run(self) -> None:
        """Just create the client and call scene optimizer."""
        logger.info("🌟 GTSFM: Creating Dask client...")
        client = self._create_dask_client()
        stats_stop = threading.Event()
        stats_thread: threading.Thread | None = None
        live_dir = os.environ.get("GTSFM_LIVE_DIR")
        if live_dir:
            stats_thread = threading.Thread(
                target=publish_dask_stats,
                args=(client, stats_stop, Path(live_dir) / "dask.json"),
                daemon=True,
                name="gtsfm-dask-stats",
            )
            stats_thread.start()

        try:
            logger.info("🌟 GTSFM: Constructing SceneOptimizer...")
            self.scene_optimizer = self._construct_scene_optimizer()
            if live_dir:
                output_root = Path(self.parsed_args.output_root)
                output_root.mkdir(parents=True, exist_ok=True)
                (output_root / "image_filenames.json").write_text(
                    json.dumps(self.scene_optimizer.loader.image_filenames()), encoding="utf-8"
                )

            if self._io_worker is not None:
                self.scene_optimizer.loader._input_worker = self._io_worker
                self.scene_optimizer.cluster_optimizer._output_worker = self._io_worker

            logger.info("🌟 GTSFM: Starting SceneOptimizer...")
            self.scene_optimizer.run(client)
        finally:
            stats_stop.set()
            if stats_thread is not None:
                stats_thread.join(timeout=2)
            logger.info("🌟 GTSFM: Shutting down Dask client...")
            _shutdown_dask_client(client)


if __name__ == "__main__":
    # Entry point for direct execution
    runner = GtsfmRunner()
    runner.run()
