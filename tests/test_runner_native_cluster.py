"""Focused checks for native Hydra LocalCluster constructor YAML."""

from pathlib import Path

import hydra
import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf

import gtsfm.runner as runner_module
from gtsfm.graph_partitioner import Binary, Metis
from gtsfm.runner import GtsfmRunner


def test_native_local_cluster_yaml_is_loaded_without_manual_mapping(tmp_path: Path) -> None:
    config_path = tmp_path / "local.yaml"
    config_path.write_text(
        "_target_: distributed.LocalCluster\n"
        "n_workers: 2\n"
        "threads_per_worker: 3\n"
        "processes: false\n"
        "memory_limit: 2GiB\n"
        f"local_directory: {tmp_path / 'scratch'}\n"
        "dashboard_address: ':0'\n",
        encoding="utf-8",
    )
    config = GtsfmRunner._load_cluster_config(str(config_path))
    assert config["_target_"] == "distributed.LocalCluster"
    assert GtsfmRunner._cluster_config_is_local(str(config_path))


def test_legacy_cluster_yaml_remains_non_local() -> None:
    assert not GtsfmRunner._cluster_config_is_local("cluster.yaml")


def test_missing_cluster_yaml_fails_before_launch() -> None:
    with pytest.raises(ValueError, match="not found"):
        GtsfmRunner._load_cluster_config("does-not-exist.yaml")


def test_local_yaml_is_instantiated_authoritatively(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "local.yaml"
    config_path.write_text(
        "_target_: distributed.LocalCluster\nn_workers: 2\nthreads_per_worker: 3\n", encoding="utf-8"
    )
    instantiated = []
    fake_cluster = object()
    fake_client = type("FakeClient", (), {"dashboard_link": "http://127.0.0.1:1"})

    def fake_instantiate(config, **kwargs):
        assert kwargs == {"_convert_": "all"}
        instantiated.append(config)
        return fake_cluster

    monkeypatch.setattr(runner_module, "instantiate", fake_instantiate)
    monkeypatch.setattr(runner_module, "Client", lambda cluster: fake_client())
    original = runner_module.dask_config.get("temporary-directory")
    runner = GtsfmRunner(["--cluster_config", str(config_path), "--dask_tmpdir", "ignored"])
    assert runner_module.dask_config.get("temporary-directory") == original
    client = runner._create_dask_client()

    assert client.dashboard_link.endswith(":1")
    assert len(instantiated) == 1
    assert instantiated[0]["n_workers"] == 2
    assert instantiated[0]["threads_per_worker"] == 3
    assert "memory_limit" not in instantiated[0]


@pytest.mark.parametrize("overrides, depth", [([], 2), (["graph_partitioner.max_depth=3"], 3)])
def test_binary_partitioner_replaces_metis_settings(overrides: list[str], depth: int) -> None:
    """Switching to Binary drops METIS options while honoring explicit depth overrides."""
    model = "vggt_sift_frontend_megaloc_phototourism_16gb"
    runner = GtsfmRunner(["--config_name", model, "--graph_partitioner", "binary", *overrides])
    partitioner = instantiate(runner._compose_scene_config().graph_partitioner)
    assert isinstance(partitioner, Binary)
    assert partitioner.max_depth == depth


@pytest.mark.parametrize("args", [[], ["--graph_partitioner", "metis"]])
def test_metis_partitioner_keeps_model_limits(args: list[str]) -> None:
    """Retain the 16 GB model's camera limits when using its default partitioner."""
    runner = GtsfmRunner(["--config_name", "vggt_sift_frontend_megaloc_phototourism_16gb", *args])
    config = runner._compose_scene_config().graph_partitioner
    assert isinstance(instantiate(config), Metis)
    assert config.min_cameras_to_partition == 12
    assert config.max_cameras == 20


@pytest.mark.parametrize(
    "model", ["sift_front_end", "vggt_sift_frontend_megaloc", "synthetic_front_end", "scene_optimizer_unit_test_config"]
)
def test_frontend_preset_reaches_cached_and_uncached_optimizer(model: str) -> None:
    """The UI/CLI selected matcher must be present in the effective optimizer config."""
    with hydra.initialize_config_module(config_module="gtsfm.configs", version_base=None):
        config = hydra.compose(model)
    runner = GtsfmRunner(
        ["--correspondence_generator_config_name", "sift_brute_force", "--verifier_config_name", "loransac_8pt"]
    )
    runner._set_frontend_overwrites(config)
    optimizer = config.cluster_optimizer
    if "optimizer" in optimizer:
        optimizer = optimizer.optimizer
    assert optimizer.correspondence_generator.matcher.matcher_obj.search_method == "brute_force"
    estimator = optimizer.two_view_estimator
    if "two_view_estimator_obj" in estimator:
        estimator = estimator.two_view_estimator_obj
    assert estimator.verifier.use_intrinsics_in_verification is False
    assert "search_method" in OmegaConf.to_yaml(config)


def test_frontend_preset_rejects_models_without_that_frontend() -> None:
    """An unsupported selection must fail rather than silently running another setting."""
    with hydra.initialize_config_module(config_module="gtsfm.configs", version_base=None):
        config = hydra.compose("vggt")
    runner = GtsfmRunner(["--correspondence_generator_config_name", "sift_brute_force"])
    with pytest.raises(ValueError, match="does not support"):
        runner._set_frontend_overwrites(config)


def test_tunneled_client_uses_scheduler_for_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep direct worker traffic disabled only on the tunneled client."""
    from unittest.mock import Mock

    config = tmp_path / "falcon.yaml"
    config.write_text("_target_: gtsfm.utils.ssh_cluster.TunneledSSHCluster\nhosts: [falcon, falcon]\n")
    cluster = Mock()
    client = Mock()
    client.scheduler_info.return_value = {"workers": {"tcp://127.0.0.1:37890": {}}}
    constructor = Mock(return_value=client)
    monkeypatch.setattr(runner_module, "instantiate", Mock(return_value=cluster))
    monkeypatch.setattr(runner_module, "Client", constructor)
    runner = GtsfmRunner(["--cluster_config", str(config)])
    assert runner._create_dask_client() is client
    constructor.assert_called_once_with(cluster, direct_to_workers=False)
    client.wait_for_workers.assert_called_once_with(1, timeout=60)
    assert runner._io_worker == "tcp://127.0.0.1:37890"
