"""Exercise Studio metrics and Dask's Bokeh integration on a live scheduler."""

from pathlib import Path
from urllib.request import urlopen

from dask.distributed import Client, Event, LocalCluster, performance_report

from gtsfm.utils import dask_stats


def _wait_for_release(started: Event, release: Event) -> bool:
    """Keep a task running until the client has sampled the scheduler.

    Args:
        started: Signals when the worker starts the task.
        release: Signals when the client has collected the metrics.

    Returns:
        Whether the client released the worker before the timeout.
    """
    started.set()
    return release.wait(timeout=30)


def test_dashboard_report_and_studio_metrics(tmp_path: Path) -> None:
    """Check dashboard startup, HTML report rendering, live task counts, and shutdown.

    Args:
        tmp_path: Temporary directory for the report and worker scratch files.
    """
    report = tmp_path / "performance.html"
    with (
        LocalCluster(
            n_workers=1,
            threads_per_worker=1,
            processes=False,
            protocol="tcp",
            host="127.0.0.1",
            dashboard_address="127.0.0.1:0",
            local_directory=str(tmp_path),
        ) as cluster,
        Client(cluster) as client,
    ):
        with urlopen(client.dashboard_link, timeout=10) as response:
            assert b"Bokeh" in response.read()

        with performance_report(filename=str(report)):
            started, release = Event(), Event()
            future = client.submit(_wait_for_release, started, release)
            try:
                assert started.wait(timeout=10)
                snapshot = dask_stats.collect(client)
                assert snapshot["dashboard_url"] == client.dashboard_link
                assert snapshot["workers"] == snapshot["threads"] == 1
                assert snapshot["running_tasks"] == 1
            finally:
                release.set()
            assert future.result(timeout=10)
            assert dask_stats.collect(client)["completed_tasks"] == 1

        assert "Task Stream" in report.read_text(encoding="utf-8")
