# Run GTSFM on a cluster

Use the [local uv setup](../setup/uv-setup.md) everywhere. Run the same commit
and submodule revisions on the client, scheduler and workers. Build each
environment where it will run. A copied virtual environment can contain
absolute paths to the original machine.

## Falcon and other SSH workers

### One remote machine through SSH

Studio automatically tunnels Dask over SSH when the scheduler and all
workers use the same SSH alias. For example, enter `falcon` in both
**Scheduler host** and **SSH worker hosts**. Studio runs the controller on
your Mac and starts the scheduler and workers on Falcon. GTSFM forwards
scheduler traffic and the dashboard over SSH, chooses free local ports and
closes both tunnels when the cluster shuts down.

#### Storage requirements

The SSH tunnels carry Dask traffic. **You must provide the files on both
machines.** For routine use, mount shared storage at the same absolute path
on the controller and every worker.

- Both machines must be able to read the dataset, any separate image
  directory and all loader files at identical absolute paths.
- Both machines must be able to write to the same results directory. The
  controller and workers can write different parts of a reconstruction.
- The checkout paths can differ. Install any required model checkpoints in
  each checkout. The **Dask temp folder** is local to each worker.

Without a shared filesystem, stage identical inputs at matching paths and
collect the worker outputs after each run. The example below covers both
storage options.

#### Run Lund Door from Studio

1. Run `uv sync --locked --python 3.12` in both recursive checkouts. Verify the
   host key and non-interactive login. Replace `/srv/gtsfm` with Falcon's
   checkout path. Copy the absolute interpreter path printed below.

   ```bash
   ssh -o BatchMode=yes falcon 'cd /srv/gtsfm && git rev-parse HEAD && .venv/bin/python -c "import sys, gtsfm, distributed; print(sys.executable, gtsfm.__file__, distributed.__version__)"'
   ```

2. From the checkout on your Mac, choose **one** storage option.

   **Shared storage.** Replace `/shared` with the mount point on both machines.

   ```bash
   run_dir=$(mktemp -d /shared/gtsfm-lund.XXXXXXXX)
   cp -R tests/data/set1_lund_door "$run_dir/dataset"
   ```

   **Staged copies.** Create matching directories and copy the dataset to Falcon.

   ```bash
   run_dir=$(mktemp -d /tmp/gtsfm-lund.XXXXXXXX)
   ssh falcon "mkdir -m 700 '$run_dir'"
   cp -R tests/data/set1_lund_door "$run_dir/dataset"
   scp -r "$run_dir/dataset" "falcon:$run_dir/"
   ```

3. Start [Studio](../setup/studio-execution.md#local-persistence-and-native-dask-workers)
   from the same shell.

   ```bash
   echo "$run_dir"
   uv run gtsfm run --results "$run_dir/results"
   ```

   Choose **This computer** and enter the printed path followed by `/dataset`.
   Use the exact path available on both hosts. For staged copies, enter
   `/tmp/…` as printed, even if the macOS file picker displays `/private/tmp/…`.

   | Studio field | Value |
   | --- | --- |
   | SSH worker hosts and Scheduler host | `falcon` in both fields |
   | Worker Python | Falcon's absolute `.venv/bin/python` path |
   | Workers, threads per worker, memory | `1`, `2`, `8GiB` |
   | Scheduler port and Dashboard port | `0` and `127.0.0.1:0` |
   | Dask temp folder | Optional writable directory on Falcon |
   | Cluster config (YAML) | Leave empty when using the SSH fields |
   | Device, loader, model | CPU, `olsson`, `unified` |
   | Image retriever, Frame lookahead | `sequential`, `3` |
   | Correspondence, maximum resolution | `sift_brute_force`, `640` |
   | Expert Hydra overrides | `image_pairs_generator.global_descriptor=null` |

4. Start the run. Check **Dask live** for a registered worker and use **Open
   dashboard** while the job runs.
   Check `dask_reports/` in the launch directory for HTML reports. Expect 12
   cameras and about 6,141 tracks after bundle adjustment. The retriangulated
   export can contain additional tracks.

5. **Staged copies only.** For this run, Falcon writes `results/ba_output`
   and the Mac writes `results/merged_retriangulated`. After completion,
   collect the worker files before exporting the experiment. Run this in a
   second Mac shell with `run_dir` set to the printed directory. This adds
   worker files to Studio without replacing local files. Refresh the results.

   ```bash
   rsync -rt --ignore-existing "falcon:$run_dir/results/runs/" "$run_dir/results/runs/"
   ```

### Tunnel configuration for the CLI

Save this as `falcon.yaml` on the Mac. The first host is the scheduler. Each
following entry starts a group of workers on that same host. Use this file
with the CLI or Studio's expert **Cluster config** field with SSH worker hosts
cleared. Substitute Falcon's interpreter path.

```yaml
_target_: gtsfm.utils.ssh_cluster.TunneledSSHCluster
hosts: [falcon, falcon]
remote_python: /srv/gtsfm/.venv/bin/python
worker_options:
  n_workers: 1
  nthreads: 2
  memory_limit: 8GiB
scheduler_options:
  port: 0
  dashboard_address: "127.0.0.1:0"
```

Run the same reconstruction from the checkout using the shared or staged
directory from step 2.

```bash
uv run gtsfm execute -- --cluster_config "$PWD/falcon.yaml" \
  --dataset_dir "$run_dir/dataset" --output_root "$run_dir/cli" --loader olsson \
  --config_name unified --correspondence_generator_config_name sift_brute_force \
  --retriever_config_name sequential --max_frame_lookahead 3 \
  --max_resolution 640 image_pairs_generator.global_descriptor=null
```

For staged copies, collect the CLI outputs on the Mac after the run.

```bash
rsync -rt --ignore-existing "falcon:$run_dir/cli/" "$run_dir/cli/"
```

### Direct networking and multiple machines

Studio uses [Dask SSHCluster](https://docs.dask.org/en/stable/setup/ssh.html)
when the scheduler and workers use different host names. Each host needs
SSH access from the controller. The client, scheduler and workers also need
direct Dask connectivity and the same [storage setup](#storage-requirements).
For different interpreter paths, provide a list in host order.

```yaml
_target_: distributed.SSHCluster
hosts: [falcon, falcon, worker2]
remote_python: /srv/gtsfm/.venv/bin/python
worker_options:
  n_workers: 1
  nthreads: 2
  memory_limit: 8GiB
scheduler_options:
  dashboard_address: "127.0.0.1:8787"
```

For this direct configuration, `ssh -N -L 8787:127.0.0.1:8787 falcon` exposes
[the dashboard](http://127.0.0.1:8787/status) locally. This command forwards
only dashboard HTTP traffic.

### PostgreSQL tunnel demo

The separate database demo runs a scheduler on the launch machine and forwards
ports to workers over SSH. It uses the same uv checkout. Set the variables in
[.env.example](../../.env.example) in a local, untracked `.env` and choose unused
ports for the scheduler, dashboard and workers. The launcher stops on port
conflicts and leaves existing jobs running. Use a disposable database because
the demo recreates the `squared_numbers` table. Set `GTSFM_REMOTE_PYTHON` to
the absolute remote `.venv/bin/python` if it differs from the local path. This
overrides `remote_python` in the [tunnel configuration](../../gtsfm/configs/local_scheduler_postgres_remote_cluster.yaml).

```bash
uv run python scripts/local_scheduler_db_remote_worker_demo.py
```

## PACE Phoenix and Slurm

Use a single GPU node for this example. In a project directory visible from
compute nodes, prepare the recursive checkout once before submitting jobs.
Keep the uv cache on a filesystem with room for CUDA dependencies. Stage inputs
and any model checkpoints before running the job.

```bash
git submodule update --init --recursive
UV_CACHE_DIR="$PWD/.cache/uv" uv sync --locked --python 3.12 --extra multi-gpu
```

The bundled [cluster_gpu.yaml](../../gtsfm/configs/cluster_gpu.yaml) requests two
local Dask CUDA workers. Use one entry per allocated GPU. For one GPU, copy the
file and remove the second entry. Slurm sets `CUDA_VISIBLE_DEVICES` for the job.
Leave it intact. The runner passes the first entry's `system_memory` value to
Dask CUDA as the per-worker device memory limit.

Save this as `pace.sbatch` in the repository root. Adapt the resource requests to
your [Phoenix allocation](https://docs.pace.gatech.edu/training/img/Phoenix%20Slurm%20Orientation%20v5.pdf).
Submit from the same directory with `sbatch --account=YOUR_ACCOUNT pace.sbatch`,
adding any partition or QoS options required by your account.

```bash
#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=00:30:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
.venv/bin/gtsfm hardware
.venv/bin/gtsfm execute -- --cluster_config cluster_gpu.yaml \
  --dataset_dir "$PWD/tests/data/set1_lund_door" --loader olsson \
  --config_name unified --correspondence_generator_config_name sift_brute_force \
  --retriever_config_name sequential --max_frame_lookahead 3 \
  --max_resolution 640 image_pairs_generator.global_descriptor=null
```

The job runs from the prepared environment without resolving dependencies.
Check the Slurm log for the allocated devices, two workers and 12 registered
cameras. SIFT exercises the worker setup on a small CPU workload. For a
GPU reconstruction, select a CUDA model and supply its checkpoints.
This configuration uses one node. Multi-node Slurm scheduling requires a
separate launch configuration.
