# Run GTSFM on a cluster

Use the [local uv setup](../setup/uv-setup.md) everywhere. Run the same commit
and submodule revisions on the client, scheduler and workers. Build each
environment where it will run. A copied virtual environment can contain
absolute paths to the original machine.

## Falcon and other SSH workers

Use Dask's [SSHCluster](https://docs.dask.org/en/stable/setup/ssh.html) for
machines that can reach one another over the network. The examples assume
`falcon` runs the scheduler and one worker, and `worker2` runs another worker.
Replace the example hosts and paths with your own.

1. On each machine, initialize submodules and run `uv sync --locked --python 3.12`.
   Keep inputs, outputs and required checkpoints accessible at the same absolute
   paths. Use shared storage or stage local copies before starting workers.
2. From the machine launching GTSFM, verify SSH host keys and non-interactive
   key-based login to every host, including Falcon itself if launching there.
   Verify the interpreter independently of shell startup files.

   ```bash
   for host in falcon worker2; do
     ssh "$host" 'cd /srv/gtsfm && git rev-parse HEAD && .venv/bin/python -c "import sys, gtsfm, distributed; print(sys.executable, gtsfm.__file__, distributed.__version__)"'
   done
   ```

3. Save the following as `falcon.yaml` on the launch machine. Dask uses the first
   host for the scheduler and every subsequent entry for a worker host.
   `remote_python` selects the remote uv interpreter. If paths differ, supply a
   list of absolute interpreter paths in the same order and length as `hosts`.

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

4. From the checkout, try the bundled SIFT example. Use an absolute dataset path
   available on all nodes. In Studio, select the same YAML under **Cluster config**
   or fill in the [SSH worker fields](../setup/studio-execution.md#local-persistence-and-native-dask-workers).

   ```bash
   uv run gtsfm execute -- --cluster_config "$PWD/falcon.yaml" \
     --dataset_dir /srv/gtsfm/tests/data/set1_lund_door --loader olsson \
     --config_name unified --correspondence_generator_config_name sift_brute_force \
     --retriever_config_name sequential --max_frame_lookahead 3 \
     --max_resolution 640 image_pairs_generator.global_descriptor=null
   ```

While the job runs, forward the scheduler's dashboard from your workstation
with `ssh -N -L 8787:127.0.0.1:8787 falcon`. Open
[the dashboard](http://127.0.0.1:8787/status) and check that both workers
registered. Look in `dask_reports/` for the HTML reports after completion.

### PostgreSQL tunnel demo

The separate database demo runs a scheduler on the launch machine and forwards
ports to workers over SSH. It uses the same uv checkout. Set the variables in
[.env.example](../../.env.example) in a local, untracked `.env` and choose unused
ports for the scheduler, dashboard and workers. Use a disposable database because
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
