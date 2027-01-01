# Run GTSFM locally with uv

Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/).
On Linux or macOS, start with a recursive clone so the model implementations
are available when GTSFM starts.

```bash
git clone --recurse-submodules https://github.com/borglab/gtsfm.git
cd gtsfm
uv sync --locked --python 3.12
uv run gtsfm hardware
uv run gtsfm run
```

uv selects or downloads Python 3.12 and creates an editable `.venv` in the checkout.
Run commands from the repository root. Source changes take effect immediately.
Studio opens in your browser. Use `uv run gtsfm run --no-browser` on a remote host.
The checkout includes the built frontend. Node.js and pnpm are only needed for
[frontend development](../../README.md#run-gtsfm). Install system Graphviz for
process-graph export and tests that use `dot`.

After pulling changes or switching branches, refresh the checkout.

```bash
git submodule update --init --recursive
uv sync --locked --python 3.12
uv pip check --python .venv/bin/python
```

If `--locked` reports stale dependencies, check that `pyproject.toml` and
`uv.lock` came from the same commit. Keep checkpoints local. See the
[model weight instructions](../../README.md#usage-guide-running-3d-reconstruction)
before using learned models.

## Check the installation without downloading weights

Run sequential SIFT on the 12 bundled Lund Door images.

```bash
uv run gtsfm execute -- --config_name unified --loader olsson \
  --dataset_dir tests/data/set1_lund_door --num_workers 2 \
  --correspondence_generator_config_name sift_brute_force \
  --retriever_config_name sequential --max_frame_lookahead 3 \
  --max_resolution 640 image_pairs_generator.global_descriptor=null
```

Look for 12 registered cameras in the log. Open the reconstruction with
`uv run gtsfm viz`. See [Dask configuration](dask-configuration.md) for
worker counts, memory limits and scratch storage.

## GPU options

The locked Linux PyTorch build includes CUDA 12.8 libraries and also runs
on CPU-only hosts. GPU execution needs a compatible NVIDIA driver. On macOS,
uv selects the macOS PyTorch build. Check available devices with
`uv run gtsfm hardware`.

Use the same sync command with the extras you need on Linux.

| Feature | Command |
| --- | --- |
| xformers attention | `uv sync --locked --extra complete` |
| Dask CUDA workers on one machine | `uv sync --locked --extra multi-gpu` |
| AnySplat tracking with torch-scatter on Linux x86-64 | `uv sync --locked --extra anysplat` |
| All three | `uv sync --locked --extra all` |

Repeat the selected extras on each sync. You can run the prepared environment
directly with `.venv/bin/gtsfm` or pass the same extras to `uv run`, for example
`uv run --extra multi-gpu gtsfm hardware`. See the [cluster guide](../deployment/CLUSTER.md)
for Falcon and PACE.

## Change dependencies

Use `uv add <package>`, `uv add --dev <package>` or `uv remove <package>`.
After manual edits run `uv lock`, then `uv sync --locked`. Commit
`pyproject.toml` and `uv.lock` together. When changing Python, PyTorch or CUDA,
check the matching [PyG torch-scatter build](https://data.pyg.org/whl/) in
`tool.uv.sources` and test the AnySplat extra used by CI.
