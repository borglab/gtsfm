# GTSfM Studio experiments

Start Studio on the Mac with `uv run gtsfm run`. Named execution configurations stay on
that Mac and populate the editable controls used for submission.

## One experiment, from inputs to evidence

In **New experiment**, choose an image folder (or a sample/previous upload), a
reconstruction preset, and a compute destination. The standard presets and machine
defaults are visible together; the full preset catalog, Hydra overrides and worker
settings are under the corresponding advanced controls. A folder of images can be
used directly with the Olsson loader; a dataset containing `images/` also works.
Studio displays actual capture previews and reads image headers automatically.

**Run experiment** performs preparation before submitting the reconstruction.
**Experiments** keeps each run's progress, geometry, camera photographs, scalar
metrics, resolved pipeline configuration, logs and downloads in the same context.
New runs record the source content fingerprint, Python/package versions and SHA-256
input manifest. A checkout also records its Git commit and whether it has local
changes. Older runs
explicitly report missing provenance.

**Use these settings** makes an editable copy without starting a job. The experiment
record downloads as `gtsfm.experiment.v1` JSON, including measured metrics and the
resolved configuration when available. **Import experiment** applies its pipeline
settings and removes account credentials, machine destinations and absolute input
paths. Select local images or the named sample and review compute before Run.
The record identifies source code; it does not bundle a dirty checkout or model
weights. A copied run uses the installed code and does not promise bitwise identity.

Comparison shows recorded metrics side by side. A matching input fingerprint is
required before Studio calls the datasets matched; users must still check presets,
code and other conditions before treating differences as benchmark evidence.
No metrics are synthesized when a pipeline did not save them.

The visible **Run time limit (minutes)** defaults to 60 and requests cancellation
of owned jobs at the deadline, including queued time. Preparation of the compute
workspace occurs before this timer starts. Remote cancellation is a request and
must reach the provider; it is not a guaranteed dollar spending cap. Normal Studio
shutdown also cancels owned jobs. Recovered history is never automatically replayed.

## Modal: browser sign-in and automatic preparation

Choose **Modal cloud**, then **Connect saved Modal account** to verify an existing
native profile, or **Sign in to Modal** for first-time setup. Studio invokes Modal's
supported [`modal token new --no-activate`](https://modal.com/docs/cli/latest/token)
browser authorization flow. Follow **Continue to Modal** and finish sign-in/approval
there. Profile credentials stay in Modal's native configuration on the Studio host;
the browser sends a profile name rather than asking users to paste API keys.
Reading another profile and a new login do not change the native active-profile
selection. A fresh browser login can replace credentials for that named workspace.
Login expires after five minutes and its child process is stopped on Studio shutdown.

This is Modal's browser login with native local credentials. Organization-wide
[SAML SSO](https://modal.com/docs/guide/saml-sso) is a separate Modal Enterprise
feature configured by the workspace administrator. Studio does not implement a
separate identity provider or claim a custom OAuth integration.

### Run Lund Door on a CPU

1. Under **Sample datasets**, select **Lund Door** first. Selecting the sample
   loads its recommended model and image resolution.
2. Choose **No splats**. In **Advanced Configuration**, select **Unified** under
   **All reconstruction presets**. Set **Maximum image resolution** to `640`,
   **Image retriever** to **Sequential**, **Frame lookahead** to `3` and
   **Correspondence** to **SIFT Brute Force**. Enter
   `image_pairs_generator.global_descriptor=null` in **Expert Hydra overrides**.
3. Choose **Modal cloud**, connect the account and select **CPU only** under
   **Modal device**. The default is one worker with two threads and 16 GB of
   memory. **Machine settings** lets you adjust these resources.
4. Choose **Run experiment**. Check for 12 cameras in **Experiments**. The
   retriangulated scene may have more tracks than the bundle adjustment result.

CPU only requests no GPU from Modal. CPU and memory usage still count toward
your account's compute usage. The locked Linux environment includes CUDA
libraries even on CPU workers. For Gaussian splatting, select an NVIDIA GPU.
Modal requires a payment method for GPU use.

### How Studio runs a Modal job

Studio builds the current checkout, checks the CPU control service, stages
inputs and submits computation. Within the running Studio host it can reuse
a completed deployment when source, account, device and resources match.
Studio still checks workspace health. Matching uploaded datasets can be reused.

A separate function runs the reconstruction on CPU or on a single GPU.
Studio uses the selected Modal device to set the worker hardware to `cpu`
or `cuda:0`. Older saved GPU configurations continue to select CUDA even
if their legacy remote hardware field says CPU. The control service rejects
incompatible device choices before starting a worker. Finished jobs
transfer authenticated result archives back to the Studio host. Input paths remain
local in the submitted record; executed source/runtime identity comes from the worker
when recorded. Source-photo resolution uses original uploaded inputs or downloaded
sample imagery.

Use Modal SDK 1.6.3 or newer for the selected image builder; `uv sync` installs the
locked integration. Account approval, GPU access and available capacity are controlled
by Modal. A deployed and healthy control service does not prove GPU execution or
successful result transfer. Verify the FunctionCall and worker container state after
completion/cancellation; a configured scale-down window alone is not E2E evidence.

## Local persistence and native Dask workers

Settings use atomic, cross-process-locked writes in
`$XDG_CONFIG_HOME/gtsfm/execution-configurations.json`, or
`~/.config/gtsfm/execution-configurations.json`. Modal credentials stay in the
native Modal profile. Saved local and Modal configurations from earlier drafts
remain readable. Legacy Ray presets stay on disk and are hidden in Studio.

For additional SSH workers, enter **SSH worker hosts**, **Scheduler host**,
**Worker Python** and the worker device. Using the same SSH alias for the
scheduler and all workers automatically tunnels the scheduler and dashboard.
Different hosts use direct Dask networking. Use the remote uv interpreter path
and shared input and output paths. The Dask temp folder is worker-local.
The optional expert YAML field can replace the SSH fields.

See [native Dask configuration](dask-configuration.md) and the [Falcon setup](../deployment/CLUSTER.md#falcon-and-other-ssh-workers).

## Verification

Start a real experiment in Studio, then verify its returned results with:

```bash
uv run python scripts/verify_studio_run.py --studio-url http://127.0.0.1:5173 \
  --job-id YOUR_RUN_ID --expected-cameras 12 \
  --output /tmp/studio-acceptance/report.json
```

Add `--require-splats` for a run that includes Gaussian splat training. The command
does not submit computation. It waits for that run, checks nonempty geometry and
the expected camera count, decodes every thumbnail and preview, requires source
and input fingerprints plus resolved configuration and measured metrics, checks
that the result archive contains the displayed geometry and original photos, and
round-trips the experiment record without starting another job. For a protected
Studio host, provide its bearer key through `GTSFM_STUDIO_API_KEY`.

Browser rendering, first-time account approval, and native provider cancellation
and GPU scale-down require separate observation. A successful HTTP response or a
local cancellation acknowledgement is insufficient evidence for those cases.
