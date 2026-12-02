# PACT — Plume Autonomous Capture Technology

PACT is an **ISS-attached external payload** for autonomous detection, segmentation, and tracking
of industrial plumes in multispectral VNIR imagery from orbit. It runs a neural detector on each
frame, drives a single-axis elevation gimbal to keep detected plumes boresighted, persists science products
with integrity checksums, and exchanges authenticated commands and downlink products with the
station over a CCSDS link — with no real-time ground-in-the-loop control.

The flight software is a **Python-only `uv` workspace** under `packages/`, built as isolated
**subsystem-apps** communicating over a typed in-process message bus. (The pre-restructure
`src/pact` architecture and the earlier Rust-migration plan have both been retired.)

> **Thermal simulation moved:** the multi-node thermal sim that lived in
> `thermal_multi_node_sim/` is now its own repository,
> [Hybrinter/thermal-multi-node-sim](https://github.com/Hybrinter/thermal-multi-node-sim).
> Its history up to the move stays in this repository's git log.

---

## What It Does

| Capability | Description |
|-----------|-------------|
| **Plume detection** | The full RGB prism frame is split into an 8×8 grid. A GSD-conditioned ONNX classifier gates segmentation per tile. The detector stitches probabilities into a full-frame mask and extracts blobs for tracking. Calibration, normalization, tiling, and footprint geometry live in flight. |
| **Closed-loop pointing** | Cascaded elevation torque loop: inner PI + computed torque at ~1 ms, outer residual filter + co-rotating predictor at ~20 ms. Arbiter modes are TRACKING / REWIND / FAST_REWIND / SAFE. |
| **ISS command path** | Authenticated CCSDS command ingress (CRC + per-source sequence dedup + HMAC-SHA256 + command-dictionary validation); every command yields an ACCEPTED or REJECTED ack. |
| **FDIR / SAFE** | Heartbeat watchdog + fault-to-mode policy; SAFE-triggering faults latch the system into a single SAFE mode (stow + quiesce), exited only by ground command. |
| **Validation** | A configuration matrix of driver / compute profiles with a requirement → venue VCRM. A deterministic in-process SIL and a `sil-link-real` x86 partial run in CI, driven by declarative scenarios through the GSE harness. |

---

## Repository Structure

A `uv` workspace; the repo root is a **virtual** workspace root (builds no package):

```
packages/
  flight/   # pact-flight — the flight software (subsystem-apps; lean deps: numpy, scipy, structlog)
  sim/      # pact-sim    — SIL harness, scene generation, validation harness (depends on flight)
  tools/    # pact-tools  — artifact acceptance / SIL experiment runners / analysis
  gse/      # pact-gse    — ground support: CCSDS station emulator + declarative scenarios + orchestrator
  analysis/ # pact-analysis — design/performance studies (depends on flight + sim; not STE-mirrored)
config/     # default.toml (+ flight.toml override) — all tunable parameters, no magic numbers in source
profiles/   # sil / sil-link-real (run) + pil / hil (defined, not run) driver profiles
scenarios/  # declarative validation scenarios (scene + command timeline + assertions)
scripts/    # check_vcrm.py, check_docs.py, check_adr.py, check_flight_image.py — CI gates
docs/       # package-mirrored descriptive docs, ADRs, requirements (VCRM), validation
```

Each subsystem under `packages/flight/src/flight/` (`payload`, `fault`, `iss_iface`, `thermal`,
`electrical`) is an isolated app: a thin imperative shell around a pure decision
core, talking to peers **only** over `flight.libs.bus`. `flight.core` is the sole composition root.

---

## Getting Started

Requires Python 3.14+ and `uv`.

### Full workspace (laptop / CI)

```bash
uv sync --extra dev
```

Run the gates (the whole tree):

```bash
uv run ruff check packages scripts
uv run ruff format --check packages scripts
uv run mypy packages scripts
uv run lint-imports
uv run python scripts/check_vcrm.py
uv run python scripts/check_docs.py --strict
uv run python scripts/check_adr.py --strict
uv run python scripts/check_flight_image.py
uv run pytest -m "not e2e"
```

**Fast local iteration** (matches PR CI — skips `slow` integration/training tests):

```bash
uv run pytest -m "not slow and not e2e" -n 2
```

**Package-scoped** while editing one member:

```bash
uv run pytest packages/flight -m "not slow and not e2e"
uv run pytest packages/tools -m "not slow and not e2e"
```

**Full suite** (matches `main` push + nightly slow job):

```bash
uv run pytest -m "not e2e" -n auto
uv run pytest -m "slow" -n 2
```

CI shards tests across parallel jobs (`test-flight`, `test-sim`, `test-gse`, `test-tools`).
PRs run the `pull_request` workflow once; `push` CI is `main` only. The required merge
check is the fan-in job `gates`. Lean shards sync with `uv sync --extra dev-ci-flight`
and omit `pact-tools`. See [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

Mark `@pytest.mark.slow` on the expensive test, not on the whole module.

### Flight-only (payload computer / experiment image)

```bash
uv pip install "./packages/flight"
```

Optional extras `inference`, `camera`, and `gimbal` exist as empty roles. Fill them when an onboard
runtime is chosen:

```bash
# later, when the onboard runtime is chosen:
# uv pip install "./packages/flight[inference]"
```

Workspace equivalent:

```bash
uv sync --package pact-flight --no-dev
```

### Training box

```bash
uv sync --package pact-tools --extra export
```

The default `pact-tools` install includes torch and torchvision. The `export`
extra installs onnx.

GPU training needs no extra flag. On Windows, `torch` and `torchvision` resolve from the CUDA 13.0
PyTorch index (`https://download.pytorch.org/whl/cu130`); on Linux the PyPI wheel already bundles
the CUDA 13.0 runtime. Both need an NVIDIA driver that supports CUDA 13.0 or later, and neither
needs a separate CUDA toolkit install. macOS is CPU-only. Confirm the GPU after a sync:

```bash
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

A CUDA-enabled install prints a `+cu130` version tag on both Windows and Linux. Availability is
`True` once an NVIDIA GPU and a matching driver are present. The train loop selects CUDA when it is
available; pass `--device` to override.

Build a finished dataset from reviewed examples, then train and export through
the model tools command:

```bash
pact-tools ml-models dataset build --source flight \
  --source-dir raw/reviewed-flight --out datasets/flight
pact-tools ml-models train --kind segmentor --dataset datasets/flight \
  --run-id segmentor
pact-tools ml-models export \
  --checkpoint artifacts/runs/segmentor/checkpoints/last.pt \
  --out artifacts/segmentor.onnx
pact-tools ml-models accept --artifact artifacts/segmentor.onnx \
  --manifest artifacts/segmentor.json --dataset datasets/flight
```

Repeat training, export, and acceptance for the classifier, then use
`pact-tools ml-models pair` with both sidecars to create the deployment manifest.
Export and pairing check training GSD coverage. `--allow-partial-gsd` records an
explicit coverage exception; `--dynamic-spatial` creates a research export that
cannot pass flight promotion or pairing. Export and pairing write artifacts;
they do not activate models on the payload.

Flight expects dynamic-batch `image` and `gsd` inputs, with fixed 193×258 image tiles
for the default 1544×2064 frame and 8×8 grid. GSD is lateral/along-track metres
encoded as `ln(gsd / gsd_reference_m)`. The checked-in factory graphs at
`data/models/active_classifier.onnx` and `data/models/active_segmentor.onnx`
use the previous single-input contract and are rejected by the new loader.
Compatible trained artifacts are required for `compute=real`; scripted SIL
exercises the tiled path without those artifacts. Ground dataset geometry and
full-frame evaluation reuse flight processing APIs. The retired `tools.inference`
workflow is replaced by `tools.ml_models`.

Training-example collection, configurable negative/positive balancing,
training-example storage, and downlink are deferred. Flight owns these
future collection responsibilities; ground owns preparation and training
after positive and negative examples are compiled.

Use `python -m tools` as an alias for `pact-tools`.

Run a declarative SIL scenario through the GSE harness (from the repo root):

```python
from gse.scenario import load_scenario
from gse.orchestrator import run_scenario

scenario = load_scenario("scenarios/closed_loop_pointing.toml")
report = run_scenario(scenario, f"profiles/{scenario.profile}.toml")
print(report.passed, report.failed, report.skipped)
```

---

## Architecture Principles

- **Subsystem-app + typed bus.** No app references another; all inter-app communication is a typed
  message on the `MessageBus`. Composition (bus, clock, drivers, scheduler) lives only in
  `flight.core` (and `sim.sil` for SIL).
- **Pure decision cores.** Controller, arbiter, tracking, watchdog, and policy are pure functions —
  no I/O, no bus, no clock reads; state in, state + messages out — so they are deterministic and
  replayable from logs.
- **HAL Protocols + lazy SDKs.** Every device is a `@runtime_checkable` Protocol returning
  `Result[..., FaultCode]`; real vs sim drivers are injected by the composition root through one
  `select_drivers(config)` factory. SDK imports (PySpin, onnxruntime, pyserial) are lazy.
- **Result, not exceptions.** Library code returns `Result[T, E]`; only process entry points raise,
  and only for unrecoverable startup failures.
- **Validation as a configuration matrix.** Profiles are points in a {sensor, gimbal, compute,
  link, clock} space; a requirement → method → venue VCRM (`docs/requirements/vcrm.md`) is the
  organizing spine, enforced in CI by `scripts/check_vcrm.py`.

Reference hardware (FLIR Blackfly S mono + 2x2 mosaic filter, PTU-class gimbal, Jetson Orin
NX-class compute, Ethernet/CCSDS station link) is nominated in package and validation docs.

---

## Documentation

- **[`docs/README.md`](docs/README.md)** -- documentation map (start here).
- **[`docs/flight.md`](docs/flight.md)** / [`sim`](docs/sim.md) / [`gse`](docs/gse.md) /
  [`tools`](docs/tools.md) -- package-mirrored as-is descriptions.
- **[`docs/style/ste-guide.md`](docs/style/ste-guide.md)** -- STE100-inspired writing rules.
- **[`docs/requirements/vcrm.md`](docs/requirements/vcrm.md)** -- requirement to venue matrix.
- **[`CLAUDE.md`](CLAUDE.md)** -- cross-cutting patterns and invariants for contributors.

Design decisions are recorded in the repository and package decision indexes linked from
[`docs/README.md`](docs/README.md). Descriptive pages do not link to those records.

---

## Team

| Area | Owner |
|------|-------|
| Gimbal Control | Vin Manoj Nair |
| Imaging | Param Patel |
| AI/ML | Aiden Kampwerth |
| Communications | Vin Manoj Nair |
| Power / Electrical | Matthew Thanjan |
| Structures | Riley McNew |
| Thermal / Safety | Steven Minniear |
