# GPU Memory Model Lab

Run small concurrent programs on NVIDIA GPUs and compare their register outcomes with scoped memory-order rules. The lab includes 51 litmus programs across eight families, a CUDA C++ backend, an inline PTX backend and an optional Herd7 checker. Each run records the input, compiler command, device inventory, trial histograms, sampled scheduling data and classification explanations.

## Try it without a GPU

From the repository root, install Python 3.11 or newer with venv support. These commands validate a program, generate its CUDA source and run the host tests. Live Herd7 tests skip when the tool is absent.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,analysis]'
gmml describe MP_ar
gmml generate MP_ar --backend ptx
make test
```

See the [reproduction guide](docs/reproduction.md) for the tested Python 3.12 environment, optional tools, clean-checkout commands and distribution checks. The [MIT license](LICENSE) covers the project. See [contributing](CONTRIBUTING.md) and [security](SECURITY.md) before submitting changes.

## Quick start on Linux or WSL2

Use Python 3.11+, a CUDA toolkit with libcu++, a compatible C++20 host compiler and a GPU supported by the toolkit. This checkout was developed on Ubuntu 24.04 under WSL2 with CUDA 13.3. On WSL use the Windows NVIDIA driver.

```bash
export PATH="/usr/local/cuda/bin:$PATH"
python3 -m venv ~/.venvs/gmml
source ~/.venvs/gmml/bin/activate
python -m pip install -e '.[analysis,dev,dashboard]'
gmml doctor
gmml list-tests
gmml describe MP_cross_release
gmml validate gmml/litmus/sb/relaxed.yaml
gmml run MP_cross_release --iterations 1000000 --trials 3
gmml run MP_cross_release --backend ptx --iterations 1000000 --trials 3
gmml regression results
gmml report results
```

If ensurepip is missing, install your distribution's venv support or run `bash scripts/bootstrap.sh` with a recent system pip. Core installation with `pip install -e .` supports generation, execution and regression. The analysis extra adds statistics and reports. The dashboard extra includes its statistics dependencies.

Open `reports/report.md` for the table or `reports/interactive.html` for the local interactive plot. Run `gmml dashboard` from the directory containing results. The dashboard reads the local files, with no upload step.

## Experiments

```bash
gmml generate SB_relaxed --backend ptx
gmml build SB_relaxed --arch 86
gmml inspect SB_relaxed --matrix
gmml run SB_different_blocks --batch 32768 --block 128 --delay 100 --seed 7 --memory 32
gmml run-suite --category fundamental --backend cuda
gmml run-suite --category MP --backend ptx
gmml benchmark
gmml analyze results
gmml formal MP_ar --catalog
python scripts/campaign.py
```

Use `gmml compare FIRST.json SECOND.json` for two individual records. Compare matched configurations and check the input hashes before attributing differences to one variable. Absolute rates are descriptive. A zero count cannot establish impossibility. Read the [method](docs/index.md) and [oracle limitations](docs/models.md) before interpreting results.

## Tests

```bash
make test
make gpu
python -m pytest -q
make docs
```

The host tests run without CUDA. Generated run data and reports are excluded from Git except for four reviewed Markdown audit reports. CMake's gpu preset builds two generated message-passing executables with Ninja and runs CTest. Override native detection with `cmake --preset gpu -DCMAKE_CUDA_ARCHITECTURES=86` when needed. The Python compiler defaults to the first GPU reported by nvidia-smi. Select an explicit target on heterogeneous hosts.

See the [requirements audit](docs/acceptance.md) and [development status](DEVELOPMENT_STATUS.md) for the measured campaigns, profiling and remaining limits.

## Collection and regression

Host counting remains the default. Use `--aggregation gpu` on run or run-suite for a separate per-block histogram kernel, or `--aggregation verify` to compare the GPU reduction against the same raw rows. Nonbinary batches always use exact host counting. Each trial reports reduced batches, fallback batches and collection time.

```bash
gmml run SB_different_blocks --backend ptx --aggregation verify --iterations 100000 --batch 4093
gmml regression results --out reports/regression.csv
gmml report results
```

Regression validates trial totals, launch arguments, stored frequencies and any companion CSV. Analysis rejects classifications that differ from the current rules. Use regression to inspect historical differences. New records include an executable SHA-256 digest to help detect accidental cache changes. Use trusted local build directories and records. The optional comparison CSV lists stored and current classifications, including unobserved targets. Reports export PNG and SVG charts for throughput by backend, placement, scope and ordering, plus rare outcomes, convergence and oracle decisions.

## Store-buffering investigation

See [follow-up measurements and tool prerequisites](docs/followup.md). Use `gmml run SB_different_blocks --uniform --layout separated --iterations 1000000 --trials 4 --batch 32768 --seed 901` for a focused repeat. The default compact layout remains available. The adjacent and separated layouts use 256-byte rows and require two global locations. Uniform dispatch accepts mirrored store-buffering roles only. Run `gmml formal SB_different_blocks --catalog` for the experimental Herd7 model. An explicit formal check exits with status 2 on an observation alert or unavailable model. A forbidden target with no observed hits is an ordinary model result.

The [PTX 9.3 validation report](docs/catalog-validation.md) covers all 51 catalog inputs, including the six SC load/store tests and the single-role thread-scope case. Run `python scripts/pairs_gpu.py`, `python scripts/pairs_gpu.py --warps` and then `python scripts/validate_pairs.py` to repeat the GPU campaigns and compare every measured tuple against both checkers.

## Shared-memory diagnostics

Run `python scripts/shared_audit.py rmw` for the concurrent atomic control and `python scripts/shared_compare.py` for native measurements. The original load/store test still raises Racecheck findings. The [standalone one-word reproducer](docs/racecheck-minimal.md) explains why these specific atomic operations are race-free and includes a deliberately racy comparison. See [trace analysis and reproduction](docs/shared-racecheck.md) for the distinction and the separate diagnostic command.
