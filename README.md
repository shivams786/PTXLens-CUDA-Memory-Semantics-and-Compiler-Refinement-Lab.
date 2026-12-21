# GPU Memory Model Lab 2.0 — GPU Semantic Verification Engine

**Experimental research platform.** Does compiling a CUDA synchronization pattern permit a register tuple that the source model excludes? The research commands check complete, bounded observation sets for separately compiled role bodies. They preserve compiler output, graph witnesses and solver inputs. A second path runs concurrent kernels on a GPU. The two paths have different code generation and evidentiary limits.

Read the [architecture](docs/research/architecture.md), [supported semantics](docs/research/semantics.md), [prior work](docs/research/related-work-matrix.md), [evaluation](reports/research-evaluation.md) and [preliminary manuscript](paper/main.tex). This is an engineering integration of existing methods. No genuine compiler defect or priority claim was established.

The [catalog validation](reports/compiler-validation.md) covers **49 direct CUDA-to-PTX checks and two CUDA counterpart checks** for PTX-only operations. Run `PYTHONPATH=. python scripts/validate_versions.py` with the research environment, NVCC and Herd7. Add `--gpu` for the six multi-writer and RMW measurements. Then run `PYTHONPATH=. python scripts/validate_remaining.py` for the final five GPU cases. The original paper and study data describe the earlier 40-case cohort.

[Clang and NVCC](reports/compiler-validation.md#clang-and-nvcc-on-sm-86) matched all 51 modeled event sequences and projected register sets at O3 on SM 86. CUDA 13.2 is the primary comparison. Clang warned on 13.3. Run `PYTHONPATH=. python scripts/compare_compilers.py --all` with both toolchains and Herd7. The separately compiled roles are never launched.

The [dependent load-buffering study](docs/research/load-buffering.md) compares model predictions with 8,388,608 target instances and separate controls. [Herd7 results](research/lb/models.json) and [trial histograms](research/lb/trials.json) support offline replay. A separate [model disagreement audit](research/lb/disagreement.json) isolates why the local PTX projection admits (1,1) and RC11 excludes it. Recheck with `PYTHONPATH=. python scripts/audit_lb.py --replay`.

## Research quick start

Use Linux or WSL with Python 3.12 and venv support. Run these commands from the project root. The bootstrap installs the pinned solver and analysis tools into a dedicated environment.

```bash
export GMML_ENV="$HOME/.venvs/gsv"
bash scripts/bootstrap.sh
source "$GMML_ENV/bin/activate"
bash scripts/research.sh replay
gmml generate-programs --count 1000 --seed 42
gmml fuzz --strategy semantic-coverage --budget 50 --seed 42
gmml coverage
bash scripts/research.sh cpu
```

The CPU path replays stored evidence and enumerates finite programs. The compiler path requires NVCC 13.3, ptxas and cuobjdump. Set the explicit architecture for a supported target. These examples use SM 86.

```bash
export PATH="/usr/local/cuda/bin:$PATH"
gmml differential SB_relaxed
gmml verify MP_ar --arch 86
gmml graph SB_relaxed
gmml mutate MP_ar --inject lose-release
gmml triage build/research/mutants/MP_ar-lose-release
gmml reproduce build/research/mutants/MP_ar-lose-release
bash scripts/research.sh compiler
gmml minimize build/research/padded
```

Only run the following on a compatible GPU. Keep stage runs sequential in a given workspace. Use fresh directories to obtain a new sample instead of resuming completed trials.

```bash
gmml doctor
gmml campaign run --seed 42
gmml campaign resume --seed 42
bash scripts/research.sh gpu
gmml dashboard
```

Run `bash scripts/research.sh full` for all three stages. Output is under build/research. Keep this directory private. Use `gmml research report --path research/results.json` for figures from the archived measurements. For configuration and interpretation see [hardware](docs/research/hardware.md), [generation](docs/research/generation.md), [limitations](reports/limitations.md) and [reproduction](reports/artifact-evaluation.md).

In this study 10,000 structurally distinct candidates were generated. Forty catalog programs completed bounded inclusion, eleven were unsupported, and ten synthetic weakenings produced extra tuples. Eight selected generated programs ran on the RTX 2050. Random proposals covered more sampled features than feedback guidance, and adaptive scheduling tied the fixed policy on observed tuple diversity. Sampling and finite state comparisons do not certify the compiler.

## Original lab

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

The host tests run without CUDA. Generated run data and reports are excluded from Git except for reviewed Markdown audit reports. CMake's gpu preset builds two generated message-passing executables with Ninja and runs CTest. Override native detection with `cmake --preset gpu -DCMAKE_CUDA_ARCHITECTURES=86` when needed. The Python compiler defaults to the first GPU reported by nvidia-smi. Select an explicit target on heterogeneous hosts.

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
