# Artifact evaluation

The source bundle is generated from the committed research branch by `python scripts/pack_study.py`. Its name includes the first ten characters of the revision. Recompute the printed SHA-256 after transport. Extract the archive in a new directory. Run the following commands there under Linux or WSL2. The ZIP contains source, public documentation, test inputs, references, paper and recorded evidence. It excludes the private build cache and generated executables.

## Environment

Ubuntu 24.04.5 under WSL2, Python 3.12.3 with pip and venv, GCC 13.3, CMake 3.28.3, Ninja 1.11.1, Git 2.43, Z3 4.13.4.0. The live catalog comparison used Herd7 7.59. The NVIDIA environment used driver 610.78, toolkit 13.3.73, compute capability 8.6, one GeForce RTX 2050 with 4096 MiB, Nsight Compute and Compute Sanitizer 2026.2.1.0. The compiler pipeline needs a C++20 toolchain, libcu++, NVCC, ptxas and cuobjdump. The tested case does not depend on Clang CUDA. Tectonic 0.17.0 compiled the typeset draft and bibliography on Windows. A Fontconfig default-config warning was emitted during conversion. The PDF was produced.

The pinned Linux Python environment is described in constraints-py312-linux.txt, with the exact Z3 version in pyproject.toml. Bootstrap needs package access or a populated package cache. Herd7 and NVIDIA tools are installed separately. Plan for several GB of disk space for compiler caches, dependencies and temporary builds. Default GPU buffers are limited to 64 MiB and at most half of free memory. Runtime context overhead is additional. Full time depends on compiler caches, scheduling and storage. Avoid running conflicting work during timing trials.

```bash
export GMML_ENV="$HOME/.venvs/gsv"
bash scripts/bootstrap.sh
source "$GMML_ENV/bin/activate"
export PATH="/usr/local/cuda/bin:$PATH"
python -m pip check
```

## Replay without a GPU

```bash
python scripts/check_study.py
bash scripts/research.sh replay
python -m pytest -q -m 'not gpu'
bash scripts/research.sh cpu
```

The snapshot is fixed. Its checker requires 61 completed semantic records and compares three paired campaign summaries. Inspect research/results.json for raw per-strategy growth curves, solver timings, the reduction trace, mutation results and generated examples. research/executions.json adds the actual compiler probes and paired trial rows. Replay reconstructs SMT assignments and cross-checks the 40 catalog outcomes against the finite history model. These checks cannot authenticate the recording machine or prove device execution independently. Host tests requiring Herd skip if it is absent.

## Extended catalog reproduction

Use the research environment above. The first command checks archived states, graphs, negative controls, trial accounting and any available live Herd tests without requiring a GPU. The compiler comparison requires NVCC and Herd7. The last command requires the GPU and consumes the preceding comparison file.

```bash
python -m pytest -q -m 'not gpu' tests/test_versions.py tests/test_remaining.py
PYTHONPATH=. python scripts/validate_versions.py
PYTHONPATH=. python scripts/validate_remaining.py
```

The compiler comparison produces build/versions/summary.json. Expect 49 direct checks plus two counterpart checks, with 255 case/tuple combinations. The measurements produce build/versions/remaining-gpu.json. Expect 24 runs of 200,000 measured instances each. Histograms may vary. Add --gpu to validate_versions.py for the six earlier GPU cases. See [compiler validation](compiler-validation.md) for interpretation.

## Compile and run separately

```bash
gmml verify MP_ar --arch 86
gmml differential SB_relaxed
bash scripts/research.sh compiler
gmml minimize build/research/padded
gmml reproduce build/research/reduced
gmml doctor
make gpu
bash scripts/check-tools.sh
bash scripts/research.sh gpu
```

The research evaluation defaults to SM 86 for role probes. It uses fixed seed 42 for the 10,000-program cohort, three 50-proposal comparisons per strategy, compiler probes for every catalog entry, three NVCC levels for three cases, 16 synthetic edits, three paired GPU seeds and eight generated programs. The separate historical diagnostics are documented in gpu-validation.md. They are outside the default pipeline. To execute all study stages consecutively use `bash scripts/research.sh full`. The adaptive checkpoint resumes completed trials when configuration and device match. Use a clean workspace for a new replication. The concurrent harness and the separate per-role probes may generate different machine code.

## Installation isolation

Use a new environment for the wheel. Running from a source tree with PYTHONPATH set can trick pip into treating the package as already installed. The isolated interpreter is essential.

```bash
python -m build
python -m twine check --strict dist/*
wheel=$(mktemp -d)
python3 -m venv "$wheel"
unset PYTHONPATH
"$wheel/bin/python" -m pip install --force-reinstall dist/*.whl
"$wheel/bin/python" -I scripts/check_distribution.py
"$wheel/bin/python" -m pip install z3-solver==4.13.4.0
"$wheel/bin/python" -I scripts/check_study.py
```

For the source package, unpack the tarball into a new directory with one leading path component stripped, then run the host suite and strict MkDocs there. Hosted CI is unexecuted. Local outcomes are recorded in [the completion report](completion.md).
