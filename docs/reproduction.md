# Reproducing the lab from source

Use a fresh clone on Linux or WSL2. All commands run from the repository root unless indicated. The repository includes all specifications, the CAT model and the runtime template. Build products, device-specific results and historical campaign files are excluded. The tests use temporary directories where needed.

## Host setup

Python 3.11 or newer, CMake 3.24 or newer, Ninja, Make and a C++ compiler are required for the complete host workflow. No CUDA toolkit, GPU, Nsight or Herd7 installation is required to run the host checks.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,analysis]'
python -m pip check
ruff check gmml scripts tests
ruff format --check gmml scripts tests
clang-format --dry-run --Werror gmml/runtime.cu experiments/racecheck_min.cu
cmake --preset host
ctest --test-dir build/host --output-on-failure
mkdocs build --strict
python -m gmml list-tests
```

On Linux x86-64 with Python 3.12, add `-c constraints-py312-linux.txt` to the pip install command to use the tested dependency versions. The constraints cover the application and development dependencies. Build isolation, GPU drivers, compilers and system libraries are outside that snapshot. Other Python versions resolve their own compatible dependencies.

Alternatively, `bash scripts/bootstrap.sh` installs all extras in a virtual environment, applying those constraints on the matching platform. The default location is ~/.venvs/gmml. Set GMML_ENV for a separate checkout. Activate the printed environment before running other commands. If Python lacks ensurepip, the helper can use a recent system pip with the --python option. It does not install system packages.

## Device verification

Use NVCC with C++20, CUDA atomic headers, a supported host compiler, an NVIDIA driver and an SM 7.0 or newer target supported by your toolkit. Local validation used CUDA 13.3 and SM 8.6. On WSL use the NVIDIA driver installed on the Windows host. Make sure nvcc, nvidia-smi, cuobjdump and nvdisasm are on PATH.

```bash
export PATH="/usr/local/cuda/bin:$PATH"
gmml doctor
make gpu
python -m pytest -q -ra
gmml run MP_ar --backend ptx --aggregation verify --iterations 1031 --batch 513
gmml regression results
gmml report results
```

The standalone `python -m pytest` command includes GPU tests. Use `make test` for host-only coverage. Inspect test skips when formal tools are absent. For live verification, put Herd7 on PATH or install it in the herdtools7 OPAM switch. The bundled checker was exercised with Herd7 7.59. See [catalog validation](catalog-validation.md) for a PTX-only run and the [acceptance audit](acceptance.md) for both backends. Run the PTX-only campaign before collecting other results to keep its optional historical group empty.

Compute Sanitizer and profiling need the corresponding toolkit tools and device privileges. Run `bash scripts/check-tools.sh` after the GPU build. The separate [one-word Racecheck reproducer](racecheck-minimal.md) intentionally preserves a failing tool exit for the reviewed diagnostic. A zero exit from the primary checks cannot clear that separate finding.

## Validate release artifacts

Use an empty dist directory for each build. The following builds the wheel from the source archive and checks the installed resources from an isolated interpreter. The core wheel needs no GPU libraries for specification parsing and source generation.

```bash
python -m pip install -e '.[release]'
python -m build
python -m twine check --strict dist/*
tmp=$(mktemp -d)
python -m venv "$tmp/core"
"$tmp/core/bin/python" -m pip install dist/*.whl
"$tmp/core/bin/python" -m pip check
"$tmp/core/bin/python" -I scripts/check_distribution.py
mkdir "$tmp/source"
tar -xzf dist/*.tar.gz --strip-components=1 -C "$tmp/source"
cd "$tmp/source"
python3 -m venv "$tmp/test"
source "$tmp/test/bin/activate"
python -m pip install -e '.[dev,analysis]'
make test
mkdocs build --strict
```

## CI and publication boundaries

The GitHub workflow runs host checks on Python 3.11, 3.12 and 3.13. Its separate distribution job checks both archives, installs the core wheel in a new environment, and runs tests and documentation from the unpacked source. A compiler-only step is conditional on NVCC. GPU execution and profiling require a separate trusted machine. No job uploads packages or pushes changes.

Keep local device identifiers, system paths and profiling captures out of public bug reports. Report GPU model, toolkit and driver versions, the specification digest, placement, parameters and outcome counts. Sampling can vary across otherwise identical runs. Compare accounting, supported states and invariants before comparing frequencies.
