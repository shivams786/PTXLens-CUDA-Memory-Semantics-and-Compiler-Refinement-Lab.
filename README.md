# PTXLens

PTXLens is a CUDA and PTX memory-ordering study tool. It runs GPU litmus tests and checks selected compiler lowerings against a bounded source model. The repository name and Python package remain GPU Memory Model Lab (`gpu-memory-model-lab`).

## Scope

The project has two distinct paths:

- **Hardware experiments** compile and execute litmus kernels, then count observed register tuples. These measurements describe a particular GPU and toolchain. They cannot prove an outcome impossible.
- **Bounded refinement checks** compile isolated CUDA role functions to PTX, parse a deliberately restricted instruction subset, and compare target tuples with the source model. These are checks within that model, not a proof of general compiler correctness. The isolated roles are not launched.

The catalog contains 51 configurations. The checker covers 49 direct CUDA mappings and two explicitly labeled CUDA counterparts for PTX-only operations. CUDA 13.2.86 with NVCC and Clang 23.1.8 was checked on SM 86. CUDA 13.3.73 was also checked, with a Clang warning that this toolkit is newer than its supported version. One RTX 2050 was used for the recorded runtime experiments. See [compiler validation](reports/compiler-validation.md), [GPU validation](reports/gpu-validation.md), and [limitations](reports/limitations.md) for evidence and scope.

## Install and inspect

Use Linux or WSL2, Python 3.11 or newer, and a virtual environment. Install optional research dependencies for Z3-backed checks.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,research]'
gmml list-tests
gmml describe MP_ar
```

The core package can generate and run CUDA or PTX litmus tests. GPU execution additionally requires a compatible NVIDIA driver and CUDA toolkit. The refinement comparison requires NVCC, Clang with the NVPTX target, `ptxas`, `cuobjdump`, Herd7, and Z3. Tested toolchain setup and commands are in the [reproduction guide](docs/reproduction.md) and [compiler report](reports/compiler-validation.md).

## Verify

```bash
# Host tests, formatting and documentation
make test
ruff check gmml scripts tests
ruff format --check gmml scripts tests
make docs

# With CUDA and an available GPU
make gpu
python -m pytest -q

# With NVCC, Clang, Herd7 and Z3
gmml verify MP_ar --arch 86
gmml differential MP_ar
python scripts/compare_compilers.py --all
```

`make test` excludes GPU-marked tests. Full pytest runs them when the required hardware and tools are available. The compiler comparison is an independent analysis path from the runtime harness. See [method and assumptions](docs/research/semantics.md) before interpreting results.

## Research and maintenance

- [Architecture and design decisions](docs/research/architecture.md)
- [Semantics and PTX mapping](docs/research/semantics.md)
- [Related work](docs/research/related-work-matrix.md)
- [Reproduction and artifact checks](docs/reproduction.md)
- [Technical ownership and debugging guide](docs/ownership.md)
- [Open limitations](reports/limitations.md)

The repository combines established litmus testing and formal-model techniques. It makes no priority or novelty claim. The source and report files preserve compiler fingerprints, bounded-model assumptions, and archived evidence. New output under `build/` can contain local paths and machine details and should be reviewed before sharing.

## License

The project is distributed under the [MIT License](LICENSE). See [contributing](CONTRIBUTING.md) and [security](SECURITY.md) for repository policies.
