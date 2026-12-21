# Publication readiness for 2.0 research branch

**Conditional release as an experimental artifact.** The new branch preserves the initial audited corrections. The 2.0 name describes the research platform. Python distribution metadata retains the baseline 0.1.0 version pending a release decision. Do not publish a wheel over an existing version.

|Audience|Assessment|
|---|---|
|GitHub source release|Ready for maintainer review with the attached limitations. Keep raw build caches private. No remote or publication was configured.|
|Engineering portfolio|Suitable with measured scope and negative results. Use the interview guide.|
|Reproducible artifact|Local reproduction and offline replay verified. Independent end-to-end reproduction outside the development host remains outstanding.|
|Workshop|Preliminary methodology draft for feedback. More evidence is needed for an efficacy claim.|
|Conference|Hold. No priority result, held-out detection advantage, multi-device validation or independent compiler defect demonstrated.|
|Independent technical review|Ready. Review the PTX composition assumption, source abstraction and cross-checking boundaries first.|

Core license inventory from the earlier audit remains applicable. Z3 is added as the optional pinned research dependency under the [upstream MIT license](https://github.com/Z3Prover/z3/blob/master/LICENSE.txt). Tectonic and the TeX distribution are external build tools. No compiler or solver executables are packaged in the source archive. The new evidence contains emitted role source, PTX and hashes, sanitized metadata and measured rows. Do not assume arbitrary user-generated evidence is scrubbed. The package scan is a heuristic, not certification of licensing or origin.

See [artifact evaluation](artifact-evaluation.md), [formal audit](formal-model-audit.md), [research findings](research-evaluation.md) and [limitations](limitations.md). The earlier assessment below is historical and its test counts and release instructions applied to the prior tree.

## Earlier publication readiness at 50f4b82

**Conditional go for a scoped, experimental research and teaching artifact after the reviewed changes are included. Hold claims of conformance, novelty, statistically independent trials or fully clean sanitizer results.** The original bc150dd alone has reproducible false-success paths. Five high-severity issues and a runtime input defect were corrected locally. The [finding register](final-technical-audit.md) gives locations, reproductions, fixes and residual risks. No critical defect was confirmed. There has been no publication, push or remote setup.

## Evidence matrix

|Level|Evidence and boundary|
|---|---|
|Implemented|51 YAML cases in eight families, two source generators, bounded validator and oracle, multiple placements and collectors, local reports and optional formal tooling. CLI inputs are intentionally restricted.|
|Compiled|49 CUDA and 51 PTX catalog kernels for sm_86 with NVCC 13.3.73. Both CMake smoke executables built. Inspected representative PTX and executable SASS.|
|Hardware verified|All 100 supported pairs executed on one RTX 2050. The paired collector campaign covered 20 million instances. Separate warp, cross-block, publication, nonzero and fenced controls are detailed in [GPU validation](gpu-validation.md). The 48 fallback batches used host counting.|
|Formally checked|For 51 pinned PTX inputs, live Herd7 and the finite reference agreed on all register states, with 255 permitted of 323 candidates. The independent implementations share simplifying assumptions. This is bounded state checking. No proof of compiler correctness, full ISA semantics or hardware conformance was completed.|
|Unverified|Hosted Actions, Python 3.11 and 3.13 matrix jobs, native Windows, multiple GPUs, alternate architectures, untested optimizer combinations, arbitrary external manifests, robustness to malicious inputs and general independence of observations. Nsight Systems was not repeated during this audit. The original Racecheck reports remain open.|
|Unsupported|CUDA equivalents for the specific PTX red and membar cases, general inline PTX SC RMW, cross-CTA ordinary shared storage, underscoped conflicting accesses, arbitrary program graphs, mixed-size or alias/proxy reasoning, CPU or peer participation in these experiments.|

## Reproduction and packaging

Started with git archive HEAD at bc150dd, a new directory and an empty virtual environment. Ran scripts/bootstrap.sh with GMML_ENV set, using the pinned Linux Python 3.12 constraints. The baseline reproduced 239 passes. The corrected snapshot was copied from source files into separate directories excluding caches and generated results. Reinstalled the corrected project. A separate clean package snapshot included the new tests. Local source checks used these commands.

```bash
ruff check gmml scripts tests
ruff format --check gmml scripts tests
clang-format --dry-run --Werror gmml/runtime.cu experiments/racecheck_min.cu
python -m compileall -q gmml scripts
python -m pytest -q -ra
make gpu
mkdocs build --strict
python -m build
python -m twine check --strict dist/*
```

All passed. Corrected pytest produced 246 passes with no skips. Five CTest entries passed including a repeated host suite. They are not five independent test suites. Both archives passed strict Twine checks. Installed the wheel in a separate empty core environment and ran pip check plus its Python interpreter with -I scripts/check_distribution.py. The checker verified 51 installed inputs, packaged resources, license and CLI entry points. The unpacked source archive passed 241 tests with five GPU tests deselected using the existing test dependencies, and strict MkDocs passed. The wheel does not include the lab's external toolchains. A fresh Python environment on a configured WSL host cannot establish that a bare OS can provision the driver, CUDA or Herd7.

### What do the tests establish?

|Isolation experiment|Baseline|Corrected|
|---|---:|---:|
|Full local suite|239 passed|246 passed|
|Host with Herd7 hidden and GPU marker excluded|174 passed, 61 skipped, 4 deselected|179 passed, 62 skipped, 5 deselected|
|GPU-marked cases|4|5|
|Herd-dependent cases|61|62|

Most baseline cases are useful for a specific layer. They are not 239 independent hardware or scientific validations. Of the original cases, 51 check catalog loading, hashes, generation and witnesses, 51 compare finite outcomes against hand-coded expectations, and 51 run the live projection. Those three parameterized checks account for 153 cases. The state table is useful but authored within the same project. Six CAT mutation tests, a missing-fence test, swapped-condition and unexpected-state checks give stronger negative evidence. Baseline GPU pytest cases cover MP_ar and two collector paths on each backend. The catalog campaigns supply the broader execution evidence. Synthetic record tests mock compilation and subprocess output. Model parser fixtures do not launch hardware. The single interval test checks containment, not calibration under dependence. The five new review tests include a parameterized pair, live model alert, missing-tool and runtime/cache cases. Two more record tests challenge relabelling and collector provenance.

Missing tests worth prioritizing are multi-device remapping, a failed CAS with signed boundary values, arithmetic wrap near INT32_MAX on both backends, multi-process cache contention, runtime SM metadata corruption, systematic operand mutations and independent model disagreement cases. The original test brief was reconstructed in docs/acceptance.md. No separately supplied complete original requirements document was available to certify further scope.

## Packaging, provenance and confidentiality

The MIT project license is present in the wheel. The core Python distributions inspected locally, Pydantic, PyYAML, Typer and Rich, reported MIT. Optional packages use additional terms. Pandas reports BSD-3-Clause, NumPy lists multiple licenses, SciPy and Matplotlib carry their own notices, Plotly reports MIT and Streamlit reports Apache-2.0. The development and release dependencies include MIT, BSD and Apache projects. They are installed as dependencies. This metadata review does not certify every bundled native dependency in a third-party wheel. Preserve upstream notices if redistributing environments.

[Herdtools7](https://github.com/herd/herdtools7/blob/master/LICENSE.txt) supplies the external helper and tool under its published licensing terms, including CeCILL-B. The CAT projection is project code. The NVIDIA toolkit, libcu++ headers, profiler and driver are separately installed. Reviewed source and package manifests did not contain vendor SDK binaries, downloaded model repositories or vendored Python environments. Keep these external and follow the [NVIDIA toolkit license](https://docs.nvidia.com/cuda/eula/index.html) for any future binary distribution. This is a technical inventory, not a legal opinion.

Reviewed tracked extensions, history, contributor metadata and patterns for private paths, UUIDs, common token prefixes and private keys. The baseline had a single commit and a placeholder email domain. No credentials or private workstation paths were identified in the reviewed publication files. Pattern searches cannot rule out arbitrary secrets or certify authorship. Generated records contain machine inventory and raw logs may contain user directories. Keep build, results and generated reports ignored. Only the four named audit Markdown files are exempted in .gitignore. The local raw archive is intentionally excluded. A public replication dataset would require a reviewed redacted export.

The workflow uses pinned action revisions, read-only contents permission and disabled checkout credential persistence. Its CUDA compilation is conditional and it does not guarantee live GPU or formal tests. Local host packaging checks passed. No hosted run was triggered. Consolidating launch validation, sweep error handling and model assumptions would reduce drift. Preserve the independent model implementations rather than sharing their decision logic.

## Release boundary

Include all corrected files, both regression-test files and four reports when preparing a release. Keep alpha status, list the unresolved original Racecheck result, and separate historical sample counts from this review. A claim that no targets ever occurred is false. The fresh separated store-buffering and reduction runs contain positive observations. See the [literature comparison](research-gap-analysis.md) for prior art and open experiments. No upstream endorsement, architectural discovery or novelty claim follows.
