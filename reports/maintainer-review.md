# Maintainer review

This review started from `ff62eed` on a clean `main` branch. The working refactor is on `refactor/engineering-quality`. The original history was preserved. No remote publication was performed for this branch.

## Changes

- Shortened the README by removing repeated installation and experiment walkthroughs. It now leads with the tool’s two evidence paths, tested scope, concise setup, and links to the detailed method reports.
- Added a maintainer guide covering the code path, model boundaries, debugging entry points, semantic invariants, and exercises. The exercises are proposals, not claims about the owner’s experience.
- Tightened `runner.execute` argument checks. Fractional or boolean iteration controls now raise `TypeError`; non-finite or non-positive timeouts and out-of-range values fail before compilation when the returned generator is consumed. Added ten parameter regression cases.
- Kept the CLI, valid execution parameters, CUDA/PTX emission, formal models, evidence schemas, and hardware harness unchanged. No abstract hierarchy or speculative wrapper was found that justified removal. Research records and historical reports were retained.

## Measured repository size

Line counts use tracked text files and `splitlines()`. The after snapshot includes the new ownership guide and excludes this review file.

| Metric | Before at `ff62eed` | After refactor snapshot |
|---|---:|---:|
| Tracked files | 234 | 235 |
| Python files / lines | 73 / 9,648 | 73 / 9,687 |
| C++ and CUDA files / lines | 2 / 275 | 2 / 275 |
| Markdown, RST, and text files / lines | 42 / 2,141 | 43 / 2,103 |
| Core runtime dependencies | 4 | 4 |
| Catalog configurations | 51 | 51 |
| Full-suite tests passed | 390 | 400 |
| Full-suite failures / skips | 0 / 0 | 0 / 0 |

The Python line increase is the new input validation and its regression cases. The documentation line count fell despite adding the guide, because repeated README sections were removed. The dependency set was left unchanged. The core package declares four direct requirements. Optional extras remain scoped to research, analysis, dashboard, development, and release tasks.

## Verification

- The baseline full suite passed 390 tests on the available RTX 2050 after adding the WSL driver tools to `PATH`.
- The refactored full suite passed 400 tests on the same GPU. All ten new invalid-parameter cases passed.
- `ruff check`, `ruff format --check`, Python `compileall`, strict MkDocs, and `pip check` passed.
- `make gpu` passed all five CTest entries, including generated CUDA and inline-PTX executions and collector checks.
- Compute Sanitizer memcheck, racecheck, synccheck and initcheck passed for both smoke backends. Nsight Compute collected metrics for both.
- No new CUDA memory-ordering code was introduced. Existing compiler refinement and Herd7 evidence remains unchanged.

## Review limits

The formal result is bounded to the documented event and PTX subsets. Hardware evidence comes from one RTX 2050 and is observational. Clang 23.1.8 warned when paired with CUDA 13.3.73, so the CUDA 13.2 comparison is the primary compiler evidence. Compiler-refinement role modules are compiled and analyzed, not launched as GPU experiments. These limits remain material for any claim about other architectures, toolchains, or general compiler correctness.

No performance improvement was measured or claimed. The existing file layout and separate research artifacts were retained because they support distinct implementation, experiment, evidence, and publication tasks. CUDA source, core semantics, build infrastructure, and archived evidence received targeted review, but this pass does not replace independent review of NVIDIA API semantics or the formal CAT model.
