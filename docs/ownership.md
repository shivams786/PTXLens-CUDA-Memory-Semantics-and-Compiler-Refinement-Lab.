# Technical ownership guide

This guide is a working map of the implementation. It describes the current code and its limits. Reading it does not establish personal mastery. Use the exercises at the end to check understanding against the implementation and generated artifacts.

## Data flow

`gmml/spec.py` loads a litmus description into the validated `Spec` and is the source of catalog identities. `gmml/compiler.py` emits and compiles runtime kernels. `gmml/runtime.cu` executes trials and prints a small record protocol. `gmml/runner.py` parses that protocol and stores trial outcomes.

The refinement path shares `gmml/compiler.py`'s operation emitter. `gmml/probes.py` compiles each role separately, parses only its accepted PTX subset, and fingerprints build inputs. `gmml/semantics.py` builds the bounded source and PTX execution models. `gmml/refinement.py` enumerates observable tuples, checks inclusion, and replays bundles. `gmml/pairs.py` asks Herd7 to independently enumerate the catalog model. The models share assumptions and are cross-checks, not independent proofs of CUDA or PTX semantics.

## Model boundaries

The refinement checker covers its declared finite event model and reviewed straight-line PTX forms. It is sensitive to the source specification, projection, architecture, and memory-scope assumptions. Branches, arbitrary pointer arithmetic, general dependency patterns, and unmatched instruction lowerings are rejected or unsupported. A successful inclusion result says that the modeled target tuple set is contained in the modeled source tuple set for that input.

The live experiment path has a different execution shape. It composes test instances in a harness, launches them, and records final register values. Its counts are observations. A zero count is not an impossibility result. Check the harness in `gmml/compiler.py` and `gmml/runtime.cu` before drawing conclusions about a specific litmus test.

## Debugging guide

| Symptom | Start here | What to inspect |
|---|---|---|
| Invalid or missing litmus input | `gmml/spec.py`, `gmml/litmus/` | Parsed operation fields, scope and order validation, catalog digest |
| CUDA compile failure | `gmml/compiler.py`, generated `.cu` under `build/` | Exact command, compiler stderr, selected architecture and toolkit headers |
| Malformed runtime output | `gmml/runtime.cu`, `gmml/runner.py` | Output tags, expected histogram length, invalid and incomplete counts |
| PTX mapping rejected | `gmml/probes.py`, `research/clang/` | Full PTX instruction, parser rejection reason, compiler and toolkit pair |
| Unexpected refinement tuple | `gmml/refinement.py`, `gmml/semantics.py` | Source and target tuple sets, projection, execution witness and model assumptions |
| Herd disagreement | `gmml/pairs.py`, `gmml/ptx_reference.py`, `docs/research/semantics.md` | Generated litmus text, CAT hash, reads-from and coherence choices |
| Experiment record rejected | `gmml/analysis.py`, `gmml/oracle.py` | Spec and executable hashes, trial totals, target classification rules |

Keep experimental outputs local until reviewed. Build records can include machine details and paths. For a clean comparison, preserve compiler and tool versions and use a fresh output directory.

## Design decisions to preserve

- Keep hardware observation separate from compiler-to-model refinement. Their evidence answers different questions.
- Treat the PTX parser as a whitelist. Rejecting a new lowering is safer than silently skipping instructions.
- Keep observations projected to declared output registers. Internal atomic return values and local initialization need an explicit justification before exclusion.
- Keep per-location ordering and sequential consistency constraints in their existing model relations. Do not add cross-location ordering as a convenience.
- Do not change generated synchronization or inline PTX without inspecting the resulting PTX and checking the model mapping.
- Preserve evidence hashes and source inputs when changing a schema. Replay should reconstruct results, not execute commands stored in an artifact.

## Focused exercises

1. Trace `MP_ar` from YAML through generated CUDA, PTX parsing, source and target solving. Explain why `(1, 0)` is outside the expected source tuple set.
2. Change an acquire instruction in a temporary PTX bundle to relaxed. Re-run the offline refinement check and explain the changed ordering edges. Do not edit archived evidence in place.
3. Compare the 13.2 Clang and NVCC `MP_shared` SASS records. Identify register-allocation differences and show which PTX address offsets determine the modeled shared words.
4. Add one malformed PTX mutation test. Demonstrate that it is rejected for a specific semantic reason and run the full host suite.
5. Explain why an unobserved hardware outcome and an SMT-unsatisfiable modeled outcome support different claims.

These are proposed exercises. No completion is implied by this guide.
