# What the oracle can establish

The checker uses the [CUDA C++ memory model](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html), [PTX ISA chapter 8](https://docs.nvidia.com/cuda/parallel-thread-execution/#memory-consistency-model), [C++ atomic order](https://eel.is/c++draft/atomics.order), [fences](https://eel.is/c++draft/atomics.fences) and [coherence](https://eel.is/c++draft/intro.races). Its assumptions include naturally aligned distinct storage, common scopes, no external writes and regular device memory.

An interleaving search enumerates up to 50,000 schedules. A witness gives a sufficient way to realize an outcome in the abstract model. Absence is decisive for the supported all-SC CUDA subset and the six pinned PTX programs lowered via the CUDA 13.3 SC ABI. Additional rules bind to reviewed specification hashes in rules.json. Unsupported mappings, malformed tuples, and unresolved outcomes have distinct labels. No rule uses the number of observations to establish permission or prohibition.

* SB asks whether both loads can see initial values. With relaxed operations or release/acquire operations that both miss the other store, there need be no inter-thread synchronization. Two SC fences would impose contradictory orders for this tuple.
* LB tests whether both loads see later writes. The reviewed LB_dependency input admits 11 under the bounded CUDA and PTX checks. The constant store supplies 1 independently and the dependent role copies it. The pair 01 lacks a value source. See the [model disagreement audit](research/load-buffering.md#resolving-the-disagreement-for-the-exact-input). Other dependency and weak-order cases without a reviewed justification remain unknown.
* MP checks publication. A release/acquire handoff or matching fence patterns order the payload before the final read. The paired pattern is illustrated in the PTX message-passing example. The release-sequence case adds a relaxed RMW to the flag.
* WRC chains a handoff through a third role. The stale read conflicts with transitive publication when both communication edges synchronize.
* IRIW and RWC probe incompatible observations of independent writes. The SC search distinguishes impossible total orders. It does not exhaust weak executions.
* Coherence cases test a single object's modification order. Two increment operations cannot both return the initial zero, nor can two successful competing zero-based CAS operations both replace zero.

## Formal adapter

General formal evaluation requires a reviewed model and matching translation. The bundled catalog checker below has narrower coverage. The default formal command reports unsupported. No other ISA is used as a proxy. For a separately reviewed model use `gmml formal NAME --manifest binding.json --result record.json`. The JSON object must contain backend, spec_sha256, version, provenance, predicate (the literal string "exists target"), model, model_sha256, litmus and litmus_sha256. File paths are relative to the manifest. The translated test name must equal NAME. The caller must verify model semantics and the existential translation. Digests only check identity.

The adapter captures herd7 -version and raw output, requires a single consistent Observation line and flags a forbidden target with nonzero observed hits. Parser fixtures use synthetic text. The separate catalog integration tests invoke Herd7 when installed.

## Experimental Herd7 catalog model

Run `gmml formal RMW_release_sequence --catalog` to compare the bundled model against the independent enumerator. The older --pairs option remains an alias. The tool can be on PATH or under .opam/herdtools7/bin in the home directory.

The [PTX 9.3 validation](catalog-validation.md) covers all 51 reviewed inline PTX inputs. Allowed means a witness exists under the listed constraints. The bundled CAT model uses C syntax to generate events and applies its own consistency rules. The adapter saves hashes, translated inputs, Herd output and reference choices in build/formal. Direct comparison accepts only matching PTX records.
