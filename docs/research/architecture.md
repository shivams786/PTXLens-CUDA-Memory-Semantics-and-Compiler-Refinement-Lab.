# Engineering decisions and operation

## ADR 1. Keep the experiment boundary

The typed Spec validator in gmml/spec.py remains the single input schema. gmml/compiler.py and runtime.cu own the native measurement path. gmml/probes.py generates a separate source module with the same atomic emitter. Caching keys include generated text, flags, compiler version and tool digests. Verify hashes for source, PTX, cubin and SASS. Inspect header/toolchain changes separately and rebuild in a fresh workspace when headers or environment change. A cache is local trusted storage. The frontend can use nvcc or clang++ on PATH. Both routes feed emitted PTX into ptxas and cuobjdump. Capture failures and time bounds. The selected architecture must be supported by the installed toolkit.

## ADR 2. Require explicit outcomes

gmml/semantics.py implements the finite SMT model and gmml/refinement.py owns set inclusion and replay. See [the rule matrix](semantics.md). A compiler diagnostic, invalid input, unsupported event, missing mapping, solver timeout and extra observation are different findings. Use gmml triage on the local bundle. A cluster key groups exact normalized structure, PTX digest, witness difference and mutation. Distinct build hashes can separate related failures. Root cause still requires independent investigation. No synthetic PTX is executed on hardware.

## ADR 3. Retain failed simplifications

gmml/investigate.py drops roles and operations, prunes unused memory, revalidates register dependencies and recompiles. Keep a reduction only for the same mutation and an extra tuple projected from the original. Native compile failures require the same failing stage and exact diagnostics. The reducer stops after the proposal budget or a local minimum. Compiler switches, general branch rewriting and dependency substitution are outside this reducer. The hardware reducer replays a recorded target in three processes and requires two positive trials before accepting a smaller block, batch, iteration count or removal of delay. It uses a maximum of one million rows per trial. No discovery is inconclusive. This descriptive screen has no independent-trial significance guarantee.

## ADR 4. Separate portable evidence and private state

The SQLite file build/research/lab.sqlite uses user_version 1 and a composite primary key (kind, id) with JSON payloads. Program rows use canonical hashes. Verification rows include model text and compiler metadata. Campaign, mutation, reduction and finding rows have distinct kinds. Repeating a key replaces the local row, so export separate experiments before reusing a name. The campaign checkpoint is an atomic file written after a completed hardware trial. Resume checks configuration, scheduler history, artifacts and device metadata. Generation and compilation can be rerun deterministically with caches. They do not checkpoint a solver in mid-query. Use a single writer per output directory.

Use gmml research export verification build/export.json to query local results. The dashboard reads local records and evidence, so keep the database trusted. Never distribute the raw build tree or device inventory. Campaign comparison expects the two campaign directories and referenced PTX and SASS files from matched runs. It compares counters and timing without launching code from an imported directory.

## ADR 5. Optimize a property, then measure

gmml optimize MP_ar --iterations 100000 tests five curated ordering, scope and fence alternatives against exclusion of the flag-one payload-zero pair. Require the property and completed inclusion before benchmarking. Count non-relaxed operations as a simple cost proxy, and compute the nondominated set against measured harness throughput. This cannot rank instruction latency or guarantee portable performance. All tested alternatives require one CTA. A scope reduction becomes invalid if roles move to different blocks.
