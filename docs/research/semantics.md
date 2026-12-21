# Supported semantics and evidence

## Model contract

The research checker uses the same validated program as source generation. It compiles one CUDA global entry for each role, with a pointer argument for each memory location and one output pointer. These entries serve as translation probes. Each entry body is interpreted as one logical thread. They are never launched as a sequence of kernels. Such launches would introduce ordering. The measured kernel instead uses the existing per-instance harness. Optimizations in that kernel can differ.

|Feature|CUDA harness|Inline PTX harness|New SMT translation checker|
|---|---|---|---|
|Global int32 load, store|Yes|Yes|Yes, multiple constant writers, including equal values|
|Relaxed, release, acquire|Yes|Yes|Yes, no consume|
|SC accesses|Yes|Leading-fence ABI|All operations SC if an access is SC|
|SC and other fences|Yes|One-sided may strengthen|SC, acquire, release and acq_rel|
|CTA, device, system|Yes|Yes|Only mutually inclusive on one GPU|
|Shared words|CTA only|CTA only|Excluded|
|Thread scope|One role|Isolated relaxed via CTA|Excluded|
|CAS, exchange, fetch-add|Yes|No SC RMW here|Constant operands, strong CAS, returned old value|
|red and membar|No dedicated source equivalent|Yes|Excluded|
|Copied register as operand|Yes|Yes|Excluded|
|Conditional effect|Strong CAS|CAS|No general branches or predication|
|Arbitrary pointers, aliases, mixed size, proxy, CPU or peer|Excluded|Excluded|Excluded|

One to four roles, up to ten source events, six observed loads or RMWs and twenty target events. Every read is observed. No reuse of output slots, external writers, private storage aliasing or non-atomic conflicting accesses. Distinct scopes must both include the other role. Each process uses one device and one synchronization domain. The [CUDA C++ scope rules](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html) cover the one-GPU allocation case. System scope does not test CPU visibility.

## Versioned executions

For repeated stores, writes of the initial value or any RMW, schema 2 uses a distinct bounded position per access to each aligned word. Positions witness local serialization. They impose no cross-word total order. Reads of the same version need no coherence edge between them. A read returns the latest preceding active write or initialization. Each RMW occupies one position. Exchange publishes a constant and fetch-add uses 32-bit modular addition. Observations use signed int32 values. The solver blocks entire register tuples and retains one possible graph per tuple, including positions, modification order and actual writes. Replay fixes the saved positions and SC order before checking that graph.

For [C++ strong CAS](https://eel.is/c++draft/atomics.types.operations) a mismatch is a read. It cannot release or extend a release sequence. Acquire effects remain for acquire and acq_rel. The target models the unchanged-value assignment in [PTX 9.3 atom.cas](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-atom) as a new same-value version. This is a modeling assumption. Herd's C frontend and the separate catalog enumerator use read-only failure. The relaxed CAS case checks old values only and cannot resolve the difference.

Transitive reads-from paths through modifying RMWs implement [C++20 release sequences](https://eel.is/c++draft/intro.races). A plain intervening write cuts that path. The target also considers strong same-location release and acquire patterns per PTX §8.8. The rank and causality rules below apply with per-version coherence. CUDA and PTX share the position encoding. Differential checks cover the reviewed cases only. Unrecognized lowering stops the check.

## Single-writer fast path and common rules

1. Role order gives all earlier-to-later pairs. Initialization precedes the sole write in modification order. A read selects the initialization or the write with one Boolean. No writer forces initialization. Reads-from, from-read and increasing observed versions give per-location coherence edges. There are no dependent loads, address calculations between events or conditional branches in the supported model, so data, address and control dependency relations between events are empty.
2. Reading from a release with an acquire gives synchronization. Include preceding release fences and following acquire fences with appropriate order. Add program order and close transitively. Reject cycles and coherence reversals. This implements the single-writer fragment of [atomic ordering](https://eel.is/c++draft/atomics.order) and [fence synchronization](https://eel.is/c++draft/atomics.fences). This fast path has no RMWs.
3. CUDA SC operations receive a bounded distinct total rank respecting the modeled happens-before edges. Each coherence edge induces rank constraints between a preceding SC fence or SC operation and a following SC fence or SC operation. Treating the closure as an order constraint is a model assumption. Do not extrapolate to general mixed SC source programs.
4. For the target, include the SC fence order directly in the base relation. Check communication against the closure and disallow a read of the initial value after an observation of the writer followed by base causality. This specializes [PTX 9.3 sections 8.8 through 8.10](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model) to aligned strong memory events on disjoint generic-proxy words. Assumptions prohibit speculative values with no writer. There is no general proxy or thin-air solver.
5. The [CUDA 13.3 atomic ABI](https://docs.nvidia.com/cuda/archive/13.3.0/ptx-writers-guide-to-interoperability/atomic-abi.html) permits a sequence of SC fence then relaxed store or acquire load. The parser retains actual fences, including their absence. It follows parameter loads, global conversions, literal moves and scalar output offsets. Match non-fence accesses in role order by kind, location and value. Check each loaded register reaches the expected output offset. Reordered accesses, ambiguous mappings, unmatched output stores and unrecognized instructions stop verification. The parser is a whitelist for complete emitted modules, not a PTX assembler. Only assembled, trusted compiler output is evidence of compilation.
6. Enumerate feasible reads-from assignments until UNSAT after blocking each full Boolean vector. The observation projection orders register values by the source roles and operations. Inclusion concerns those projected tuples only. Empty sets, a timeout or an incomplete mapping cannot establish refinement. Observations from a GPU are checked separately. Graphs represent possible model executions.

## Replay

The authoritative evidence is bundle.json. It contains typed source and target events, input and PTX, versioned assumptions, projection, SMT-LIB, solver identity, states, example graphs, optional compiler hashes and commands, and the decision. The first extra tuple carries an UNSAT core for its source query. Opening a full directory also checks sidecars. A portable JSON file can be replayed alone. Rebuild the event encodings, check each stored state with its ranks, recompute graph closure, block each vector and test exhaustion. No supplied shell command or supplied SMT program is executed. The fresh SMT text is compared with the stored text. A compiler hash helps detect accidental mismatch but cannot authenticate a submitted bundle.

[Z3 supports proof generation](https://microsoft.github.io/z3guide/programming/Parameters/). A production proof certificate would need an independent proof checker and translation validation. This implementation uses replay and UNSAT cores. It contains neither a separately verified proof kernel nor a proof of equivalence to the ISA. The historical Herd route and hand-derived tests offer independent checks on catalog state sets. Shared assumptions can survive all checks.
