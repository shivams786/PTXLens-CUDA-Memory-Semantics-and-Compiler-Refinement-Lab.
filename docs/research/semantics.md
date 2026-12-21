# Supported semantics and evidence

## Model contract

The research checker uses the same validated program as source generation. It compiles one CUDA global entry for each role, with a pointer argument for each global memory location and one output pointer. These entries serve as translation probes. Each entry body is interpreted as one logical thread. They are never launched as a sequence of kernels. Such launches would introduce ordering. The measured kernel instead uses the existing per-instance harness. Optimizations in that kernel can differ.

|Feature|CUDA harness|Inline PTX harness|New SMT translation checker|
|---|---|---|---|
|Global int32 load, store|Yes|Yes|Yes, multiple constant writers, including equal values|
|Relaxed, release, acquire|Yes|Yes|Yes, no consume|
|SC accesses|Yes|Leading-fence ABI|All operations SC if an access is SC|
|SC and other fences|Yes|One-sided may strengthen|SC, acquire, release and acq_rel|
|CTA, device, system|Yes|Yes|Only mutually inclusive on one GPU|
|Shared words|CTA only|CTA only|MP_shared only|
|Thread scope|One role|Isolated relaxed via CTA|CO_thread only|
|CAS, exchange, fetch-add|Yes|No SC RMW here|Constant operands, strong CAS, returned old value|
|red and membar|No dedicated source equivalent|Yes|Two pinned CUDA counterparts|
|Copied register as operand|Yes|Yes|LB_dependency only|
|Conditional effect|Strong CAS|CAS|No general branches or predication|
|Arbitrary pointers, aliases, mixed size, proxy, CPU or peer|Excluded|Excluded|Excluded|

One to four roles, up to ten source events, six observed loads or RMWs and twenty target events. The discarded fetch-add result is internal. All declared register outputs are observed. No reuse of output slots, external writers, private storage aliasing or non-atomic conflicting accesses. Distinct scopes must both include the other role. Each process uses one device and one synchronization domain. The [CUDA C++ scope rules](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html) cover the one-GPU allocation case. System scope does not test CPU visibility.

## Five restricted mappings

Schema 3 binds the following checks to the exact catalog input hashes in rules.json. The special cases do not enable new general-purpose DSL constructs. They use the existing single-writer or versioned solver according to the events. In particular, the single-writer statements below about empty dependencies do not apply to LB_dependency.

* CO_thread has one logical participant. CTA-scoped relaxed PTX includes that participant. Same-word program order prevents reading initialization after the store. No cross-thread atomicity follows.
* LB_dependency uses the actual earlier load register as the stored bit-vector value. The graph records the data edge. Cycles through data and reads-from are excluded as a bounded no-thin-air assumption. The independent store on the other role has no data edge. No general dependent address, branch or arithmetic translation is checked.
* MP_shared uses one dynamic shared symbol, with declared alignment of 16 bytes under NVCC or 4 under Clang and offsets 0 and 16. The parser checks the conversion sequence, CTA scope and word identities. Compose both logical roles in one CTA assuming initialized storage of at least 20 bytes. Separately launched entries would have distinct storage. The concurrent harness uses two aligned static shared objects with a barrier after initialization. Barrier correctness and compiler changes between the two forms are outside the probe.
* SB_membar uses a CUDA device sequentially consistent fence. NVCC emitted fence.sc.gpu. [PTX ISA 9.3, membar and fence](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar) gives membar.gl SC fence semantics on SM 70 and later. Reject older targets.
* RMW_red uses a relaxed CUDA fetch-add with its return discarded. NVCC emitted atom.add. The probe models the old value internally and the catalog observes only the separate load. This isolated comparison has no acquire fence. [PTX ISA 9.3 §8.11.1](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model) gives a counterexample to generalizing this substitution because reductions cannot form acquire patterns with acquire fences. The Herd frontend represents this particular reduction with an unobserved fetch-add. This shared assumption limits independence.

## Versioned executions

For the Clang and NVCC probes the parser accepts only PTX 9.2 or 9.3 in the reviewed instruction subset. A generic `.ptr .align 1` parameter gives a minimum alignment guarantee under [PTX 9.2 §5.1.6.3](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html). The caller must still supply disjoint naturally aligned int32 objects. LLVM's raw shared address and its offset are tracked separately until converted to generic addresses. A private zero store is projected away only for the recognized single strong CAS with expected zero, one four-byte local slot and no other use of its address. Other local memory operations remain outside the parser. This projection excludes private effects from the observation set.

For repeated stores, writes of the initial value, a reviewed copy or an RMW, the versioned solver uses a distinct bounded position per access to each aligned word. Positions witness local serialization. They impose no cross-word total order. Reads of the same version need no coherence edge between them. A read returns the latest preceding active write or initialization. Each RMW occupies one position. Exchange publishes a constant and fetch-add uses 32-bit modular addition. Observations use signed int32 values. The solver blocks entire register tuples and retains one possible graph per tuple, including positions, modification order and actual writes. Replay fixes the saved positions and SC order before checking that graph.

For [C++ strong CAS](https://eel.is/c++draft/atomics.types.operations) a mismatch is a read. It cannot release or extend a release sequence. Acquire effects remain for acquire and acq_rel. The target models the unchanged-value assignment in [PTX 9.3 atom.cas](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-atom) as a new same-value version. This is a modeling assumption. Herd's C frontend and the separate catalog enumerator use read-only failure. The relaxed CAS case checks old values only and cannot resolve the difference.

Transitive reads-from paths through modifying RMWs implement [C++20 release sequences](https://eel.is/c++draft/intro.races). A plain intervening write cuts that path. The target also considers strong same-location release and acquire patterns per PTX §8.8. The rank and causality rules below apply with per-version coherence. CUDA and PTX share the position encoding. Differential checks cover the reviewed cases only. Unrecognized lowering stops the check.

## Single-writer fast path and common rules

1. Role order gives all earlier-to-later pairs. Initialization precedes the sole write in modification order. A read selects the initialization or the write with one Boolean. No writer forces initialization. Reads-from, from-read and increasing observed versions give per-location coherence edges. There are no dependent loads, address calculations between events or conditional branches in this fast path, so data, address and control dependency relations between events are empty.
2. Reading from a release with an acquire gives synchronization. Include preceding release fences and following acquire fences with appropriate order. Add program order and close transitively. Reject cycles and coherence reversals. This implements the single-writer fragment of [atomic ordering](https://eel.is/c++draft/atomics.order) and [fence synchronization](https://eel.is/c++draft/atomics.fences). This fast path has no RMWs.
3. CUDA SC operations receive a bounded distinct total rank respecting the modeled happens-before edges. Each coherence edge induces rank constraints between a preceding SC fence or SC operation and a following SC fence or SC operation. Treating the closure as an order constraint is a model assumption. Do not extrapolate to general mixed SC source programs.
4. For the target, include the SC fence order directly in the base relation. Check communication against the closure and disallow a read of the initial value after an observation of the writer followed by base causality. This specializes [PTX 9.3 sections 8.8 through 8.10](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model) to aligned strong memory events on disjoint generic-proxy words. Assumptions prohibit speculative values with no writer. There is no general proxy or thin-air solver.
5. The [CUDA 13.3 atomic ABI](https://docs.nvidia.com/cuda/archive/13.3.0/ptx-writers-guide-to-interoperability/atomic-abi.html) permits a sequence of SC fence then relaxed store or acquire load. The parser retains actual fences, including their absence. It follows parameter loads, global conversions, literal moves and scalar output offsets. Match non-fence accesses in role order by kind, location and value. Check each loaded register reaches the expected output offset. Reordered accesses, ambiguous mappings, unmatched output stores and unrecognized instructions stop verification. The parser is a whitelist for complete emitted modules, not a PTX assembler. Only assembled, trusted compiler output is evidence of compilation.
6. Enumerate feasible reads-from assignments until UNSAT after blocking each full Boolean vector. The observation projection orders register values by the source roles and operations. Inclusion concerns those projected tuples only. Empty sets, a timeout or an incomplete mapping cannot establish refinement. Observations from a GPU are checked separately. Graphs represent possible model executions.

## Replay

The authoritative evidence is bundle.json. It contains typed source and target events, input and PTX, versioned assumptions, projection, SMT-LIB, solver identity, states, example graphs, optional compiler hashes and commands, and the decision. The first extra tuple carries an UNSAT core for its source query. Opening a full directory also checks sidecars. A portable JSON file can be replayed alone. Rebuild the event encodings, check each stored state with its ranks, recompute graph closure, block each vector and test exhaustion. No supplied shell command or supplied SMT program is executed. The fresh SMT text is compared with the stored text. A compiler hash helps detect accidental mismatch but cannot authenticate a submitted bundle.

[Z3 supports proof generation](https://microsoft.github.io/z3guide/programming/Parameters/). A production proof certificate would need an independent proof checker and translation validation. This implementation uses replay and UNSAT cores. It contains neither a separately verified proof kernel nor a proof of equivalence to the ISA. The historical Herd route and hand-derived tests offer independent checks on catalog state sets. Shared assumptions can survive all checks.
