# Generation and transformation contracts

## Typed generator

The CUDA generator builds existing Spec values from a deterministic random stream. The production selects two to four roles and one to four aligned int32 locations. Every role has an unconditional primary load and a store or conditional or unconditional atomic update. Their order is shuffled. Extras admit fences, additional reads and updates. Each role writes to the next role's primary read address in the ring grammar. This is a candidate communication opportunity. CAS can fail and leave that address unchanged. Store values may depend on an earlier result of the same role. The generated all-zero query is a probe and may be impossible.

Constraint construction reserves one register per primary load and limits total results to eight. Extra register-producing instructions become stores at the bound. Orders come from legal operation-specific domains. Shared storage requires block scope with local placement. Global cross-block instances use device or system scope. System scope assumes a single GPU using its own device allocation. All inputs undergo the same strict Spec validation. SM70 is the minimum architecture gate. Toolkit acceptance of a requested target still requires compilation. There is no general branch, pointer arithmetic, data-dependent address, or divergent control-flow generator. Conditional writes are limited to strong CAS. General source generation covers more than either the inline PTX backend or the formal engine can accept. Test these layers separately.

The Python iterator generate(count, seed, max_roles=4, max_ops=3, sm=86) accepts 1 to 100,000 requested programs, a role cap of 2 to 4 and an operation cap per role of 2 to 8. It stops with an error after ten draws per requested program in aggregate if the uniqueness target cannot be reached.

## Identity

For each of up to 24 role permutations, number accessed locations in first-use order, number registers within their role in definition order, and encode the ordered operation tuples plus initial states and address spaces. The canonical ID is SHA-256 of the lexicographic minimum. Unused locations, names, placement, seed, target predicates and the identity of physical threads are excluded. This equivalence applies to abstract program structure with inclusive scopes. Use the original Spec digest, actual projection and launch configuration for measurements and replay. Canonical hashes cannot identify physical binaries.

## Coverage and scheduling

The syntactic metric counts distinct operation, order and scope triples. For modeled coverage execute a single program-order-preserving round-robin sequential history. Each event label contains that same triple. Count distinct typed motifs across the campaign.

* po links adjacent events in a role, including fences.
* rf links the last writer to a reading event, including a failed CAS.
* co links the previous modification to a successful write or update.
* data links a register producer to the consuming write.
* failed marks an unsuccessful CAS.

The rf and co motifs distinguish initialization, local and remote writers. The witness accounts for signed modular addition. This one sequential history underapproximates behavior. Its features depend on role numbering even for canonical duplicates, so deduplication can suppress a distinct sampled history. The metric measures neither weak-state completeness nor physical coverage. Coverage growth at proposal i is the cardinality of the union through i. Actual observed register tuples and compilation results are separate data.

All strategies charge one proposal per step including duplicates. Fixed cycles through the sorted catalog, including its PTX-only cases. Random samples the addresses independently and uniformly given the selected number of locations. It retains the legal role skeleton and operand constraints. It does not sample uniformly from all possible programs. Grammar uses ring-constrained addresses. Semantic coverage uses the same grammar until it has a corpus, then chooses with probability one half to mutate a uniformly selected retained parent. A uniformly selected operation gets a resampled legal order and scope, and possibly a new valid address. Mutation can be neutral. Only programs contributing at least one new motif are retained. At completion remove a member if every motif it contributes is still covered without it. This gives an inclusion-minimal cover under the deletion order. It does not solve minimum set cover.

The deduplicate=False ablation still computes canonical identity for reporting but evaluates repeats. Grammar disables feedback. Random disables ring constraints. Fixed provides a catalog baseline whose saturation reflects its limited size. Equal proposal count does not imply equal elapsed time. Compare repeated seeds, saturation and defect sensitivity separately.

## Metamorphic relations

Each yielded tuple gives a name, validated altered Spec, relationship and projection. Projection element i selects the altered register index representing original register i. Observations are register tuples, never timing or final memory.

|Change|Applicability and projection|Expected relation|
|---|---|---|
|Register renaming|Bijection applied to all destinations, references and target terms. Identity tuple ordering.|Equivalent|
|Location renaming|Bijection carries initial values, address spaces and every access. Identity tuple ordering.|Equivalent|
|Reverse roles|At least two roles, no explicit thread identity operand. Renumber roles and invert the register block permutation.|Equivalent under abstract symmetric scheduling|
|SC strengthening|Load, store and fence programs with at least one non-SC order. Preserve addresses and output ordering.|Subset hypothesis|
|System widening|Only device-scoped global accesses on the single-GPU domain. Preserve output ordering.|If the original target is excluded, it should remain excluded|

check_transforms compares exact sequential interleavings only, using the existing 50,000-schedule bound. Excessive counts return unsupported. A reachable original safety target gives inapplicable. Passing this test checks tuple correspondence and sequential semantics only. Strengthening and widening have trivial order effects in that projection. A weak-memory claim needs a separate model comparison. Local arithmetic rewrites and arbitrary independent reordering are outside the IR and receive no equivalence claim.
