# Archived PTX pairs validation

This page records v1. See [catalog validation](catalog-validation.md) for the current model and reproduction commands.

**Result.** Herd7 7.59 and a separate implementation of the PTX rules agreed on 44 of 44 case/tuple decisions. The 11 input files cover four distinct programs. Placement variants repeat the same semantic question. The comparison leaves the original CAT rules unchanged.

## Scope and evidence

The fresh CUDA 13.3.73 build for SM 8.6 declares PTX 9.3. The reference is NVIDIA's [archived PTX ISA 9.3, chapter 8](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model). Section 8.10 is the axiom section within that version. The NVIDIA message-passing and store-buffering examples use system scope. Our tests use GPU scope with all participants in the same device and memory synchronization domain. Both scopes include both roles here.

The reference enumerator reads the typed program. It does not read the case name, expected outcome, CAT code, Herd output, prior classifications or device measurements. It shares the lab's validated input parser. This is an independent implementation check, with no external review or vendor certification.

| Program | Files | Permitted ordered register pairs | Excluded |
|---|---:|---|---|
| Relaxed store buffering | 4 | 00, 01, 10, 11 | None |
| Store buffering with two SC fences | 1 | 01, 10, 11 | 00 |
| Relaxed message passing | 4 | 00, 01, 10, 11 | None |
| Release/acquire message passing | 2 | 00, 01, 11 | 10 |

In SB the first value is the load of y by role 0 and the second is the load of x by role 1. In MP both values come from role 1, first the flag y and then the payload x. Each location starts at zero and receives one store of one. A register value therefore identifies the exact write it read.

## Derivation from the ISA

1. **Scope and access assumptions, §§8.4–8.8.** Each shared address is a distinct, aligned global int32, accessed through the generic proxy with matching widths. No aliases, mixed sizes, external writers, RMWs or asynchronous operations occur. Conflicting operations are morally strong. A warp is not a separate memory scope.
2. **Write and read choices, §§8.9.2, 8.9.6–7 and 8.10.1–5.** Initialization completes before launch. Per address there is only one possible coherence order, initial write before the program store. Single-copy atomicity and constant stores leave two possible sources per load. There is no data-dependent store, and each role accesses a given address at most once. No additional per-location program-order cycle or thin-air dependency is possible.
3. **Ordering, §§8.9.1–5.** Start with program order. Add synchronization when an acquire reads the matching release. Enumerate both orientations of the two mutually inclusive SC fences where present. Close base causality transitively. Add an observation followed by base causality as a separate step, without taking another transitive closure. An arbitrary relaxed read does not publish every earlier operation in the writer.
4. **Rejection, §§8.10.2 and 8.10.6.** Reject a read of a causally later store or a read of the initial value when the program store is causally prior. A tuple survives if at least one fence ordering admits it. The enumerator records both directions and their individual reasons.

For fenced SB, if role 0's fence comes first, the store to x precedes role 1's load of x in causality. Thus r1 must be 1. Reversing the fences forces r0 to be 1. No direction admits 00. For MP, an acquire reading flag 1 from its release places the payload store before the payload read, excluding 10. Relaxed MP lacks this synchronization. The observation of the flag can order that flag store before the payload read, but those two accesses use different addresses.

## Discrepancies investigated

* The CAT model tests a cycle between fences through from-read edges. The independent code enumerates fence orders instead. Each initial read requires the reader's fence to come first. A cycle arises exactly when both reads see zero.
* The CAT model omits the explicit observation-prefix term. In these SB programs each load ends its role. In MP the extra edge from flag store to payload read is cross-location and cannot cause a stale read of the same location. This simplification would require fresh justification for other programs.
* The previous adapter checked only the designated target against a record. It could miss an unexpected non-target tuple. It now checks the full state set, register ownership, printed condition and target verdict, and reports every unexpected observed tuple. Tests reject a wrong state set of equal size and a changed predicate with the same verdict.
* Negative controls remove one constraint at a time in temporary CAT copies. Dropping NoStale incorrectly admits MP 10. Dropping FenceOrder incorrectly admits SB 00. Both changes were detected by the live comparison. No modified model was used for the reported predictions.

## Experimental comparison

The audit checked 33 matching historical inline PTX records (30,200,000 instances) and 11 fresh records (2,200,000 instances). No observed tuple fell outside the predicted sets. The fresh runs used the compact layout, two 100,000-instance trials, seeds 2026 and 2027 and batches of 32,768. The audit checked the scoped instruction qualifiers and counts in each emitted PTX entry. It does not prove compiler or SASS equivalence.

Historical cross-block SB contained seven observations of 00 across the tested layouts. The fresh compact cross-block repeat saw none. Historical cross-block release/acquire MP saw 5,267 instances of 11 and none of 10. The fresh run never saw flag 1. Absence of an outcome is not evidence sufficient to exclude it. Unknown labels in the separate general oracle remain conservative. The paired checker is opt-in.

## Archived evidence

The original comparison is preserved locally in reports/ptx-validation with the corresponding records in build/pairs-gpu. Current scripts use separate output directories.
