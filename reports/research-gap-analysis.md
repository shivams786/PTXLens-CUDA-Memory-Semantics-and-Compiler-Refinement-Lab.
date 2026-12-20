# Research gap analysis

## Scope and method

This is a targeted comparison of public papers, artifact repositories and NVIDIA specifications. Searches covered GPU weak memory litmus generation, PTX formal models, cross-device testing and mutation testing. Selection favored work with a directly comparable method or public artifact. This review cannot establish priority. No novelty claim is supported.

| Prior work | Overlap with this lab | Consequence for evaluation |
|---|---|---|
| Alglave et al., [GPU Concurrency, ASPLOS 2015](https://www.doc.ic.ac.uk/~afd/homepages/papers/pdfs/2015/ASPLOS.pdf) | Generated small concurrent GPU programs, measured weak behavior and compared programming assumptions with hardware. | A configurable litmus runner and observation of weak behavior have clear precedent. The older devices and software provide historical context, not an RTX 2050 baseline. |
| Lustig, Sahasrabuddhe and Giroux, [ASPLOS 2019](https://research.nvidia.com/publication/2019-04_formal-analysis-nvidia-ptx-memory-consistency-model) and [NVlabs/ptxmemorymodel](https://github.com/NVlabs/ptxmemorymodel) | Formalized PTX and studied scoped source mappings. | This is a stronger precedent for architectural modeling. The lab's own CAT and Python programs share assumptions and have no demonstrated refinement to that work. Establish version correspondence before differential testing. |
| Levine et al., [MC Mutants, ASPLOS 2023](https://reeselevine.github.io/assets/pdf/mc_mutants.pdf) and [litmus generator](https://github.com/reeselevine/litmus-generator) | Evaluated weak-memory test sensitivity with mutations and stress. | Removing selected CAT relations tests the checker. It gives no estimate of GPU bug detection power. Introduce controlled, valid kernel mutations and measure the fraction detected on held-out workloads. |
| Levine et al., [GPUHarbor, ISSTA 2023](https://arquinn.github.io/assets/pdf/Levine-issta23.pdf), [artifact](https://github.com/ucsc-chpl/gpuharbor-artifact) and [WebGPU test site](https://gpuharbor.ucsc.edu/webgpu-mem-testing/) | Litmus tests, tuning and testing across a broad hardware population. | Device diversity and tuning already exist in the literature. CUDA and PTX measurements cannot be directly pooled with WebGPU observations. |
| [Herdtools7](https://github.com/herd/herdtools7) and [NVIDIA PTX ISA 9.3](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model) | Established execution enumeration infrastructure and normative axioms. | Using the Herd C frontend for events does not make the CAT file a vendor model. Compare complete state sets under fixed inputs and explicitly track differences in instruction sets. |

## What this artifact contributes in practice

A compact teaching and replication workflow ties a constrained YAML program to two generated sources, executable disassembly, trial histograms and a bounded PTX state comparison. That combination can help investigate harness bias. The strongest evidence is the ability to compare matched variants and expose missing publication opportunities, including when every run finishes successfully.

## Research questions still open here

1. **Sensitivity to dispatch and location spacing.** Randomize and interleave matched branched and uniform kernels with fixed row stride. Cross the distance factor with placement. Include nonzero initial values and paired SC controls. Predeclare a fixed launch budget and reserve devices and driver versions for replication. Count target hits per independently scheduled process and record successful flag observations in MP.
2. **Model independence.** Have a separate reviewer translate a version-matched subset into an independently maintained model. Compare all states and minimize disagreements. Prioritize failed CAS, repeated same-address release and acquire patterns, reductions followed by fences, mixed scope inclusivity and multi-hop observations. Keep unsupported patterns out of the reviewed set until resolved.
3. **Measurement sensitivity.** Compare matched trials with SM sampling enabled and disabled. Measure outcome changes with collector choice randomized between processes. Capture clocks, load, compiler, executable identity and device identity in a private replicate manifest. Assess clustering at process and session level before fitting intervals.
4. **Tool diagnostics.** Repeat the one-word Racecheck reproducer across compiler, GPU and tool versions. Preserve the ordered and intentionally weak controls. An upstream explanation or a validated change in tool behavior would be stronger evidence than suppressing the warning.

These are gaps in the evidence supplied by this repository. Establishing gaps in the wider literature would require a systematic review and a comparison against current independent implementations.
