# Explaining the project

## Thirty seconds

I built a bounded CUDA atomic compiler checker. It compiles role bodies, follows PTX operands to their observed registers and asks whether the resulting model permits an observation absent from the source model. I also ran the programs with a separate GPU harness. Synthetic weakenings exposed stale reads. No real compiler defect was established.

## Two minutes

Consider message passing. The producer releases a flag after writing data. The consumer acquires the flag and then loads data. Seeing the flag with old data would contradict publication. A zero count in a GPU experiment says little if the consumer never read the new flag. I separated two questions. What can the compiled event sequence permit under explicit rules, and what did a particular launch actually sample?

A validated typed program feeds two paths. A generator produces a concurrent CUDA kernel with bounded batches and a separate collector. An analysis path compiles role probes, checks parameter identity and output slots, and preserves each actual target fence. The solver assigns read sources, closes synchronization with program order and enumerates register tuples. A target-only tuple carries an example execution and source exclusion evidence. A reducer removes work while retaining the projected failure. Replay checks constraints and graph edges.

The evaluation showed why negative results matter. Random proposals covered more sampled features than the feedback policy, and both hardware policies saw the same number of outcomes. I would evaluate future feedback on independently selected defect classes before claiming an improvement.

## Walkthrough and design questions

- **What exactly is checked?** The target set projected by observation register is included in the bounded source set. A constant store and a distinct initialization make each read source identifiable. Multiple writes would require explicit coherence choices and version tracking.
- **Why inspect outputs?** A mistaken address or swapped result can preserve an opcode histogram. Follow parameter identity and store offsets, rejecting unsupported lowering patterns.
- **Why can SB see two zeros?** Independent relaxed locations need no synchronizing reads. Two ordered SC fences constrain the stale reads in opposite directions. A release alone cannot ensure observation.
- **What did the review catch?** Earlier regression missed impossible values, an alert could return a successful exit code and a forged collector mode could survive ingestion. During development unstable solver serialization and weak witness validation also required fixes.
- **How do you measure cost?** Trial time includes copies, launch, synchronization and collection. The modeled Pareto comparison uses an operation count proxy. Neither is a hardware latency measurement.
- **How would this scale?** Partition canonical hashes across workers with isolated caches, transfer immutable verified bundles and schedule a separate GPU queue. Avoid sharing the local SQLite writer across machines. Enforce timeouts, result schema checks and explicit incompleteness.
- **How would you investigate a candidate?** Verify lifetime and scope, replay constraints, compare another model, inspect the full concurrent SASS and reproduce on a clean independent compiler and device. Treat changes in frequency as sampling evidence.

## Resume bullets

- Implemented a bounded CUDA-to-PTX verification workflow using Z3 and replayable evidence. Checked 40 supported catalog configurations and detected ten deliberate synchronization weakenings.
- Generated and persisted 10,000 distinct validated programs and tested eight selected generated programs over 800,000 CUDA instances on an RTX 2050.
- Compared fixed and adaptive scheduling under matched budgets and documented a negative result across three seeds.
