# DiffGen independent reproduction protocol

Target: Liu et al., DiffGen: Optimizing I/O Trace Generation with Differentiated Modeling Techniques, ICA3PP 2025, LNCS 16385 (2026), pp. 447–466. DOI: 10.1007/978-981-95-8414-7_25. The supplied PDF is authoritative. This project is an independent implementation, not an author artifact.

The 2026-10-29 source/input alignment audit is in `docs/data-alignment-audit.md`
and `results/data-alignment-audit.json`. All 30,000 frozen rows match their declared
mapping. This is not evidence of exact author-input equivalence. The official
RocksDB sample checksum matches, but its 10k rows contain only 1,694 D events and
1,528 addressless U events currently mapped to zero ID/Size. Baleen uses a specific
0.1% spatial sample; SYSTOR uses the first CSV member in the streamed archive.
Author subtrace selection and event preprocessing remain unresolved.

## Settings explicitly specified in the paper

| Item | Setting | Paper location |
|---|---|---|
| Input/output length | First 10,000 real records; generate 10,000 | 3.1, p.456 |
| Comparison fields | Timestamp, ID, Size | 3.1, pp.456–457 |
| Numerical preprocessing | Per-field Z-score | 2.1, p.450 |
| Classification | RF, 32 standard SciPy distributions; 70/30 split | 2.2, p.451 |
| Feature families | mean, variance, skewness, kurtosis, quantiles, MAD, histogram, entropy, Fourier components | 2.2, p.451 |
| Routing thresholds | maximum distribution probability > 0.90; otherwise unique ratio < 0.01 = categorical | 2.2, pp.451–452 |
| Statistical generator | MLE fit then sample the identified distribution | 2.3, p.452 |
| Categorical generator | maximum of Sturges/FD bins, empirical within-bin values, first-order Markov transitions | 2.3, pp.452–454 |
| Continuous model | Transformer encoder, 3 layers, dimension 256, 4 heads, feedforward 256 | Table 2, pp.455–456 |
| Training | MSE, Adam, 6 epochs | 2.3 and Table 2 |
| Rolling generation | 200 input points, 10 output points per forward pass | Table 2 |
| Baselines | TraceRAR, TRAGEN, JEDI, Transformer, LSTM, RNN | 3.1 |
| Fidelity | MSE, MMD, ED, MAE | 3 |
| Utility | CacheSim; FIFO/LRU/LFU/2Q/LIRS/TinyLFU; HR and average latency | 3 |
| Length sweep | 5k, 10k, 15k, 20k, 25k | Fig.8 |
| CPU reference hardware | Xeon E-2224, 8GB RAM, Samsung 870 EVO SSD + WD HDD | 3.1 |
| GPU speed example | RTX 3090 | p.462 |

## Choices required because the paper does not specify them

These choices are not evidence of the authors' exact implementation. Never tune them against the reported paper metrics and call the result an exact reproduction.

- Source subtrace identifiers, trace file versions and field-to-ID mapping are absent. Use the official source prefixes and document each mapping/hash in `data/processed/*.manifest.json`. Baleen: Region1 0.1% sample, first 10k in file order. RocksDB: official `ssdtrace-sample`, retaining all 10k events; addressless events have ID=0/Size=0. This includes non-dispatch blktrace events. A dispatch-only alternative would be a distinct protocol, never silently substituted.
- The 32 distribution names and their parameter sampling ranges are absent. `configs/paper.json` and `classifier.draw_distribution` list all names/ranges. Use 200 arrays per distribution (6,400 cases), length 2,048. Stratified frozen 70/30 split; no real fields in classifier training.
- Feature dimensions are absent. Use 77 features across the nine specified families: 4 moments, 21 quantiles, MAD, 32 histogram bins + 2 tail bins, entropy and 16 spectral energies. Standardization is applied before feature extraction.
- RF hyperparameters are absent. Use 300 trees, seed 2026, four CPU workers. Noise amplitude is absent: test-only zero-mean uniform/exponential noise with standard deviation 0.1 times the clean sample's standard deviation.
- Adam learning rate/batch size/dropout/training stride are absent. Use 1e-3 / 64 / 0.1 / 1. No weight decay, LR schedule, early stopping or mixed precision. Each full 10k field has 9,791 windows and 153 batches/epoch, six epochs = 58,746 window presentations and 918 optimizer updates.
- Transformer exact projection/positional encoding/output head are absent. Use scalar→256 linear embedding, sinusoidal positional encoding, standard encoder blocks and a final-position linear 256→10 head. The attention input contains only past values, no targets.
- Baseline neural architectures are absent. Use the same layers/hidden size/window/horizon/epochs/optimizer as Transformer, swapping encoder for an LSTM or vanilla tanh RNN. Baseline dimensions are declared choices rather than claimed author settings.
- Rolling seed position and post-processing details are absent. Seed from the first 200 input values; none of those seed values is included in the 10k output. Feed only model outputs back into later context. Save raw outputs, then round ID/Size to nonnegative integers and clamp Timestamp >=0. Do not sort timestamps or snap predicted IDs to original IDs.
- The paper does not define whether pointwise metrics compare sorted data or ordered arrays, whether generated data is separately standardized, or MMD kernel/bandwidth/estimator. Report ordered MSE/MAE/L2 ED using **reference-only** Z-score statistics; also retain raw-unit errors and sorted MSE separately. Report unbiased linear-time RBF MMD² (bandwidth 1, fixed seed) and sqrt(max(0, MMD²)). Do not equate it with unspecified paper MMD without this caveat. For N=10k this needs 20,000 kernel evaluations per field and O(N) memory, not an N×N matrix.
- Cache block size, cache capacities, warmup, I/O mapping, device setup and exact latency protocol are absent. A header adapter uses the actual unmodified CacheSim policies for **logical object** hit-rate curves. It does not measure SSD/HDD access latency or substitute policy CPU time for access latency. Full physical replay remains a separate requirement.
- Runs on the RTX 5060 Laptop GPU and WSL2 cannot directly validate the paper's Xeon/RTX3090 wall-clock percentages. Save hardware/software evidence and synchronized timing of this implementation.

## Classification is not forced to match the paper

The paper says Baleen Timestamp→Transformer, ID→histogram and Size→Lévy. Our chosen official prefix has 2,079 distinct block IDs / 10,000 rows (20.79%), so the stated 1% rule would not route that ID field to a histogram unless statistical routing takes precedence. Record what the algorithm actually predicts. Do not change thresholds, ID definitions or trace prefixes just to reproduce this narrative.

## Process safety and recovery

- Diagnostics and per-field jobs run in separate process groups with a 120-second hard timeout. On timeout send TERM, then KILL, then verify the group has no survivors (including children reparented to PID 1).
- Installation and data retrieval are separate from correctness checks. Bootstrap uses an isolated `env` and never changes the existing `d2l` environment.
- Ten deterministic correctness tests and one GPU forward/backward check precede training. No fuzz or exhaustive campaign.
- A supervisor records each live PID and terminal return code. A JSON status file alone is not a liveness proof: check `/proc/PID/cmdline` or `ps`.
- Store model, optimizer, RNG state, losses and elapsed training time after every epoch. Resume unfinished fields from those checkpoints; never restart a job based only on an SSH observation timeout.
- Keep private IP-bound SNIA scripts/cookies under remote `private/` or outside the project. No personal downloader information or authentication cookies in experiment results.

## Completion evidence still required

1. Three actual 10k prefixes, raw/mapping/hash manifests.
2. Verified GPU environment and checks.
3. RF classifier corpus, split, five-classifier clean/noisy evaluation, saved RF.
4. Full six-epoch DiffGen/neural baseline checkpoints and 10k generated records for all three datasets.
5. Authentic TraceRAR/TRAGEN/JEDI runs on the same traces; preserve failures and resource requirements rather than replacing them with lookalikes. The public TRAGEN/JEDI code currently hardcodes 70M/20M pre-sampled objects; JEDI also hardcodes 10M mixing steps. Inspect before execution.
6. Fidelity/timing tables, original-policy HR curves, and physical replay/average-latency evidence (or an explicitly unresolved hardware requirement).
7. Parameter/length/routing sensitivity results corresponding to Table 2 and Figs.8–10.
8. Comparison with paper values, separating supported matches, discrepancies and unresolved protocol choices. A passing smoke test does not satisfy these requirements.

## Original JEDI clock and resource record

The Baleen descriptor rate is about 0.211 requests/s. JEDI's supported output-rate argument is truncated to an integer in timestamp assignment, which would cause modulo zero at that rate. The staged run requests rate 1 in the generator clock, subtracts the first generated timestamp, and converts the clock back to seconds using `1 / descriptor_rate`. The one-class footprint/popularity mixture keeps the original descriptor rate and models. A three-record probe and the exact conversion are retained in `generation-readiness.json`; no source file is patched for this conversion.

The user explicitly approved one 20-million-object, 10-million-mixing-step Baleen JEDI attempt, at most 6 GiB address space and 60 minutes wall time. An external counting wrapper calls the original samplers without changing their draws, and rejects an additional object-pool refill. The completed original CSV, converted NumPy arrays, source hashes, sampler counts and terminal supervisor status are independently checked. This authorization does not apply to additional datasets or repeated terminal attempts.

## Completed follow-up length runs

All seven methods now have the five length outputs, or 105 method/length/field results.
After the user's explicit 2026-10-29 continuation of the presented resource plan, one
isolated 25k attempt per method completed: TRAGEN drew 70M objects (55.453014 generation
seconds); JEDI drew 20M objects and performed the original 10M mixing steps (165.507818
generation seconds). Both exited 0 within their respective 6 GiB / 30-minute and
6 GiB / 60-minute budgets. Evidence is in `evidence/length-resource-authorization.json`,
the two `logs/length-large-*-status.json` files and upstream generation-result records.
The original 10k artifacts are preserved. The 15k/20k results are prefixes of these new
25k outputs and have no independent timing. Existing 5k/10k reused prefixes likewise
have no invented independent timing. The later task-wide human authorization
is recorded separately in `evidence/task-resource-authorization.json`.

`baseline_readiness.py` independently counts the frozen 10k inputs using the same KB
conversion and first-seen-object rule as the upstream adapters. Baleen crosses the 10GB
warmup at record 7,930, leaving 2,070 descriptor records. RocksDB and SYSTOR contain only
0.197895GB and 0.381489GB of first-seen objects respectively and cannot complete the
unmodified modelers' warmup. SYSTOR also has 2,680 backwards timestamp steps. These are
input/protocol limitations; changing warmup, sorting or selecting a new prefix would be
a distinct experiment requiring an explicit protocol record.

## Full available-method cache grid

The primary read-only object protocol has 600 available method/policy/capacity
configurations. All 600 finished and passed per-request audits, for 6,000,000 measured
requests plus their logical-reference checks.
The plan is saved in `results/physical/full-plan.json`; it limits each configuration
to 120 seconds and the campaign to four hours with verified-case resume.
The user's explicit task-wide approval covers the large experiments; the exact
message and limits are saved in `evidence/task-resource-authorization.json` and
`evidence/full-cache-resource-authorization.json`. Completing this grid does not
identify the USB medium as an HDD or establish the author's Size/read-write protocol.

## Scale-adapted coordinate comparison

`configs/scale-adapted-plan.json` preregisters one data-derived size/time-unit rule
for both original modelers on all three frozen datasets. All six VM runs completed
with unchanged upstream Python sources and original 70M/20M pools. The rule changes
effective warmup, stack-distance bins and modeler capacities, so this is a declared
additional protocol, not an import-only fix or recovered author setting. Its 18 new
fields plus 45 shared fields form a 63-field matrix, independently audited against
raw generator output, descriptor counts and recalculated metrics. Default failures
remain intact. See `docs/scale-adapted-protocol.md`.

The corresponding object grid has 720 configurations: 540 common cases are reused
by exact source/binary hash, and 180 cases from the new baseline outputs are measured
separately. `results/physical/scale-adapted/full-audit.json` is authoritative for
verified coverage, rather than a planned or running task count.

## Size-aware native file replay

`scripts/size_replay.py` uses the original CacheSim `Sl::readItem` and policy headers
to record 4 KiB block operations for each Size range, then executes those operations
with native Windows file handles. The two payload roots are the inventoried SSD C:
and external USB F:. Every handle is queried for `FILE_NO_INTERMEDIATE_BUFFERING`;
the independent native API preflight is in `evidence/native-storage-probe.json`.
This does not retroactively make the WSL object-grid measurements native tests.

IDs select disjoint object extents, sized to the largest Size observed for that ID;
each request covers ceil(Size/4096) blocks from its extent start. Size=0 is a metadata
row with no payload I/O and recorded zero service time, not an artificial 4 KiB read.
Request order is preserved, operations are read-only and timestamps are not paced.
Adjacent physical ranges can be coalesced only within a request while preserving
the recorded CacheSim hit-first/miss-second order and cache-slot contents. Every
read block has its address signature checked; byte counts and hits must match the
uncoalesced original policy operations. Offline policy recording time is recorded
separately and is not added to host service-time observations.

The first native campaign comprises all eight traces per dataset, six policies and
one 6% reference-block capacity, or 144 configurations. The exact block/byte budget
is in `results/physical/size-aware/core-plan.json`. Twelve fixed native fixtures
must pass before any main case; the revised bounds allow three hours per configuration, 90 minutes per native
replay action and twelve hours per resumable batch. The original LFU action reached
its 1700-second deadline before completing all rows; partial data and the failed
attempt are preserved. The extension changes only the accepted time-budget bound,
with an exact source-byte equivalence check before reusing completed cases.
Only uniquely named, marked ordinary files are written. These explicit mapping,
operation, timing and hardware choices are not asserted to match unpublished author
choices, and the USB disk is still not identified as confirmed rotating media.

## Reports and delivery scope

`docs/claim-assessment.md` records supported claims, numerical discrepancies and
unresolved conditions. Eight quantitative figure groups have editable SVG/PDF,
PNG previews, source CSV and hashed manifests; their visual review is documented
in `docs/figure-qa.md`. Source/results archives carry a per-file SHA-256 manifest
and actual output-array coverage. They exclude environments, credentials, large
model checkpoints and per-request latency logs, which remain on the VM.
Archive verification establishes integrity of included files, not full scientific
completion. `target_complete` remains false.
