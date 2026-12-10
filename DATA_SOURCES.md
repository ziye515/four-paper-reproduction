# Dataset sources and input requirements

The repository stores source URLs and checksums in `data/*.provenance.json`. Original trace archives remain with their providers. Follow provider terms and access requirements when obtaining them.

| Dataset | Provider/source | Local preparation |
|---|---|---|
| MSR Storage | Microsoft Research trace collection. URL is defined in `src/fetch_msr_volume.py`. | `python src/fetch_msr_volume.py <volume> ../data/msr/<volume>.csv.gz` |
| SPC Financial1 and WebSearch1 | UMass trace repository at `https://skulddata.cs.umass.edu/traces/storage/`. | Download the original `.spc.bz2` files to `../data/spc/`. `src/spc_data.py` can also save a deterministic 60,000-row prefix for prefix experiments. |
| Systor 2017 | Official SYSTOR archive mirrored at the URL in `src/fetch_systor.py`. | `python src/fetch_systor.py data/systor-official-single-file.csv.gz --min-rows 1000000 --max-mib 32` selects the first LUN0 member meeting the requested row count and records the member name and hash. |
| K5Cloud | SNIA/IOTTA, trace 26669, subject to provider access and license. | Obtain an authorized archive and license material, then use `src/fetch_k5cloud.py` and `src/prepare_k5cloud.py`. |
| Tencent CBS substitute workloads 10029 and 10039 | Public LCS v2 mirror. [Verified source metadata](data/tencent-lcs.provenance.json). | Run [the Tencent preparation commands](REPRODUCTION.md#tencent-substitute-workloads) to rebuild the first seven days of 4 KiB records. |
| Baleen | CMU PDL Baleen dataset, source URL in `diffgen_upstream/scripts/prepare_data.py`. | Download the exact prefix selected by that script and check the emitted provenance manifest. |
| RocksDB | Zenodo SSD trace sample, source URL in `diffgen_upstream/scripts/prepare_data.py`. | Use the upstream DiffGen data-preparation phase. It records the source prefix and field mapping. |

[Source checksums](data/source-data.provenance.json) and the [Tencent probe](data/tencent-lcs.provenance.json) record the archived input fingerprints.

## Outputs included

The evidence archive retains evaluation JSON, CSV result tables, and selected generated traces. The [weight release](WEIGHTS.md) contains the final model state and inference metadata.
