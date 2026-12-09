# Dataset sources and input requirements

The repository stores source URLs and checksums in `data/*.provenance.json`. Original trace archives remain with their providers. Follow provider terms and access requirements when obtaining them.

| Dataset | Provider/source | Local preparation |
|---|---|---|
| MSR Storage | Microsoft Research trace collection. URL is defined in `src/fetch_msr_volume.py`. | `python src/fetch_msr_volume.py <volume> ../data/msr/<volume>.csv.gz` |
| SPC Financial1 and WebSearch1 | UMass trace repository at `https://skulddata.cs.umass.edu/traces/storage/`. | Download the original `.spc.bz2` files to `../data/spc/`. `src/spc_data.py` can also save a deterministic 60,000-row prefix for prefix experiments. |
| Systor 2017 | Official SYSTOR archive mirrored at the URL in `src/fetch_systor.py`. | `python src/fetch_systor.py data/systor-official-single-file.csv.gz --min-rows 1000000 --max-mib 32` selects the first LUN0 member meeting the requested row count and records the member name and hash. |
| K5Cloud | SNIA/IOTTA, trace 26669, subject to provider access and license. | Obtain an authorized archive and license material, then use `src/fetch_k5cloud.py` and `src/prepare_k5cloud.py`. |
| Tencent CBS substitute workloads 10029 and 10039 | Public Tencent cache trace material, summarized in `evidence/ppgan-tencent-source.json` and `evidence/reproduction-audit-current.json`. These are substitutes, not the paper's original TC1/TC2 volumes. | The archived PPGAN measurements are available, but the release omits the required volume probe and complete input-conversion provenance. `src/prepare_tencent_lcs.py` expects a per-volume LCS v2 probe JSON that is not included, so that script does not currently provide a runnable recipe for the archived 10029/10039 inputs. |
| Baleen | CMU PDL Baleen dataset, source URL in `diffgen_upstream/scripts/prepare_data.py`. | Download the exact prefix selected by that script and check the emitted provenance manifest. |
| RocksDB | Zenodo SSD trace sample, source URL in `diffgen_upstream/scripts/prepare_data.py`. | Use the upstream DiffGen data-preparation phase. It records the source prefix and field mapping. |

For source files used by the stored results, `data/source-data.provenance.json` records byte counts and SHA-256 values where that provenance was available. Tencent input hashes and record counts are summarized in `evidence/reproduction-audit-current.json`, but without the source probe and conversion record they are insufficient to reconstruct those inputs. A mismatch may change the result.

## Outputs included

The evidence archive retains evaluation JSON, CSV comparison tables, generated trace CSVs, run logs, and diagnostic plots from the released experiment package. The final LLGAN campaign contributes its compact JSON and log records. Raw source traces, full model checkpoints, and intermediate tensor caches are excluded. `PUBLICATION_MANIFEST.json` lists every published file and its checksum.
