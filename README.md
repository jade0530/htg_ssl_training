# Fixed Molecular Neighbourhood HGT SSL v0.3

This baseline learns a representation for each human single cell by reconstructing masked, detected-gene expression. It uses independent PyG heterogeneous graphs and two standard HGTConv layers by default. The model reads gene identity, masked log-normalized expression, observation status, and tissue and disease context. Its decoder reads the final cell embedding and target gene identity.

## Setup

Run these commands from this directory with Python 3.11 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

## Data selection and pilot

```bash
python prepare.py select data/selection
python prepare.py reactome data/reactome
python prepare.py fetch data/selection data/smoke --max-cells 16 --chunk-size 8
python train.py data/smoke runs/smoke --variant C3 --epochs 1 \
  --fi data/reactome/FIsInGene_04142025_with_annotations.txt
```

Review `data/selection/selection_report.json` and `candidate_datasets.csv` before running `fetch`. Selection reads metadata and records the resolved Census release. Fetch reads only the selected raw RNA coordinates, in sparse chunks. Omit `--max-cells` to fetch the configured pilot. The default is up to 50,000 cells. Use a fresh output directory for each preparation command.

Cancer keywords discover dataset IDs from human disease metadata before primary and exact assay filters. All eligible cell populations in each candidate dataset can enter the pilot. Primary observations and the five specified assays are enabled by default. Supply extra manually verified direct Gondal matches with `data.confirmed_gondal_exclusions` as a mapping from Census dataset ID to source evidence. The report lists exact publication-title or DOI matches, ambiguous author-name hits, and metadata fields consulted. A direct publication exclusion alone cannot rule out shared source studies, samples, or donors with a downstream benchmark.

Each pilot uses disjoint datasets by default. Set `data.split_by: collection_id` for collection-level grouping. Unseen validation context categories map to a reserved unknown code. Validation masks use a fixed seed per sparse row. Training masks vary reproducibly by epoch. The fetch provenance records the Census release, source datasets, and the selection report checksum.

## Model and ablations

Reuse the same prepared pilot and seed across C0–C3. Choose the structure with `--variant C0`, `C1`, `C2`, or `C3` and provide a new run directory for each. C0 has only cell–gene edges, C1 adds observed–observed FI, C2 adds bidirectional one-hop expansion under a shared FI relation, and C3 adds one-hop neighbour-to-observed FI under a separate relation. All variants share the same binary, bidirectional cell–gene topology. The FI budget counts unique undirected pairs before their conversion to directed entries. A seeded hash orders pairs when a cell exceeds the budget. The FI file may contain exact stable IDs or unambiguous Census gene symbols. Mapping coverage and the source file hash go into each run record.

The only training objective is per-cell masked reconstruction, with MSE or Huber selected by YAML. The gene-mean reference uses training detections only, with a pooled detected-expression mean for unseen genes. GPU training uses CUDA BF16 autocast where supported and otherwise uses FP32. CPU training uses FP32.

The normalization denominator is calculated from the full raw library before masking. The encoder receives neither raw library size nor reconstruction targets. A change to raw counts can still indirectly alter visible normalized values through their shared denominator. Inverting the log transform reveals that the visible and masked normalized abundances sum to 10,000. With one masked gene, this determines its target from the visible features alone. With several masked genes, it constrains their sum. The masking test holds visible normalized features fixed and changes only the separate target to check for direct target access.

`run.json` records configuration, parameter count, hashes, context vocabularies and provenance. `metrics.json` records MSE, MAE, the gene-mean reference, graph statistics, cell throughput and CUDA peak allocation when available. Use `--resume --epochs <total>` with the original run directory, inputs and configuration to continue from its most recent checkpoint. Training requires masking, while the graph constructor also supports unmasked inference graphs.

## Sources

- [CELLxGENE Census release documentation](https://chanzuckerberg.github.io/cellxgene-census/cellxgene_census_docsite_data_release_info.html)
- [Reactome FI downloads](https://reactome.org/download-data/)
- [Gondal et al. data descriptor](https://www.nature.com/articles/s41597-025-04381-6)
- [Orchestra Research ML Training Recipes](https://github.com/orchestra-research/AI-research-SKILLs)
