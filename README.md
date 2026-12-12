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

## Default pretraining cohort

The default pretraining cohort is the **Cancer v2 five-assay 10x pilot**.
It contains **6,737,598** primary human RNA cells with a positive raw library
size and an exact malignant MONDO match. The all-assay source contains
**8,343,543** cells. Both counts refer to the frozen Census `2025-11-08`
source manifests before holdouts and splitting. Cell-type labels do not enter
selection.

Both assay scopes use the same collection assignment and the same 10,000
validation cells drawn from the 10x pilot. The Katana script defaults to
C0-B with up to 512 visible genes per cell on the pilot's 50% training fraction.
It checks the shared split and expression bundle before starting training. Follow the [Cancer v2 cohort and pilot
instructions](cancer_v2/README.md) for the exact paths and commands.

## Archived v0 data selection and pilot

```bash
python prepare.py select data/selection
python prepare.py reactome data/reactome
python prepare.py fetch data/selection data/smoke --max-cells 16 --chunk-size 8 --expression-layer raw
python train.py data/smoke runs/smoke --variant C3 --epochs 1 \
  --fi data/reactome/FIsInGene_04142025_with_annotations.txt
```

Review `data/selection/selection_report.json` and `candidate_datasets.csv` before running `fetch`. Selection reads metadata and records the resolved Census release. Fetch reads the selected RNA coordinates in sparse chunks. Omit `--max-cells` to fetch the configured pilot. The default is up to 50,000 cells. Use a fresh output directory for each preparation command.

Cancer keywords discover dataset IDs from human disease metadata before primary and exact assay filters. All eligible cell populations in each candidate dataset can enter the pilot. Primary observations and the five specified assays are enabled by default. Supply extra manually verified direct Gondal matches with `data.confirmed_gondal_exclusions` as a mapping from Census dataset ID to source evidence. The report lists exact publication-title or DOI matches, ambiguous author-name hits, and metadata fields consulted. A direct publication exclusion alone cannot rule out shared source studies, samples, or donors with a downstream benchmark.

Each pilot uses disjoint datasets by default. Set `data.split_by: collection_id` for collection-level grouping. Unseen validation context categories map to a reserved unknown code. Validation masks use a fixed seed per sparse row. Training masks vary reproducibly by epoch. The fetch provenance records the Census release, source datasets, and the selection report checksum.

## Model and ablations

Reuse the same prepared pilot and seed across C0–C3. Choose the structure with `--variant C0`, `C1`, `C2`, or `C3` and provide a new run directory for each. C0 has only cell–gene edges, C1 adds observed–observed FI, C2 adds bidirectional one-hop expansion under a shared FI relation, and C3 adds one-hop neighbour-to-observed FI under a separate relation. All variants share the same binary, bidirectional cell–gene topology. The FI budget counts unique undirected pairs before their conversion to directed entries. A seeded hash orders pairs when a cell exceeds the budget. The FI file may contain exact stable IDs or unambiguous Census gene symbols. Mapping coverage and the source file hash go into each run record.

Use `--variant C0-B` for random visible-gene sparsification on the C0
cell–gene topology. C0-B removes the reconstruction targets and their incident
edges, then samples up to 512 of the remaining detected genes without
replacement. The decoder receives the removed targets' IDs separately.
Sampling uses the experiment seed and cell ID, changes with the training
epoch, and stays fixed for validation. Unmasked embedding extraction keeps
the same budget. See the [Cancer v2 Katana workflow](cancer_v2/README.md#freeze-splits-and-prepare-the-50-pilot).

`--variant C0-C` uses a learned scorer at the same 512-gene budget. A
32-dimensional projection of each remaining gene's embedding and expression
is mean-pooled per cell and used to contextualize its score. The scorer sees
visible candidates after reconstruction targets are removed. HGT uses the
hard top 512 per cell, with unit weights on the retained gene states. The
mean-pooled summary is used only for scoring.

During backpropagation, a straight-through approximation differentiates
`sigmoid(score - mean_score_for_the_cell)` for retained genes in cells
above the budget. Rejected candidates influence the per-cell mean. This
provides a gradient to the scorer because the discrete ranks have no
gradient. Cells within budget pass all visible genes through. The checkpoint
stores the learned scorer, and frozen clustering uses model key `C0-C` to
apply that same selector to unmasked inputs.

The training objective is per-cell expression reconstruction, with MSE or Huber selected by YAML. The gene-mean reference uses training detections only, with a pooled detected-expression mean for unseen genes. GPU training uses CUDA BF16 autocast where supported and otherwise uses FP32. CPU training uses FP32.

New bundles use the Census `X["normalized"]` layer by default. The graph
builder applies `log1p(10000 * x)` before target removal, visible-gene sampling
and expression masking. The saved bundle records its RNA layer in
`provenance.json`. Existing raw bundles continue to use the original
full-library calculation. Full-cell normalization still couples the visible and
held-out expression values through their shared denominator. The masking
test holds visible features fixed and changes only the stored target to check
for direct target access.

`run.json` records configuration, parameter count, hashes, context vocabularies and provenance. `metrics.json` records MSE, MAE, the gene-mean reference, graph statistics, cell throughput and CUDA peak allocation when available. Use `--resume --epochs <total>` with the original run directory, inputs and configuration to continue from its most recent checkpoint. Training requires masking, while the graph constructor also supports unmasked inference graphs.

### Early stopping and checkpoint selection

Enable early stopping with `--early-stopping` or
`training.early_stopping.enabled: true`. It monitors validation reconstruction
MSE on the fixed validation masks. The defaults are five consecutive validation
checks and a minimum relative MSE decrease of 0.001 (0.1%) to reset patience.
`--early-stop-patience` and `--early-stop-min-relative-improvement` override
these defaults.

`--validation-every-steps` schedules checks by cumulative optimizer updates
across epochs. With the setting omitted, validation runs at each epoch end.
Training also validates at the final update when the epoch or optimizer budget
ends between scheduled checks. `--max-optimizer-steps` caps total updates across
the entire run. `--max-train-steps` is a separate per-epoch cap.

Use `best_checkpoint.pt` for frozen evaluation and `checkpoint.pt` for resuming.
Every new lowest validation MSE saves a best checkpoint, including decreases
smaller than the threshold that resets patience. `training_summary.json`
reports the best MSE, its optimizer step and the stopping reason. When checks
are scheduled by step, `metrics.json` contains one row per training segment,
with `validation: null` at an epoch boundary without a check. Resuming uses the
same validation schedule, patience settings and inputs. The epoch and total
update limits may be raised to continue a run that reached either limit.

## Sources

- [CELLxGENE Census release documentation](https://chanzuckerberg.github.io/cellxgene-census/cellxgene_census_docsite_data_release_info.html)
- [Reactome FI downloads](https://reactome.org/download-data/)
- [Gondal et al. data descriptor](https://www.nature.com/articles/s41597-025-04381-6)
- [Orchestra Research ML Training Recipes](https://github.com/orchestra-research/AI-research-SKILLs)

## Frozen cell-type clustering evaluation

Install the current requirements, then run this from the package directory. Paths in the evaluation YAML are relative to your working directory.

```bash
python -m pip install -r requirements.txt
python cluster_eval.py --config clustering.yaml --output evaluation/c3_and_pca
```

The example evaluates C3 and PCA on the validation rows of the prepared pilot. Set `pca.enabled: false` to evaluate only C3. To compare all four checkpoints and PCA, copy `clustering.yaml` to `clustering_all.yaml` and replace its `models` mapping with the following block. Use your actual checkpoint paths.

```yaml
models:
  C0: {checkpoint: runs/c0/checkpoint.pt}
  C1: {checkpoint: runs/c1/checkpoint.pt, fi: data/reactome/FIsInGene_04142025_with_annotations.txt}
  C2: {checkpoint: runs/c2/checkpoint.pt, fi: data/reactome/FIsInGene_04142025_with_annotations.txt}
  C3: {checkpoint: runs/c3/checkpoint.pt, fi: data/reactome/FIsInGene_04142025_with_annotations.txt}
```

```bash
python cluster_eval.py --config clustering_all.yaml --output evaluation/c0_c3_and_pca
python -m pytest -q
```

A checkpoint uses its own FI and graph settings. Its original training bundle is required to verify the gene order, reconstruct training-only context vocabularies, and identify training datasets. If you are evaluating a separate prepared bundle, point `data` to that bundle and set `training_data` under each checkpoint that used different inputs. With `held_out: true`, a dataset present in any included checkpoint's training split is excluded. This verifies held-out dataset IDs. Distinct dataset IDs can still share studies, donors or source material.

All methods use a common cell manifest. If a detected gene is absent from any checkpoint vocabulary, that cell is excluded from all methods and the reason is logged. An unfamiliar tissue or disease uses the model's reserved unknown context. A fixed random subsample is drawn from the eligible intersection. Cell-type labels are read only for annotation coverage, scores, study reporting and figures. The updated Census preparer retains `cell_type_ontology_term_id` where available. Older bundles may provide only the label string. Scores use the trimmed label string without cross-study ontology harmonization.

The HGT encoder runs with masking and metadata dropout disabled and applies any gene budget recorded in the checkpoint. HGT and PCA use the evaluation bundle's recorded expression layer. The highest-variance genes on the sparse log-normalized scale are selected from the shared vocabulary, including zero entries in the variance calculation. Centered ARPACK PCA uses up to 50 components and records selected gene IDs and effective dimensionality. HGT vectors go directly to the neighbour graph.

Both methods use the same seeded Scanpy neighbourhood and Leiden settings. By default, Scanpy chooses the neighbour backend from the problem size. Use `pynndescent` to request approximate nearest neighbours or `sklearn` to request exact neighbours. The effective neighbour count is capped for small samples and is logged. Leiden uses the igraph backend on the undirected neighbourhood graph. UMAP is calculated from that graph for display. [Scanpy neighbours](https://scanpy.readthedocs.io/en/stable/api/generated/scanpy.pp.neighbors.html) · [Scanpy Leiden](https://scanpy.readthedocs.io/en/stable/api/generated/scanpy.tl.leiden.html)

`embeddings.h5ad` stores aligned embeddings, metadata, UMAP coordinates and assignments for every evaluated method. `metrics.csv` contains global ARI, arithmetic-average NMI and coverage. Scores are blank when fewer than two usable types are present. `metrics_by_study.csv` scores independently clustered studies that meet the configured size and annotation diversity thresholds. `study_macro_average.csv` gives each eligible study equal weight. Global clustering can reflect tissue, disease, assay or dataset composition. ARI/NMI measure agreement with the supplied annotations, and ICI response was not evaluated.

### Verified evaluation run

`evaluation/smoke_c3_pca` contains the CPU run using the existing C3 checkpoint and the same three held-out Census cells for C3 and PCA. The cells come from two dataset IDs and have three distinct labels. Each method produced one Leiden cluster, giving ARI and NMI of 0.0. No dataset met the within-study size threshold. This fixture verifies inference and file generation and is too small to compare representation quality. Scanpy 1.13.0 and igraph 1.0.0 were used. The checkpoint and raw counts are referenced by the run configuration and stored separately in the original workspace.

## Nested CELLxGENE pretraining scales

For Cancer v2, generate the fraction manifests from the
[malignant MONDO cohort](cancer_v2/README.md#freeze-splits-and-prepare-the-50-pilot).
The commands below reproduce the archived v0 pipeline.
Run from the package directory after the original `prepare.py select data/selection`
step. Generate the six ordered manifests using metadata from the pinned release.

```bash
python subsets.py generate data/selection data/subsets --seed 42
python subsets.py fetch data/subsets data/train_1pct --fraction 0.01 --expression-layer raw
python train.py data/train_1pct runs/c0_1pct_smoke --variant C0 --train-fraction 0.01 \
    --subsets data/subsets --epochs 1
```

Generation reuses the exact filtered dataset pool and the original split
groups. It preserves the original pilot's validation cells, even though the
training denominator now includes all eligible cells in the training groups.
The study key comes from the selection (`dataset_id` by default,
`collection_id` when configured before selection). Empty-library training cells
are ineligible for expression reconstruction. Counts are rounded up to whole
cells. One randomly ordered cell per study gets an early slot, then cells are
interleaved by their within-study sampling quantile so larger groups contribute
proportionally. The `soma_joinid` order is seeded and independent of metadata
query order. Each fraction is a prefix of a single ordering. No cell-type labels
are consulted.

The training loader reads the requested manifest and validates its cell IDs,
dataset IDs, split and Census release. In manifest mode, mask and FI tie-break
seeds use `soma_joinid` so they stay stable across cached row layouts. All fractions
use the same tissue and disease context vocabulary from eligible training metadata.
The default `data.train_fraction: null` retains support for earlier pilot bundles.
Use the same training seed for comparable validation masks.

To reuse an earlier sparse bundle, pass `--cache data/pilot` to `subsets.py fetch`.
Repeat `--cache` for additional bundles, including a prior fraction. The fetcher
queries the selected Census RNA layer for cells missing from compatible caches.
A cache can only supply cells for the layer it records. Every prepared fraction includes the shared validation rows. The
manifest-generation step reads metadata only. Fetch and training still use
the existing in-memory sparse bundle format. Provision RAM and storage for the
chosen fraction, especially at the larger scales.

## OncoGraphFM H1 cell–cell encoder

Prepare H1 expression with `--expression-layer raw` to use its visible-count
normalization and preserve compatibility with its raw-count C0 checkpoint.

H1 initializes from a pretrained C0 checkpoint and freezes the per-cell HGT
encoder and gene embeddings. It trains the original expression decoder and a
mean-aggregation PyG GraphSAGE encoder. The decoder receives the sum of the
original HGT embedding and the scaled GraphSAGE output. The supervised signal
remains the per-cell mean MSE on masked expression targets.

Start with a C0 checkpoint from data whose training datasets are disjoint from
the H1 validation datasets. The gene vocabulary and HGT model settings must
match. For the nested 1% pilot, pass the same fraction and subset directory
used to prepare the bundle.

```bash
python train.py data/train_1pct runs/h1_k5 --variant C0 \
  --train-fraction 0.01 --subsets data/subsets \
  --hierarchy-config configs/h1-k5.yaml --c0-checkpoint runs/c0/checkpoint.pt
```

Use `configs/h1-k10.yaml` for ten neighbours or `configs/h1-k5-2l.yaml` for
two GraphSAGE layers. The YAML controls the neighbour count, number of layers,
hidden dimension and residual scale. Without a hierarchy configuration the
same command-line interface runs the existing per-cell model. To resume H1,
reuse the same data and settings with `--resume` and omit `--c0-checkpoint`.
The H1 checkpoint includes the complete model, optimizer state, training
dataset IDs from both stages, and the source checkpoint hash.

### Neighbour retrieval and masked inputs

H1 builds exact cosine kNN in bounded query and reference blocks over an entire
reference population, with directed edges from neighbours into each query.
`within_study` groups by dataset ID by default and can use another prepared
metadata column via `study_column`. `within_split` allows neighbours across
studies in the same split. Both settings keep train, validation and test
populations separate. Self-neighbours are excluded. Small groups have at most
one fewer neighbour than their cell count. A singleton uses the SAGE root
transform and residual. GraphSAGE retrieves the incoming neighbourhood up to
its configured depth for each optimization minibatch. Exact retrieval uses
bounded similarity blocks and still takes quadratic compute in each group.

H1 computes each reference embedding from the same masked input used for its
reconstruction. Encoder expression is normalized over visible counts only.
The existing reconstruction targets keep their original full-library
log-normalization. This makes H1 retrieval and prediction invariant to changing
masked raw counts when the detection pattern is held fixed. Masking status,
gene identity and context remain observable. Fixed reference banks also fix
the H1 training masks for the run. Setting `refresh_knn: true` rebuilds the
training bank with a new mask schedule each epoch. Validation uses a single
fixed mask schedule and a separate validation-only reference bank.
`metrics.json` records reconstruction throughput, reference build time, edge
counts and peak allocated CUDA memory when running on CUDA.

### Frozen clustering inference

Add an H1 entry to the existing clustering YAML `models` mapping.

```yaml
H1:
  checkpoint: runs/h1_k5/checkpoint.pt
  training_data: data/train_1pct
```

The evaluator disables expression masking and builds a separate kNN graph for
each evaluation split, restricted by study if configured. This is transductive
inference from the supplied evaluation cohort and does not consult cell-type
labels or training reference embeddings. Changing the evaluation cohort can
change its refined embeddings. The H5AD stores the original embeddings in
`X_H1_hgt` and the refined embeddings used for clustering in `X_H1`. The
held-out check uses training dataset IDs from both C0 and H1.
