# CELLxGENE Cancer v2

Cancer v2 defaults to the five-assay 10x pilot for pretraining. Both
assay scopes use the same cell-level malignant MONDO screen. It queries human RNA observation metadata from Census
`2025-11-08`, requires `is_primary_data == True` and `raw_sum > 0`, and keeps an
observation when at least one exact ID in its original
`disease_ontology_term_id` matches the pinned malignant whitelist. Composite
annotations are split on `||`. A composite with a malignant ID qualifies.
Normal-only (`PATO:0000461`), benign-only and generic neoplasm-only annotations
without a malignant match are excluded. Immune, stromal and other cell types
with qualifying disease annotations are retained. The screen uses no cell-type
labels or manual donor or specimen adjudication.

| Source cohort before splitting | Cells | Datasets |
| --- | ---: | ---: |
| All human RNA assays | 8,343,543 | 57 |
| Original five 10x pilot assays | 6,737,598 | 46 |

The pilot is the exact subset matching `10x 3' v2`, `10x 3' v3`, `10x 5' v1`,
`10x 5' v2` and `10x 3' v1`. Both manifests include the
`is_10x` family flag and the `is_pilot_10x_assay` flag. The all-assay manifest
also keeps other 10x and non-10x assays. These are disease metadata counts.
They include qualifying incidental cancer annotations in mixed studies.
Known reserved ICI datasets are flagged in the source inventory and withheld
before splitting.

## Reproduce the source manifests

Run from the repository root with fresh output directories. The commands use
Census metadata only.

```bash
mkdir -p data/cancer_v2/sources
curl -fL https://github.com/monarch-initiative/mondo/releases/download/v2026-10-06/mondo.obo \
  -o data/cancer_v2/sources/mondo.obo
curl -fL https://evs.nci.nih.gov/ftp1/NCI_Thesaurus/Thesaurus_26.10d.FLAT.zip \
  -o data/cancer_v2/sources/ncit.flat.zip

python prepare.py cancer-v2 ontology data/cancer_v2/sources/mondo.obo \
  data/cancer_v2/sources/ncit.flat.zip data/cancer_v2/ontology

python prepare.py cancer-v2 assay-audit \
  data/cancer_v2/ontology/cancer_ontology_whitelist.tsv \
  data/cancer_v2/sources/mondo.obo data/cancer_v2/assay_audit

python prepare.py cancer-v2 build data/cancer_v2/ontology/cancer_ontology_whitelist.tsv \
  data/cancer_v2/assay_audit data/cancer_v2/malignant_screen
```

The whitelist uses human malignant MONDO ancestry and equivalent malignant
concepts in NCIt 26.10d. The sources are checked against pinned SHA-256
checksums. The audit also reports MONDO's broader cancer or benign tumor
branch rooted at `MONDO:0045024`. That branch is for reporting. The builder
checks live counts against the audit by dataset, original disease annotation
and assay. [MONDO's broad count query](https://github.com/monarch-initiative/mondo/blob/v2026-10-06/src/sparql/reports/COUNT-human-cancer-diseases.sparql) · [NCIt format](https://evs.nci.nih.gov/thesaurus-downloads)

The build writes these files under both `all_assays/` and `pilot_10x/`.

| File | Contents |
| --- | --- |
| `eligible_cells.parquet` | One row per selected `soma_joinid` with dataset, collection, donor and tissue fields, original disease annotations, matched IDs, assay flags and known ICI reserve status |
| `included_datasets.csv` | Dataset IDs and titles, collection IDs and names, citation, DOI, included cell counts and reserved ICI status |
| `included_samples.tsv` | Cell counts by dataset, collection, reported donor, tissue and specimen ID when supplied, with an identifier granularity field |
| `provenance.json` | Census release, ontology versions, source and manifest checksums, eligibility rule, coverage and known ICI reserve totals |

Census has no specimen ID column in this release. The included-samples
inventory groups cells by their reported donor and tissue within each dataset.
A donor can contribute several specimens to the same tissue group. To record
verified specimen identifiers, pass `--sample-metadata` to `build` with CSV
columns `soma_joinid,dataset_id,sample_id,evidence`.

## Freeze splits and prepare the 50% pilot

Run the splitter once against the parent directory containing both frozen
assay scopes.

```bash
python subsets.py cancer-v2 split data/cancer_v2/malignant_screen \
  data/cancer_v2/shared_split --identity-crosswalk cancer_v2/identity_crosswalk.tsv
```

The splitter verifies both source checksums and the exact five-assay
projection, withholds known reserved ICI datasets or collections, and records
their cell counts in each scope's `reserved_ici_exclusions.csv`. It assigns
whole collections across both scopes and keeps collections with confirmed
patient or specimen links together. The 22-patient Yu neuroblastoma collection
is reserved for testing. [Yu et al. test-cohort source](https://www.nature.com/articles/s41588-025-02158-6)

Validation collections are selected from groups represented in the 10x pilot
using seed 42. Collections available only in the all-assay cohort can enter
training unless linked to a held-out collection. The splitter allocates 10,000
pilot cells across the held-out validation collections and writes the same
`validation.csv` to both scopes. Any additional cells in those collections
stay out of training. Both scopes record the same collection assignment and
use all six nested training fractions. Fractions are percentages of each
eligible training pool after holdouts, with training-only tissue and disease
vocabularies and unknown context index 0.

| Assay scope | Source cells | Known ICI cells withheld | Training pool | 50% training cells |
| --- | ---: | ---: | ---: | ---: |
| Five-assay 10x pilot | 6,737,598 | 35,524 | 5,937,701 | 2,968,851 |
| All human RNA assays | 8,343,543 | 343,316 | 7,231,997 | 3,615,999 |

The checked-in ICI exclusion inventory contains the confirmed Gondal cohort.
Cross-collection overlap checks cover the identities supplied in the crosswalk.
The complete downstream ICI roster and cross-collection specimen links
require additional source metadata. See `patient_overlap_checks.json`.

For Katana training, stage the reviewed Wu donor exclusion manifests under
`data/cancer_v2/shared_split_wu_holdout/pilot_10x/`. This revision retains the
original 10,000 validation cells and uses 2,956,715 training cells after
withholding all five linked Wu 2020 donors. Prepare an expression bundle
against these revised manifests.

```bash
python subsets.py cancer-v2 preflight data/cancer_v2/shared_split_wu_holdout/pilot_10x --fraction 0.50
python subsets.py fetch data/cancer_v2/shared_split_wu_holdout/pilot_10x data/cancer_v2/train_50pct_wu_holdout --fraction 0.50
python subsets.py cancer-v2 preflight data/cancer_v2/shared_split_wu_holdout/pilot_10x \
  --bundle data/cancer_v2/train_50pct_wu_holdout --fraction 0.50
```

The bundle stores the source RNA array in `counts.npz` with its
`expression_layer` recorded in `provenance.json`. The default layer is Census
`X["normalized"]`. The loader applies `log1p(10000 * x)` before masking and
sampling, and records raw library size and detected gene count using Census
`raw_sum` and `nnz`. Use `--expression-layer raw` when a workflow needs raw
expression. Reuse caches prepared for the chosen layer.

Compare the two preprocessing paths on ten matching manifest cells.

```bash
python subsets.py check-normalized data/cancer_v2/shared_split_wu_holdout/pilot_10x --fraction 0.50 --cells 10
```

Census normalizes the pilot's UMI assays by library size. For full-length
sequencing assays, Census also accounts for gene length, so the two paths can
produce larger differences. [Census RNA schema](https://chanzuckerberg.github.io/cellxgene-census/cellxgene_census_schema.html)

The trainer loads the complete sparse expression matrix into host memory.
Census metadata for the 50% pilot plus validation records about 5.8 billion
nonzeros, or about 65 GiB for a float32 CSR matrix with 64-bit indices.
The training job requests 112 GB of host RAM. Run expression preparation on
a high-memory compute node because the fetcher also holds chunks and assembled
sparse matrices in memory. [Katana job resources](https://docs.restech.unsw.edu.au/using_katana/running_jobs/)

The PBS script defaults to C0-B with up to 512 visible genes after target
removal. It checks the frozen manifests, disjoint splits, known ICI exclusions
and exact bundle membership before invoking the trainer.

```bash
qsub katana_train_c0.pbs
```

### Two GPUs and smaller batches

The launcher uses one GPU by default. On a single node, set `TRAIN_GPUS=2`
and request two GPUs to launch two synchronized PyTorch DDP processes. Each
rank loads a host copy of the CSR matrix. For the 50% pilot, two copies
alone use approximately 129 GiB before metadata and loading overhead.

The effective batch size is cells per GPU × GPUs × accumulation steps.
These settings all target eight cells per optimizer update. The last
partial update is weighted by its actual cell count.

| Configuration | `TRAIN_GPUS` | `TRAIN_BATCH_SIZE` | `TRAIN_GRAD_ACCUM_STEPS` |
| --- | ---: | ---: | ---: |
| Single GPU | 1 | 8 | 1 |
| Two GPUs | 2 | 4 | 1 |
| Smaller single-GPU batch | 1 | 1 | 8 |
| Smaller two-GPU batch | 2 | 1 | 4 |

Run 100 optimizer updates and the full validation set to compare throughput
and per-GPU memory. The host-memory request below is an estimate for the
two-rank 50% pilot.

```bash
qsub -l select=1:ncpus=8:mem=180gb:ngpus=2 \
  -v TRAIN_GPUS=2,TRAIN_BATCH_SIZE=4,TRAIN_EPOCHS=1,TRAIN_MAX_STEPS=100 \
  katana_train_c0.pbs
```

To probe a 2 GiB card with one cell per forward pass on a single GPU, use
eight accumulation steps. For a two-GPU probe with the same effective
batch, add `TRAIN_GPUS=2`, use four accumulation steps, and request the
two-GPU allocation above.

```bash
qsub -v TRAIN_BATCH_SIZE=1,TRAIN_GRAD_ACCUM_STEPS=8,TRAIN_EPOCHS=1,TRAIN_MAX_STEPS=100 \
  katana_train_c0.pbs
```

Review `cells_per_second` and `cuda_memory_by_rank` in the run's
`metrics.json`. PyTorch reports peak allocated and reserved bytes for
each GPU. Check device usage on the target hardware as CUDA and NCCL can
use memory outside the PyTorch allocator. DDP keeps a model replica on each
GPU. Remove `TRAIN_MAX_STEPS` for a full training pass in a new run.

### Run on a local machine

Activate the project's Python environment and stage the same manifest folder
and expression bundle. The local launcher uses CUDA and one GPU by default.
Use `TRAIN_DATA` and `TRAIN_SUBSETS` if your files are elsewhere.

```bash
bash train_c0_local.sh --preflight-only

# Two GPUs, four cells per GPU
TRAIN_GPUS=2 TRAIN_EPOCHS=1 TRAIN_MAX_STEPS=100 bash train_c0_local.sh

# One GPU, one cell per forward pass, eight accumulation steps
TRAIN_GRAD_ACCUM_STEPS=8 TRAIN_EPOCHS=1 TRAIN_MAX_STEPS=100 bash train_c0_local.sh
```

`TRAIN_DEVICE=cpu` selects CPU training. `TRAIN_OUTPUT` sets the run directory.
The default is a new directory under `runs/`. Each DDP process needs its own
host copy of the expression matrix, including for short training probes.

To try the learned C0-C selector with the same data, 512-gene budget, and
effective batch size of eight, start with a 100-update local probe.

```bash
TRAIN_VARIANT=C0-C TRAIN_BATCH_SIZE=1 TRAIN_GRAD_ACCUM_STEPS=8 \
  TRAIN_EPOCHS=1 TRAIN_MAX_STEPS=100 bash train_c0_local.sh
```

For a matched early-stopping comparison, use the same configuration and data
for both variants. Use the same validation interval and maximum optimizer
steps, and give each run a separate output directory. The following example
checks MSE every 500 optimizer updates and allows up to 5,000 updates.

```bash
TRAIN_VARIANT=C0-B TRAIN_OUTPUT=runs/c0b_early_stop \
  TRAIN_EARLY_STOPPING=1 TRAIN_EARLY_STOP_PATIENCE=5 \
  TRAIN_EARLY_STOP_MIN_RELATIVE_IMPROVEMENT=0.001 \
  TRAIN_VALIDATION_EVERY_STEPS=500 TRAIN_MAX_OPTIMIZER_STEPS=5000 \
  bash train_c0_local.sh
```

Repeat with `TRAIN_VARIANT=C0-C` and `TRAIN_OUTPUT=runs/c0c_early_stop`.
Compare the best checkpoints and their `best_optimizer_step` in
`training_summary.json`. Set `TRAIN_RESUME=1` with the same output directory,
variant and settings to resume from the latest checkpoint after an interruption.

Once per-cell predictions exist, use `python subsets.py cancer-v2 metrics
scores.csv data/cancer_v2/shared_split_wu_holdout/pilot_10x/split_manifest.parquet metrics.csv
--metrics mse` for both cell-weighted and study-macro metrics.

## Source-reviewed cohort

The source-reviewed cohort remains available for analyses requiring independent
study or specimen evidence. It applies the checked-in
`manual_eligibility_overrides.tsv`, including verified matched normal
controls where authorized and excluding incidental or unresolved cohorts.
Pass the original v0 complete-pool selection report to `discover`.
Discovery defaults to the five pilot assays and accepts `--assay-scope all`
or `--assay-scope all_10x` for alternative reviewed cohorts.

```bash
python prepare.py cancer-v2 discover data/cancer_v2/ontology/cancer_ontology_whitelist.tsv \
  data/cancer_v2/discovery --v0-report data/selection/selection_report.json

python prepare.py cancer-v2 build data/cancer_v2/ontology/cancer_ontology_whitelist.tsv \
  data/cancer_v2/discovery cancer_v2/manual_eligibility_overrides.tsv \
  data/cancer_v2/cohort --eligibility reviewed
```
