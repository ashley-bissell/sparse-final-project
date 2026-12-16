# Full-dataset pore-network pipeline

Stage 1 processes each realization geometry independently. Stage 2 fits PCA and clusters a shared set of cases across the selected geometries. The default analysis compares B2, N3 with 50 nontrivial eigenvalues per graph, and PCA20 at K = 6, 7, and 8. N3_E050 is the production priority following the completed dyn20 morphology review.

## Source files

- `run_geometry.py`, `preprocess.py`, `spectral_features.py`, `statistical_features.py`, and `polar_mapping.py` implement Stage 1.
- `run_combined.py`, `pca_features.py`, `clustering.py`, `evaluation.py`, and `visualization.py` implement Stage 2.
- `__init__.py` and `common.py` define the package, shared case grid, configuration, and checkpoint I/O. `config.json` and `smoke.json` define the run settings. `test_pipeline.py` tests the two stages together.
- `slurm/process_geometries.sbatch`, `slurm/combined_analysis.sbatch`, and `slurm/submit_pipeline.sh` handle production allocation and job dependencies. `slurm/smoke_in_allocation.sh` runs the small smoke test in an existing compute allocation and logs memory and elapsed time.

## Run on MSI Agate

From the repository root, preview the production submission. The preview prints both commands without contacting Slurm.

```bash
bash slurm/submit_pipeline.sh --dry-run scripts/full_dataset/config.json
```

Once submission is authorized and the controllers are reachable, start production with the following command.

```bash
bash slurm/submit_pipeline.sh --submit scripts/full_dataset/config.json
```

The wrapper saves a resolved configuration alongside the job logs. It submits one array task per geometry with a concurrency limit of two and one dependent Stage 2 job. Stage 2 uses an `afterok` dependency on the entire array. The script defaults to the locally configured `agsmall` partition and lets Slurm resolve the account. Set `PIPELINE_ACCOUNT` if the project requires an explicit allocation. Verify partition access, account, limits, available storage, and scheduler health before the first submission.

### Real-data smoke test

The smoke config selects up to 12 cases each from dyn12 and dyn20. It runs both baselines and both Laplacians, fits PCA20 on the common mask, clusters at K = 6, 7, and 8, and renders both types of gallery. It writes to separate smoke-test directories. The geometry stages use one worker and one numerical thread. The combined stage uses two numerical threads.

```bash
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes acn230 \
  'cd /users/2/biss0052/repositories/sparse-final-project && bash slurm/smoke_in_allocation.sh acn230 8918248'
```

The host and job ID above are for the existing interactive allocation. For another active allocation, replace both values with its host and job ID. The runner checks the host, Slurm cgroup, CPU affinity, output isolation, and available memory before starting a phase. It samples allocation memory and uses GNU `time` for per-phase peak resident memory. Available memory includes the inactive file cache that Linux can reclaim. Logs are saved in the smoke output directory under `run_logs/`. Append `--combined-only` to the remote command to restart Stage 2 after both geometry manifests have completed. The combined job requires at least 21 complete cases for PCA20. Inspect the geometry manifests if exclusions reduce the population below that threshold.

### Restart or change settings

Rerun the same commands with the same resolved configuration to pick up partial work. After the geometry manifests are complete, Stage 2 can also be resubmitted independently.

```bash
bash slurm/submit_pipeline.sh --submit --stage2-only scripts/full_dataset/config.json
```

Each geometry run reconciles all 210 expected case IDs. Cases with missing archives, missing files, missing timesteps, parse problems, geometry mismatches, disconnected graphs, or numerical failures have explicit reasons. Unexpected job failures exit nonzero. A geometry manifest is marked complete after all selected cases have been attempted and at least one is eligible for the combined analysis. Successfully computed fields and smaller spectra survive a failed spectral solve. Stage 2 checks the completion manifest and its referenced checkpoints for each selected geometry before fitting.

The completion files use atomic replacement and per-geometry or per-case locks. Input archive metadata and member CRCs identify each geometry cache. Polar mappings, mineral fields, spectrum records, PCA fits, and K-means fits have their own checkpoints. The disk-backed PCA input records progress every eight rows after flushing. A killed PCA fit restarts that fit and can reuse its completed input matrix. A killed plotting job validates and skips existing PNGs on restart.

Raw extraction writes only the required members of one case at a time per worker. Successful cases release those scratch copies after the mineral fields and preprocessing record are verified. Failed cases retain extracted members for diagnosis. The PCA input stays on scratch after fitting.

### Sequential Stage 1 in an existing Agate allocation

`slurm/stage1_in_allocation.sh` runs just the additional geometries on an active allocation with four CPUs and a 16 GiB memory cgroup. It reads the production scientific settings, records the effective configuration, and uses two single-threaded workers inside one geometry at a time. The order for the current configuration is dyn12, dyn13, dyn14, dyn15, dyn16, dyn17, dyn18, dyn19, and dyn107. Each geometry is reconciled independently.

For job 8918248, the runner stops dispatching cases at 14:23 CST on December 7 and allows already-running cases to checkpoint. The hard deadline for its own subprocess group is 15:08 CST, fifteen minutes before the 15:23 CST allocation expiration. If available allocation memory falls below 3 GiB, the runner requests a checkpoint pause. If it falls below 1.5 GiB, the runner stops its geometry subprocess group. The running job's snapshots are sampled in `memory.tsv`. These checks use allocation-wide memory and account for the inactive file cache.

Each invocation creates a separate directory under `/scratch.global/biss0052/pore_network_full_dataset/stage1_runs/`. Inspect `progress.log` for case-level decisions, `geometry_status.tsv` for geometry-level status, and `dyn*.time` for finished-phase timings. A `STOP` file in that invocation's log directory requests a pause at the next case-group boundary. A restart in a verified live allocation uses a new log directory and the same production output and scratch locations. The runner reloads validated case and representation checkpoints as it reconciles each geometry.

Changing the Laplacian mode leaves the archive and geometry cache ID unchanged. The reference geometry, cleaned mineral fields, statistical features and polar mapping use that shared cache. Spectrum records use separate `spectra/unnormalized/` and `spectra/normalized/` directories, while run manifests are keyed by the selected mode. The unnormalized run paused with 40 complete cases and retains its configuration and logs under `stage1_runs/job-8918248.oGMl191k/`. The normalized run logs are under `stage1_runs/job-8918248.6od6OJnW/`. The additional-geometry runner keeps dyn20 out of the compute sequence. The validated original dyn20 normalized E100 records already supply the first 50 nontrivial eigenvalues for N3_E050.

```bash
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes acn230 'bash -l -s' <<'REMOTE'
set -euo pipefail
[[ $(hostname -s) == acn230 && ${SLURM_JOB_ID:-} == 8918248 ]]
cd /users/2/biss0052/repositories/sparse-final-project
root=/scratch.global/biss0052/pore_network_full_dataset/stage1_runs
mkdir -p "$root"
logs=$(mktemp -d "$root/job-8918248.XXXXXXXX")
nohup setsid bash slurm/stage1_in_allocation.sh acn230 8918248 2026-12-07T15:23:00-06:00 "$logs" \
  > "$logs/progress.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$logs/runner.pid"
printf '%s\n' "$logs/progress.log"
REMOTE
```

For a later allocation, substitute the confirmed node, job ID, and expiration throughout. The output lock prevents two sequential runners from writing the same production tree at once.

### Joint B2 and N3_E050 analysis without spatial PCA

`scripts.full_dataset.run_joint_spectral` uses the eight completed additional geometries and the 189 legacy dyn20 cases. The fitting population excludes dyn19. It revalidates the saved normalized spectra and joins outcomes on all four simulation identifiers. It writes six jointly fitted experiments and their tables before generating figures. `--finish-review` adds the paired K = 8 counterexamples and the package guide to the compact ZIP. `scripts.full_dataset.render_spectral_galleries` can then render full paginated galleries from persisted assignments. Its cached thumbnails are pictures of the original triangular grain fields.

For the December 7 analysis, the output directory is `/scratch.global/biss0052/pore_network_full_dataset/joint_spectral_B2_N3_E050_2026-12-07`. The scripts run inside the existing allocation under `slurm/joint_spectral_in_allocation.sh`, which verifies the node, Slurm job, CPU affinity, memory headroom, and stop time.

## Configuration

Alternate JSON configurations override the production config. Relative paths in an override are relative to that file. Use distinct scratch and output paths for exploratory runs when you want independent caches.

| Setting | Production default | Other supported choices |
| --- | --- | --- |
| `geometries` | 12–20 and 107 | Any nonempty subset |
| `simulation_limit` | All available file pairs | Positive integer per geometry, in grid order |
| `baselines` | B2 | B1, B2, or both |
| `laplacians` | Normalized | Normalized, unnormalized, or both |
| `eigenvalues` | 50 | Any subset of 20, 50, 100 |
| `pca_components` | 20 | Any subset of 20, 50, 100 |
| `cluster_counts` | 6, 7, 8 | Any counts from 2 to one less than the included population |
| `workers`, `threads_per_worker` | 4, 1 | Positive integers |
| `combined_threads` | 8 | Positive integer |
| `gallery` | Full, representative, and farthest examples, 16 cases per page, 130 DPI | Enable either gallery, toggle distant examples, change page size or DPI |
| `output_dir`, `scratch_dir` | `/scratch.global/biss0052/pore_network_full_dataset` and `pore_network_full_dataset_work` | Separate writable paths |

The largest requested spectrum is solved once per graph. The largest requested PCA is fitted once per population and common grid. Both supply smaller truncations. An existing compatible larger fit can also be used on a later run. Setting `legacy_dyn20` to null disables dyn20 spectrum import.

## Methods and source checks

- Notebook 01 supplies node and grain snapshot parsing, sorted grain IDs, exact coordinate and pore-edge comparisons, initial-volume checks, triangle areas, pore incidence, and mineral fractions. The code reads the first and last snapshots, checks both final step markers against the archive summary where present, and validates host and secondary initial volumes with the notebook's relative tolerance. Grain capacities are triangle area times unit thickness. It uses the original anomaly criterion `Va_initial > V0`, averages only original occupancies from valid adjacent grains, and proportionally rescales cleaned totals above one. A case with an anomalous grain that has no valid neighbors is excluded. A pore incident to only one grain is a boundary pore and creates no grain adjacency. Nonmanifold pore incidence is rejected.
- Notebooks 02, 04, and 06 supply the weighted sparse Laplacians and eigensolver. The four graph weights use notebook bandwidths, maximum regularization at `1e-4`, and SciPy shift-invert at `-1e-6` with tolerance `1e-8`. Both saved dyn20 configs store `sigma_m = 0.348819` and `sigma_p = 0.142263` at exactly that serialized precision. A disconnected graph is reported with its component sizes and excluded from S3/N3 comparisons. The graph matrices and eigenpairs are validated, including normalized null-vector and spectral bounds checks. Eigenvectors are discarded after validation.
- Dyn20 reuse checks both saved configurations, each spectrum row and its numerical diagnostics, the raw reference grain IDs, capacities, and sparse adjacency. For each candidate it also compares the cleaned grain fields and weighted matrix diagnostics with the legacy case before using the stored spectrum. Compatible records retain all 100 nontrivial eigenvalues, even when the run uses 20 or 50.
- Notebook 03 and notebook 05 supply S3 preprocessing and K-means conventions. Notebook 06 supplies N3. The pipeline concatenates MS, VS, AS, AV in that order, drops the single null eigenvalue, takes `log10`, and fits one `StandardScaler` per spectral descriptor across the shared population. No graph-size correction is applied. Graph size, pore topology, and geometry can contribute to spectral separation. Check `geometry_coverage_and_graph_sizes.csv` and the cluster membership plots alongside the metrics.
- Notebook 07 supplies B1/B2, population standard deviations, and joint scaling adapted to the combined population. B2 normalizes original capacity weights to sum to one. Notebooks 03 and 05 supply the blue host, red secondary, white void plotting convention using the original grain triangles. Each gallery identifies the simulation by all four parameters. Representative galleries select by Euclidean distance to the fitted center in the exact feature space used by K-means.
- Notebook 07 steps 125–127 specify the polar grid and triangle lookup. The candidate locations, ring assignments, and areas match the saved dyn20 polar artifact exactly. Each mesh gets its own triangle containment lookup with common candidate ordering. The simulation source in `src/network_generation.cc` selects the node closest to the nominal center `(Nx/2, Ny/2)`. The checked raw inputs have `Nx = Ny = 200` and their actual inlet nodes differ slightly from `(100, 100)`. The raster retains the nominal center and candidate radius 100. The simulation's outlet radius is 95. Cells outside triangles remain invalid.
- Notebook 07 steps 127–130 specify float32 square-root area weights and conventional centered randomized scikit-learn PCA with `random_state=42`, no whitening, and raw PCA scores for K-means. The mask intersects the included geometries' valid cells. The output reports loss relative to the entire candidate disk, the union of valid mesh cells, and each geometry individually. The common mask may discard locations valid in only some geometries. If the float32 fit exceeds the notebook's cumulative explained variance bound, the pipeline retries with the same estimator in float64 using one private work copy. The float32 raster input remains available for restart, and the fitted precision is recorded.
- Notebook 07 steps 135–136 specify the outcome evaluation, including AMI, eta squared, and population standard deviations within each cluster. The notebook filters to dyn20 before joining by the three physical parameters. The combined pipeline joins on all four identifiers and records unmatched cases and the available count for each outcome. AMI uses scikit-learn's convention for constant labels and requires at least two matched observations. Eta squared is undefined for constant outcomes or fewer than two observations. Outcome scales are taken directly from the supplied CSV. These are supplementary physical measurements with unconfirmed continuous normalization.

### Cross-realization weighting

For each experiment and physical parameter triple, the majority fraction is the largest cluster count divided by the available realization count. Pairwise agreement is the number of unordered realization pairs in the same cluster divided by all available pairs. The macro average gives equal weight to each triple with at least two realizations. The pooled metric gives equal weight to each pair, so triples with more realizations contribute more. Majority fractions are summarized both across all observed triples and across triples with at least two realizations. Missing realizations are reported for the selected geometry subset and for the complete grid.

The chance baseline is `sum(p_c^2)`, with `p_c` the pooled cluster proportions for that experiment. It is the probability that two independent draws from the pooled proportions agree. The adjusted pooled agreement is `(observed - chance) / (1 - chance)`. Geometry-specific effects or missing cases can affect both observed agreement and the chance baseline. The calculation measures consistency and leaves room for genuine morphology differences across realizations.

## Resources and expected outputs

The ZIP indexes contain both files for **1,881 of 2,100** expected cases. The number of included cases depends on validation. The two checked raw geometries have about 57,000 grains and 86,000 grain edges each.

| Stage | Default request | Sizing notes |
| --- | --- | --- |
| Geometry array | 4 CPUs, 16 GiB, 4 hours per task, two tasks at once | Saved dyn20 E100 solves averaged 8.0 s unnormalized and 23.9 s normalized per graph. For 190 cases at four solves per case and four workers, those rates imply approximately 25 and 76 minutes of ideal wall time per geometry, respectively. Archive reads, preprocessing, validation, and contention add time. E50 production runtime is unmeasured. |
| Combined | 8 CPUs, 160 GiB, 12 hours | At 2,100 cases and 1,889,066 cells the raster matrix uses 31.7 GB (29.6 GiB). A production intersection can be smaller. The code logs an estimate for input, model size, and peak memory before fitting. Full-size input buffers and randomized solver workspace give an estimate of roughly 96 GiB at PCA20 or 105 GiB at PCA100 for that shape. PCA wall time is unmeasured. Rendering nine full sets of galleries can add hours. |

Plan for 60–100 GiB of available project storage for one production run including raster input, intermediate mineral fields, models, and plots. Repeated configurations with different data populations or masks can retain separate caches. Use `GEOMETRY_CONCURRENCY`, `GEOMETRY_MEM`, `GEOMETRY_TIME`, `COMBINED_MEM`, and `COMBINED_TIME` to tune the submission. Lower geometry concurrency if archive I/O is saturated. The module and partition can be overridden with `PIPELINE_PYTHON_MODULE` and `PIPELINE_PARTITION`.

```text
output_dir/
  geometries/dyn*/<archive-inventory-id>/
    inventory.json
    reference_geometry.npz, reference.json, adjacency.npz
    polar_mapping.npz, polar_mapping.json
    cases/<case>/minerals.npz, preprocess.json, statistics.json
    cases/<case>/spectra/<laplacian>/<MS|VS|AS|AV>.json
    runs/<selection-id>/manifest.json, failures.json, *.csv
  pca/<population-and-mask-id>/
    common_mask.npz, common_mask.json, case_order.csv
    fit_<components>/model.joblib, scores.npy, explained_variance.csv, resources.json
  combined/<experiment-id>/
    manifest.json
    tables/, scalers/, models/
    figures/, galleries/
    presentation_review.zip
  slurm_logs/
scratch_dir/
  raw/dyn*/<archive-inventory-id>/<case>/
  pca/<population-and-mask-id>/matrix.npy
```

The presentation ZIP contains summary tables, overview figures, and compact representative galleries. The complete paginated galleries stay under `galleries/`. The fitted models, raw data, and PCA input matrices stay out of the ZIP.

## PCA precision investigation

In the December 7 smoke test, scikit-learn 1.4.2 fitted PCA20 on the centered, area-weighted float32 matrix of shape **24 × 3,758,126**, with the randomized solver, no whitening, and seed 42. The 20 reported explained-variance ratios summed to **1.0001386549556628** when summed in float64. This exceeded 100% by about **0.013865 percentage points** and exceeded the notebook's `1 + 1e-6` validation limit.

Recomputing the total sample variance from the saved raster in float64 gave **0.042101517508483115**. The sum of the original fit's retained component variances was **0.04210736929007908**, so the ratio was still **1.0001389921775334** with the independently computed denominator. This rules out rounding in the reported ratio sum or in the total-variance denominator as the sole explanation. The diagnostic run with scikit-learn's built-in QR power-iteration normalization also exceeded the bound, at **1.000144617017213**. The successful fit using the same randomized estimator and a private float64 work copy reported **0.9999505362504348**. Together these results support a precision problem in the very wide, nearly rank-retaining float32 fit. They leave the contributions of centering, randomized subspace arithmetic, and the small projected SVD unresolved. The investigation used the original smoke matrix and the diagnostic runs already performed during that smoke test.

The installed dense scikit-learn 1.4.2 implementation centers its working array in place, then squares the centered array in place when accumulating total variance. Its default `copy=True` creates a centered copy of the read-only float32 memmap. On fallback, the pipeline creates one writable float64 copy and calls the same estimator with `copy=False` for fitting. The float32 source stays on disk. The estimator uses a transposed randomized problem for wide inputs, with tall work arrays on the order of `n_features × (n_components + 10)`, smaller projected matrices, and solver workspace. It does not build a feature covariance matrix.

For a planning ceiling of 2,100 cases and 1,889,066 common cells, the float32 raster and its working copy are **29.56 GiB each**. The private float64 copy is **59.11 GiB**. Mapped float32 file pages can also be resident and are reclaimable. One tall float32 randomized array is about **0.42 GiB at PCA20**, **0.84 GiB at PCA50**, or **1.55 GiB at PCA100**. The float64 tall arrays are twice as large. The code's planning guard budgets three full-size buffers at the fit precision, eight tall work arrays, and 4 GiB for other working memory. It is deliberately conservative about mapped pages and solver allocations.

| Cases and mask assumption | PCA components | Float32 planning guard | Float64 fallback guard |
| --- | ---: | ---: | ---: |
| 1,881 archive-available cases, dyn20-size mask | 20 | 86.8 GiB | 169.6 GiB |
| 1,881 archive-available cases, dyn20-size mask | 50 | 90.2 GiB | 176.4 GiB |
| 1,881 archive-available cases, dyn20-size mask | 100 | 95.8 GiB | 187.6 GiB |
| 2,100 expected cases, dyn20-size mask | 20 | 96.1 GiB | 188.1 GiB |
| 2,100 expected cases, dyn20-size mask | 50 | 99.4 GiB | 194.9 GiB |
| 2,100 expected cases, dyn20-size mask | 100 | 105.1 GiB | 206.1 GiB |

Actual memory depends on the included population, common mask, mapped pages, and solver implementation. The production `160G` request covers the float32 planning values above. A float64 retry can require a larger allocation under the existing guard. The pipeline checks that estimate before allocating the fallback when Slurm exposes the job's memory limit.

## Validation and remaining checks

The lightweight integration test runs two 32-grain synthetic geometries through the real parser, both sparse Laplacians, common mask, PCA, clustering, evaluation, and galleries. It checks the handling of missing timesteps, missing files and archives, and verifies reuse on a second run.

```bash
module load python3/3.12.4_anaconda2024.06-1_libmamba
python -m compileall -q scripts/full_dataset
for script in slurm/*; do bash -n "$script" || exit; done
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m unittest -v scripts.full_dataset.test_pipeline
```

Local verification also covered the configured archive inventory, the 2,100 unique outcome IDs, and both sets of 756 saved dyn20 spectra.

The December 7 real-data smoke passed in existing job `8918248` on `acn230`. It included all 24 selected cases, computed 96 new dyn12 spectra, reused 96 dyn20 spectra, and matched every saved dyn20 polar cell. The common mask retained 1,879,063 cells. All 15 clustering experiments and their outcome joins were verified, along with 79 figures, 106 gallery pages, and the presentation ZIP.

Dyn12 took 8m 39s, dyn20 took 40s, and the successful combined run took 7m 07s. The combined process peaked at 3.88 GiB RSS. Across the monitored attempts, the allocation peaked at 14.43 GiB charged memory including file cache, or 9.39 GiB after subtracting sampled inactive file cache. The allocation recorded zero memory-limit hits. The initial float32 PCA fit was rejected because it exceeded the notebook's variance bound. The float64 retry passed with the same randomized estimator. The smoke sample contains only unclogged cases, so it cannot assess performance across clogging classes. Production-size memory and wall time, Slurm array behavior, and full-dataset inclusion counts remain unverified.
