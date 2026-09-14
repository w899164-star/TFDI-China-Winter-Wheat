# TFDI China Winter Wheat — manuscript-method reference implementation

This repository provides concise Python reference implementations of the principal methods described in the manuscript. It covers representative preprocessing, five-DAU edge fitting, index calculation, validation correlations, trend analysis, temporal-autocorrelation adjustment, false-discovery-rate control, paired index comparisons with spatial block uncertainty, mask representation, selected-edge consistency checks, XGBoost attribution, and observed-variable structural path analysis.

This is a **manuscript-method reference implementation**, not a byte-for-byte reconstruction of previously generated raster products. Large rasters and third-party inputs are not stored on GitHub.

## Modules

### `preprocessing.py`

- Merges prepared predictor tables on explicit identifiers.
- Converts overlapping 8-day observations to calendar-month values using valid-overlap-day weights.
- Represents the temporal aggregation step without duplicating every provider-specific download and raster-alignment script.

### `core.py`

- Reads a sample pool containing `index`, `dau`, `doy`, `year`, `vi`, and `lst`.
- Accepts the five manuscript DAUs: `NASAR`, `LP`, `SCB`, `HHHP`, and `MLYP`.
- Pools valid 2003–2022 observations within each `index × DAU × DOY` group.
- Searches configured bin widths and dry/wet percentile pairs.
- Requires at least `N` observations per vegetation-index bin.
- Requires at least four valid points for each candidate dry and wet edge.
- Fits dry and wet edges by ordinary least squares and selects the largest sum of the two edge R² values.
- Calculates the dimensionless drought index from the selected local edges.

The reference workflow uses one complete local sample pool for each DAU.

### `statistics.py`

- Calculates Pearson correlation for each configured dataset/index/pixel group.
- Estimates effective sample size from lag-1 autocorrelation of both paired series.
- Recalculates two-sided significance using effective degrees of freedom.
- Applies Benjamini–Hochberg FDR correction separately within the configured index × reference family.

### `trend.py`

- Averages March–May monthly values into one annual MAM value.
- Requires at least 14 valid annual values by default.
- Calculates the Theil–Sen slope.
- Applies trend-free prewhitening using the non-negative lag-1 autocorrelation of the detrended series.
- Evaluates the monotonic trend with Kendall's tau and applies BH-FDR correction.

### `robustness.py`

- Pools annual mapped and retained winter-wheat areas by DAU.
- Compares paired TFDI and TVDI correlation coefficients on identical valid pixels using `delta_r = r_TFDI - r_TVDI`.
- Estimates confidence intervals for the paired mean difference using configurable spatial block bootstrap settings.
- Checks whether archived selected dry edges remain above their corresponding wet edges over the shared vegetation-index domain.
- Operates on explicit tabular inputs so file locations remain configuration-driven and no machine-specific paths are embedded.

### `xgboost_model.py`

- Predicts pixel-wise TFDI Theil–Sen slope from trends in `Pre`, `SSR`, `Tem`, and `RH`, plus `DEM`, slope, aspect, sand, clay, and bulk density.
- Standardizes predictors in a scikit-learn pipeline.
- Fits national and DAU-specific models, each optimized with randomized search and five-fold cross-validation.
- Calculates permutation feature importance.
- Retains variables reaching the configured 90% cumulative-importance threshold.

### `sem_model.py`

- Implements national and DAU-specific observed-variable structural inner models described in the manuscript.
- Standardizes all variables before fitting.
- Fits driver → LST, driver/LST → SIF, and driver/LST/SIF → TFDI equations.
- Reports standardized coefficients, standard errors, p-values, and equation R².
- Decomposes each driver's direct association, indirect paths through LST and SIF, cascading path, and total standardized association.

Because the manuscript specifies observed variables without a separate measurement model, every construct is represented by a single observed indicator. Under that restricted specification, the reference implementation estimates the structural inner model with standardized path regressions. LST and SIF are constituent dimensions of TFDI, and HCSIF reconstruction itself incorporates LST information; consequently, these path decompositions describe associations within the prespecified index-related structure and must not be interpreted as independent causal mediation.

## Configuration and commands

Copy `config.example.json` to `config.json` and replace the descriptive relative paths. All executable code reads file locations and parameters from `config.json`; no machine-specific drive paths are embedded.

```bash
cp config.example.json config.json
export PYTHONPATH=src
python -m tfdi_reference.cli fit-edges --config config.json
python -m tfdi_reference.cli calculate-index --config config.json
python -m tfdi_reference.analysis_cli correlation --config config.json
python -m tfdi_reference.analysis_cli trend --config config.json
python -m tfdi_reference.analysis_cli paired-effect --config config.json
python -m tfdi_reference.analysis_cli mask-representation --config config.json
python -m tfdi_reference.analysis_cli edge-consistency --config config.json
python -m tfdi_reference.analysis_cli xgboost --config config.json
python -m tfdi_reference.analysis_cli sem --config config.json
```

On Windows PowerShell, use `$env:PYTHONPATH = "src"` instead of `export PYTHONPATH=src`.

## Principal input tables

- Feature-space table: `index`, `dau`, `doy`, `year`, `vi`, `lst`.
- Correlation table: `reference_family` (dataset/depth/SPI-scale identifier), `index`, `pixel_id`, `index_value`, and `reference_value`.
- Monthly trend table: configured identifiers, `year`, `month`, `value`.
- Paired-effect table: configured grouping fields, `longitude`, `latitude`, `r_tfdi`, and `r_tvdi`.
- Mask-representation table: `year`, `dau`, `mapped_wheat_area_km2`, and `retained_wheat_area_km2`.
- Edge-consistency tables: selected edge coefficients and their corresponding dry/wet percentile points, joined by `index`, `dau`, and `doy`.
- Driver table: `dau`, `TFDI_slope`, `Pre_slope`, `SSR_slope`, `Tem_slope`, `RH_slope`, `DEM`, `Slope`, `Aspect`, `Sand`, `Clay`, `BulkDensity`.
- Structural-path table: `dau`, selected drivers, `LST`, `SIF`, and `TFDI`.

## Outputs

- Fitted edge equations and edge-fit statistics.
- Calculated drought-index samples.
- Correlation, nominal/effective sample size, p-value, and BH-adjusted q-value.
- Theil–Sen slope, Kendall's tau, valid-year count, p-value, and q-value.
- DAU-level mask representation, paired `delta_r` summaries, spatial block bootstrap sensitivity, and selected-edge ordering checks.
- XGBoost hyperparameters, cross-validation R², permutation importance, and selected features.
- Standardized structural-path coefficients and decomposed modeled total associations.

## Tests

The tests use synthetic tables and do not require study rasters:

```bash
python -m unittest discover -s tests -v
```

## Data and licence

The version 1.1.1 author-generated raster and tabular archive is publicly available from Zenodo under the CC BY 4.0 license at https://doi.org/10.5281/zenodo.22537584. Third-party datasets must be obtained from the providers cited in the manuscript. Code is released under the MIT License.

The additional matched TFDI–TVDI trend comparison in **Supplementary Text S12 and Table S20** is provided in [`supplementary/table_s20`](supplementary/table_s20). That folder contains the two source-statistics CSVs (CC BY 4.0), a dedicated calculation script (MIT), configuration, and reproducibility instructions. These additional files are not part of the unchanged Zenodo 1.1.1 archive. Its existing monthly products and archived TFDI outputs supply the inputs; the script regenerates the TVDI trends and comparison summaries locally. Use this dedicated workflow, rather than the general `trend.py` demonstration, to reproduce Table S20.
