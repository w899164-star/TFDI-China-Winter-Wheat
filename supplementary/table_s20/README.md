# Supplementary Table S20: matched TFDI–TVDI trends

This supplement provides the calculation and source statistics for the direct trend comparison in Supplementary Text S12 and Table S20. It uses annual March–May values during 2003–2022 on the original fixed winter-wheat domain. It is a methodological benchmark between two indices sharing LST information, not independent validation of drought trends.

## Files

- `Table_S20_matched_TFDI_TVDI_MAM_trends.csv`: the common valid sample size, mean/median Sen slopes, and counts and percentages of FDR-significant drying and wetting, overall and for each region and index (panel a).
- `Table_S20_trend_direction_agreement.csv`: agreement of slope direction and joint significant drying/wetting (panel b). Spatial Spearman correlation of slopes is also provided descriptively, without an inferential P value.
- `compute_matched_trends.py`: the raster calculation, original-TFDI reproduction checks, and table exports.
- `config.example.json`: paths relative to the extracted data archive.
- `requirements.txt`: dependencies for this standalone supplement.

The CSV data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The calculation code is covered by the repository's MIT license. The large inputs remain in [Zenodo version 1.1.1](https://doi.org/10.5281/zenodo.22537584); the S20 script and summary CSVs are provided here, not in that Zenodo version. No additional large raster download is required beyond the existing archive. The script can regenerate the TVDI trend rasters locally.

## Run

Extract the base data ZIP included in the Zenodo record. Copy `config.example.json` to a local configuration file and set `data_root` to the directory containing the archive's `data` folder. Check that its listed relative paths resolve after extraction; adjust paths if an extraction utility adds an outer directory. Choose a new, empty output directory.

```bash
python -m pip install -r supplementary/table_s20/requirements.txt
python supplementary/table_s20/compute_matched_trends.py --config supplementary/table_s20/config.example.json
```

The example expects the extracted folder `Zenodo_Raw_Folder_Clean_v1` beside the repository. Configuration paths are resolved relative to the configuration file, not the shell's working directory. `--resume` may be used only for the same unfinished run, with unchanged configuration and inputs; it reuses that run's annual cache. A completed output is never overwritten.

## Statistical definitions

Available March, April, and May monthly means are averaged within each year. Valid zero values are retained and unavailable months are omitted. Availability is assessed separately for each index. At least 14 valid annual values are required. The Sen slope is the median of pairwise annual changes using elapsed calendar years. Positive/negative slopes indicate increasing/decreasing index values, not physical rates of water loss.

The implementation preserves the original numerical workflow: float64 monthly averaging for the Sen estimator; float32 annual means for the original trend-free prewhitening calculation. Detrended lag-1 correlation uses adjacent valid calendar years and is bounded to [0, 0.99]. The first observation, and observations following a missing year, are retained; the other observations are prewhitened and the slope component restored. A two-sided SciPy Kendall test is then applied. BH correction is performed separately over the full valid trend family of each index, before regional summaries. Significance requires q < 0.05 and the corresponding slope sign. The common finite slope/q domain supplies the denominator for both indices in each region.

This dedicated script reproduces the manuscript's archived TFDI calculation. It differs in numerical precision and first-observation/gap handling from the simpler general-purpose `src/tfdi_reference/trend.py` demonstration; use this supplement to reproduce Table S20.

The fixed mask contains 183,532 pixels; 183,529 have valid trends in both indices. This archive-based script uses the finite archived TFDI trend-q domain directly (183,529 pixels), so it does not reproject the separately archived mask. The three omitted original-mask cells have no valid annual series and contributed to neither trend family nor the comparison. All monthly and national trend rasters must match the archived trend grid exactly. Region support is taken from the valid pixels of the archived regional classification rasters, using their georeferencing; class sign is not used to select the reporting domain. Percentages are pixel fractions, not latitude-weighted area fractions. Regional abbreviations follow the manuscript.

Nine common valid pixels have different available-year sets between indices. A shared-year check for those pixels changes neither slope direction nor FDR classification. Valid-month counts differ for 12,223 pixels in at least one year; that shared-year check does not assess differences in contributing months. The primary analysis preserves the original available-month aggregation rule.

## Verification

The script checks that recalculated TFDI slopes match the archived slopes, that the valid domain and all q < 0.05 classifications match, and that 256 sampled Sen slopes per index agree with SciPy. Original TFDI slope/P/q rasters are retained for reporting. Output folders contain detailed input hashes and reproducibility checks. The published CSVs contain unrounded statistics; the manuscript displays rounded values.

With the study inputs, overall direction agreement is 93.70%; significant drying covers 40.37% for TFDI and 34.50% for TVDI. Both indices have positive mean slopes in HHHP, MLYP, SCB, and LP, but the weak mean slope is positive for TFDI and negative for TVDI in NASAR. Greater slope magnitude or significant coverage alone does not establish greater accuracy.
