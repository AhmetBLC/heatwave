# Machine learning early prediction of heatwaves in Southeastern Anatolia

This repository contains the analysis code and result files for the following manuscript:

> Talan, T. and Balcı, A. *Machine Learning Early Prediction of Heatwaves in Southeastern Anatolia: Comparing Local and Large-Scale Precursors.* (under review)

The study predicts warm-season heatwaves 1, 3, 5 and 7 days ahead for nine provincial centres in Southeastern Anatolia (Türkiye) over 1981–2024. It uses only open-access data (ERA5-Land, ERA5, NASA POWER and GHCN-Daily). It compares the contributions of local surface precursors and large-scale atmospheric precursors (Z500, T850), interprets the models with SHAP and tests the result with a model-independent synoptic composite analysis.

## Repository structure

```
heatwave/
├── config.yaml              # All settings: provinces, period, variables, event definition, split, regional boxes
├── requirements.txt
├── src/common.py            # Shared helpers (configuration, logging)
├── src/figlang.py           # Figure language (FIG_LANG=en) and panel labels (a), (b), ...
├── 01a ... 01f              # Data download
├── 02a ... 02d              # Daily data, labels and large-scale features from raw data
├── 03_build_features.py     # Feature generation
├── 04_train_models.py       # Baselines and ML models
├── 05_significance.py       # Paired block-bootstrap significance tests
├── 06_analysis.py           # Calibration, SHAP, group importance, provincial results
├── 07_paper_figures.py      # Trend and lead-time figures
├── 08_composites.py         # Detrended Z500/T850 composites
├── 09_sensitivity.py        # Sensitivity to event definition and test period
├── 10_maps.py               # Study-area and composite maps
├── 11_revision.py           # Robustness tests (detrending, early-warning subset, 10,000-replicate bootstrap, baselines, trees)
├── 12_revision_figures.py   # Robustness and group-importance figures
├── 13_station_validation.py # Validation of ERA5-Land events against GHCN-Daily stations
├── 14_export_dataset.py     # Processed data package
├── results/                 # Metrics, predictions, significance and analysis tables (CSV); results/revision: robustness tests
└── figures/                 # Figures (PNG and PDF); figures/en: English figures used in the manuscript
```

Raw and processed data (`data/`, about 1.8 GB) are not included because of their size. They can be downloaded and rebuilt with the steps below.

## Installation

Python 3.10 or later is required.

```bash
pip install -r requirements.txt
```

### Copernicus CDS account

ERA5 and ERA5-Land data require a free [Copernicus CDS](https://cds.climate.copernicus.eu) account.

1. Log in and copy your **API token** from your profile page.
2. Create a `.cdsapirc` file in your home folder (`C:\Users\<user>\` or `~/`):
   ```
   url: https://cds.climate.copernicus.eu/api
   key: <API-TOKEN>
   ```
3. Accept the licence on the pages of the three datasets used: `reanalysis-era5-land-timeseries`, `reanalysis-era5-land` and `reanalysis-era5-pressure-levels`.

Do not add `.cdsapirc` to the repository; `.gitignore` prevents this.

## Run order

| Step | Command | What it does | Output |
|---|---|---|---|
| 1a | `python 01a_download_era5land.py` | ERA5-Land hourly point series (9 provinces) | `data/raw/era5land_ts/` |
| 1b | `python 01b_download_nasapower.py` | NASA POWER daily point data (comparison) | `data/raw/nasapower/` |
| 1d | `python 01d_download_soil_moisture.py` | ERA5-Land soil moisture, 12:00 local time | `data/raw/era5land_soil/` |
| 1e | `python 01e_download_pressure_levels.py` | ERA5 500/850 hPa geopotential and temperature | `data/raw/era5_pl/` |
| 1f | `python 01f_download_ghcn.py` | NOAA GHCN-Daily station data (independent validation) | `data/raw/ghcn/` |
| 2a | `python 02a_extract_soil.py` | Provincial soil moisture series | `data/interim/soil_points.csv` |
| 2b | `python 02b_build_daily.py` | Daily variables in local time (UTC+3) | `data/interim/era5_daily.csv` |
| 2c | `python 02c_label_heatwaves.py` | Thresholds, events and prediction targets | `data/processed/` |
| 2d | `python 02d_extract_pressure.py` | Provincial and regional Z500/T850 | `data/interim/pl_daily.csv` |
| 3 | `python 03_build_features.py` | 177 features (92 local + 85 large-scale) | `data/processed/features.csv` |
| 4 | `python 04_train_models.py` | Persistence, climatology, LR, RF, HistGB, XGBoost, LightGBM | `results/metrics_*.csv`, `results/predictions_test.csv` |
| 5 | `python 05_significance.py` | Significance of model differences | `results/significance.csv` |
| 6 | `python 06_analysis.py` | Calibration, SHAP, group importance, provincial results | `results/analysis/`, `figures/` |
| 7 | `python 07_paper_figures.py` | Trend and lead-time figures | `figures/` |
| 8 | `python 08_composites.py` | Composite analysis | `results/analysis/composites.csv` |
| 9 | `python 09_sensitivity.py` | Sensitivity analysis (p95, ≥2 days, ≥4 days, alternative split) | `results/analysis/sensitivity.csv` |
| 10 | `python 10_maps.py` | Study-area and composite maps | `figures/` |
| 11 | `python 11_revision.py` | Robustness tests and common 10,000-replicate bootstrap | `results/revision/` |
| 12 | `python 12_revision_figures.py` | Robustness and group-importance figures | `figures/` |
| 13 | `python 13_station_validation.py` | Station validation | `results/revision/station_validation.csv` |
| 14 | `python 14_export_dataset.py` | Processed data package | `zenodo/` |

Download steps may take several hours depending on the CDS queue. If interrupted, rerunning the same command skips files that have already been downloaded. Each script writes a detailed log to `logs/`.

Because `results/` and `figures/` are included, the tables and figures of the manuscript can be inspected without downloading the data. Scripts `07`, `10` and `12`, and the LightGBM SHAP figure in `06`, need only the CSV files in this folder.

Figures are produced with Turkish labels by default. To produce the English figures with panel labels used in the manuscript, set `FIG_LANG=en` before running the figure scripts (PowerShell: `$env:FIG_LANG="en"`; bash: `export FIG_LANG=en`). They are written to `figures/en/`.

## Key methodological choices

- **Heatwave:** daily Tmax exceeding, on at least 3 consecutive days, the 90th percentile of Tmax in a 15-day window centred on that calendar day in 1981–2010.
- **Prediction target:** `y_k(t) = 1` if the confirmation day (third day) of an event falls within `(t, t+k]`. Only days on which no event has been confirmed at the forecast time are used as samples, so that no future information leaks into the model.
- **Time split:** training 1981–2010, validation 2011–2016, test 2017–2024. Hyperparameters and the decision threshold are selected on the validation set, and the model is retrained on training + validation data.
- **Evaluation:** the primary metric is PR-AUC. Differences are tested with a paired block bootstrap over test years (all nine provinces together): 10,000 replicates, fixed seed, the same replicates for all comparisons; Holm correction.
- **Robustness:** large-scale precursors are retested after detrending, after adding trend information to the local set, with a non-overlapping regional box and on samples with no exceedance on day t (`11_revision.py`).

Details are given in the Method section of the manuscript. The event definition, split and regional boxes can be changed in `config.yaml`.

## Data sources and licences

- **ERA5-Land and ERA5** (Hersbach et al., 2020; Muñoz-Sabater et al., 2021), Copernicus Climate Change Service (C3S) Climate Data Store, used under the Copernicus licence. *Contains modified Copernicus Climate Change Service information (1981–2024). Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.*
- **NOAA GHCN-Daily** (Menne et al., 2012), https://www.ncei.noaa.gov.
- **NASA POWER** (https://power.larc.nasa.gov). *Data were obtained from the NASA Langley Research Center (LaRC) POWER Project funded through the NASA Earth Science/Applied Science Program.*

## Licence

The code is released under the MIT licence (see `LICENSE`). The data are subject to the licences of their sources.

## Citation

If you use this code, please cite the manuscript. Citation information is given in `CITATION.cff` and will be updated when the manuscript is published.
