# RADIT reconstruction code

**English** · [简体中文](README.zh-CN.md)

This repository contains the code accompanying *A Machine Learning-Reconstructed Dataset of River Discharge, Temperature, and Heat Flux into the Arctic Ocean*. RADIT covers 25 Arctic-draining rivers at daily resolution from 1950 to 2023.

[Read the paper](https://doi.org/10.1038/s41597-025-05582-9) · [Download RADIT v1.2 from Zenodo](https://doi.org/10.5281/zenodo.15811422)

## Where to start

| Goal | Start here |
| --- | --- |
| Use the published data | Download the river CSVs and station metadata from [Zenodo](https://doi.org/10.5281/zenodo.15811422). The published tables include daily river-mouth discharge, water temperature, and heat flux. Station discharge is blank on observation days. |
| Restore daily station discharge with historical observations | Use the [Data Integration Guide](03-observations/Data%20Integration%20Guide.pdf) to obtain and process the source observations, then follow the merge steps below. |
| Rerun the reconstruction | Start with the [ERA5-Land export script](01-era5-land/01%20Download%20ERA5_Land.js) in Google Earth Engine, then use the [discharge](02-reconstruction/01%20Discharge/) and [temperature](02-reconstruction/02%20Temperature/) notebooks. Heat flux is calculated in the final temperature notebook. |

## Running the code

Run notebooks from their working directories so their relative paths resolve correctly. The original preprocessing and training notebooks use Windows-style relative paths. Use a Jupyter environment with `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `lightgbm`, `joblib`, `matplotlib`, and `seaborn`. The observation preprocessing also uses `openpyxl` for Excel files and `geopandas` for GRDC basin files. The paper records the model library versions used in the study.

- **ERA5-Land.** The Earth Engine script is configured for Anabar at Saskylakh and exports station and basin CSVs. To use another station, set its coordinates and GRDC identifier in the script. The script expects access to the basin feature collection specified there, or an equivalent Earth Engine asset with a `grdc_no` field.
- **Model reconstruction.** The Python notebooks expect ERA5-Land exports, DEM-derived inputs, prepared observations, and station metadata. Follow the numbered notebooks within each subfolder. The discharge notebooks work one river at a time and infer the river from the working directory name. Before running regression, place the prediction inputs in `02 Temperature/Data2/`, the model and training files in `02 Temperature/Model/` and `02 Temperature/Table/`, and the river discharge outputs in `Product/01 River Discharge/` under `02-reconstruction/`. The final temperature notebook writes to `Product/02 Complete/`. Set `path_product` in that notebook to use another product directory.

### Merge historical station discharge

1. Obtain and preprocess the historical observations using the [Data Integration Guide](03-observations/Data%20Integration%20Guide.pdf). Run the [observation integration notebook](03-observations/02%20Integration%20of%20Observational%20Datasets/01%20Merge%20Observational%20Data.ipynb) to write one CSV per station to its `Data/` directory.
2. Download `River Data.zip` from [Zenodo v1.2](https://doi.org/10.5281/zenodo.15811422) and extract the river CSVs into a folder named `River Data/` beside the [final merge notebook](03-observations/03%20Merge%20Observational%20data%20with%20RADIT/01%20Merge.ipynb). Set `path_radit` in that notebook if the CSVs are stored elsewhere. The bundled `RADIT/` folder contains a discharge-only subset for reconstructed dates.
3. Run the final merge notebook from its directory. It fills blank `Discharge_Station` values with historical observations for the same date. It copies river-mouth discharge, water temperature, heat flux, and all other fields directly from the Zenodo CSVs. The output CSVs go to `Complete Dataset/` beside the notebook.

Rerunning the observation integration can yield different station discharge values if the input files or selected sources differ. In that case, the restored station discharge and the published river-mouth discharge for the same date can reflect different versions of the observations.

## License and citation

The code is available under the [MIT License](LICENSE). The published RADIT data are available under [CC BY 4.0](https://doi.org/10.5281/zenodo.15811422). Consult the respective providers for terms covering third-party observation files and station metadata.

If you use RADIT, cite the [paper](https://doi.org/10.1038/s41597-025-05582-9) and the [dataset version](https://doi.org/10.5281/zenodo.15811422) you used.
