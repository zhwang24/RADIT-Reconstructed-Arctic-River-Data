# RADIT 数据重建代码

[English](README.md) · **简体中文**

本仓库收录论文《基于机器学习重建入北冰洋河流的流量、水温与热通量数据集》的配套代码。RADIT 覆盖 25 条注入北冰洋的河流，提供 1950–2023 年的逐日数据。

[阅读论文](https://doi.org/10.1038/s41597-025-05582-9) · [从 Zenodo 下载 RADIT v1.2](https://doi.org/10.5281/zenodo.15811422)

## 从哪里开始

| 目标 | 操作入口 |
| --- | --- |
| 使用已发布的数据 | 下载各河流的 CSV 和站点元数据。发布表包含逐日河口流量、水温和热通量。有历史观测的日期，测站流量列留空。[Zenodo 数据集](https://doi.org/10.5281/zenodo.15811422) |
| 用历史观测补齐逐日测站流量 | 按指南获取并预处理原始观测，再参照下文的合并步骤。[数据整合指南](03-observations/Data%20Integration%20Guide.pdf) |
| 重新运行数据重建流程 | 先在 Google Earth Engine 中导出 ERA5-Land 数据，再运行流量和水温重建的 Notebook。热通量在最后一个水温 Notebook 中计算。[ERA5-Land 导出脚本](01-era5-land/01%20Download%20ERA5_Land.js) · [流量重建](02-reconstruction/01%20Discharge/) · [水温重建](02-reconstruction/02%20Temperature/) |

## 运行代码

请在各 Notebook 对应的工作目录下运行，以便正确读取相对路径。原有的预处理和训练 Notebook 使用 Windows 风格的相对路径。Jupyter 环境需要安装 `numpy`、`pandas`、`scipy`、`scikit-learn`、`xgboost`、`lightgbm`、`joblib`、`matplotlib` 和 `seaborn`。观测预处理还用到 `openpyxl` 读取 Excel 文件，以及 `geopandas` 读取 GRDC 流域文件。研究所用的建模库版本见论文。

- **ERA5-Land 数据导出。** Earth Engine 脚本以 Anabar 河的 Saskylakh 站为例，分别导出测站和上游流域的 CSV。处理其他测站时，请修改脚本中的坐标和 GRDC 编号。脚本需要访问其中指定的流域数据集，也可以使用包含 `grdc_no` 字段的等效 Earth Engine 数据资产。
- **模型重建。** Python Notebook 需要 ERA5-Land 导出数据、从数字高程模型（DEM）提取的输入、预处理后的观测以及站点元数据。请按各子目录中的编号依次运行。流量重建逐条河流运行，并从工作目录名称识别河流。运行水温回归前，将预测输入放入 `02 Temperature/Data2/`，模型文件和训练数据分别放入 `02 Temperature/Model/` 和 `02 Temperature/Table/`，流量结果放入 `02-reconstruction` 下的 `Product/01 River Discharge/`。最后一个水温 Notebook 将结果写入 `Product/02 Complete/`。如需使用其他结果目录，可修改该 Notebook 中的 `path_product`。

### 合并历史测站流量

1. 按指南获取并预处理历史观测。运行观测整合 Notebook，在其 `Data/` 目录中为每个站点生成一份 CSV。[数据整合指南](03-observations/Data%20Integration%20Guide.pdf) · [观测整合 Notebook](03-observations/02%20Integration%20of%20Observational%20Datasets/01%20Merge%20Observational%20Data.ipynb)
2. 下载 `River Data.zip`，将各河流的 CSV 解压到最终合并 Notebook 旁边的 `River Data/` 文件夹。若数据放在别处，可修改 Notebook 中的 `path_radit`。仓库附带的 `RADIT/` 文件夹只包含重建日期的流量数据。[Zenodo v1.2](https://doi.org/10.5281/zenodo.15811422) · [最终合并 Notebook](03-observations/03%20Merge%20Observational%20data%20with%20RADIT/01%20Merge.ipynb)
3. 在最终合并 Notebook 所在目录运行它。代码用同一天的历史观测补齐空缺的测站流量（`Discharge_Station`）。河口流量、水温、热通量和其他字段直接从 Zenodo 发布的 CSV 取值。合并结果写入同目录下的 `Complete Dataset/`。

如果重新获取的观测文件或选中的来源有所不同，补齐的测站流量可能与论文当时使用的数值有差异。此时，同一天的测站流量和已发布的河口流量就可能基于不同版本的观测数据。

## 许可与引用

代码采用 MIT 许可证。已发布的 RADIT 数据采用 CC BY 4.0 许可证。第三方观测文件和站点元数据的使用条款以各数据提供方的说明为准。[代码许可证](LICENSE) · [数据许可证](https://doi.org/10.5281/zenodo.15811422)

使用 RADIT 时，请引用论文及实际使用的数据集版本。[论文](https://doi.org/10.1038/s41597-025-05582-9) · [RADIT v1.2](https://doi.org/10.5281/zenodo.15811422)
