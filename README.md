# magiclib

面向陶器与材料研究的 Python 工具库，包含实验数据读写、曲线及统计图、陶器数据库查询、文档处理和光谱预处理。

| 模块 | 用途 |
| --- | --- |
| `general` | TXT / Excel / JSON 读写、DataFrame 处理、曲线平滑与基础绘图 |
| `grapher` | 统计图、拟合、专题绘图 |
| `projector` / `performer` | XRD、Raman、XRF 等实验数据流程 / PyQt5 界面 |
| `potter` | 陶器数据库读写、浏览与比较 |
| `learny` | 光谱预处理、训练与评价 |
| `author` / `generator` / `inspector` | 文档与文本 / API 及多媒体工具 / 辅助检查 |

## 从源码使用

保留现有的 `magiclib/` 目录名，把它的**上一级目录**加入 `PYTHONPATH`，或在上一级目录启动 Python。不需要安装仓库外的本机项目。下面用 Python 3.12 环境演示；在 `magiclib/` 目录里可以安装核心读写与测试所需的依赖：

```bash
python3 -m pip install numpy pandas scipy matplotlib seaborn pillow chardet natsort sympy PyPDF2 openpyxl scikit-learn joblib pytest
export PYTHONPATH="$(dirname "$PWD")${PYTHONPATH:+:$PYTHONPATH}"
```

`requirements.txt` 保留原项目较完整的版本清单；它不是最小依赖集，也未在所有系统上重新验证。按功能安装额外依赖：

- 普通绘图：`joypy`；地图另外需要 `geopandas`、`rasterio` 和底图数据，用 `plot_map(map_path=...)` 指定数据目录。
- 专题实验和陶器模块：需要 `python-docx`、`tqdm`、`prettytable`。元素图 OCR 另需 `pytesseract`、`tabulate` 和系统上的 Tesseract；桌面界面另需 `PyQt5`。
- 文档和生成模块：按需安装 `python-docx`、`requests`、`pdfplumber`、`tqdm`；离线翻译另需 `argostranslate` 及对应语言模型。语音只保存时不需要解码；播放依赖平台及音频组件，目前不提供 macOS 自动播放。
- 数据库方法默认查找库目录旁的 `Database/`。数据库、仪器原始文件、地图数据和 API 凭据均不随代码提供。

## 示例

```python
from magiclib.general import Manager

reader = Manager()
curves = reader.read_txt("sample.txt", x_label="波数", y_label="强度")
print(curves["sample"].head())
```

- TXT 默认将连续空格或制表符视为列分隔，忽略不以数字开头的表头和说明。仪器使用其他格式时，可显式传入 `delimiter`（正则）与 `columns_txt`（从 0 开始的列位置）。没有数据行会报出文件名。
- `read_txt()` 和 `read_excel()` 接受文件或目录；目录模式可用 `file_pattern` 过滤文件名。字典键为去掉最后一个扩展名的文件名。Excel 保留旧版行为：返回表格的行号从 0 开始。
- TXT / Excel / JSON 的 `update_to=True` 也可用于首次读取。已有同名键仍会覆盖，其他样品保留。
- 光谱表第一列是标签，其余是数值。SG、SNV、MSC 的结果保留原行索引；SNV 和 MSC 遇到无法标准化的平坦谱或接近零的拟合斜率时会明确报错，不再静默产生无效值。SG 默认窗口为 15，光谱点少于 15 时可用 `sg_smooth(window_length=...)` 指定较短的窗口。

## 回归测试

在库根目录执行。测试以临时合成表格、临时文件和模拟 HTTP 响应运行，不访问真实数据库或外部 API。覆盖完整测试还需 `joypy`、`python-docx`、`requests`、`pdfplumber`、`tqdm` 和 `prettytable`。

```bash
MPLBACKEND=Agg PYTHONPATH="$(dirname "$PWD")${PYTHONPATH:+:$PYTHONPATH}" python3 -m pytest -q tests
```

`import magiclib` 不再全局忽略其他代码发出的 pandas 或 SciPy 警告。
