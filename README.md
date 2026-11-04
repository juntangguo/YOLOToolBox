# YOLO 工作台

基于 **PyQt6 + Ultralytics YOLO** 的桌面工具，用于目标检测、矩形框标注和数据集检查。

| 想做什么 | 使用页面 | 主要功能 |
| --- | --- | --- |
| 查看模型识别效果 | 智能识别 | 图片、MP4、摄像头、桌面识别；查看类别、置信度和检测框 |
| 制作或修改检测标注 | 数据集标注 | 编辑 VOC XML / YOLO TXT，绘制、移动、缩放、修改类别 |
| 了解数据分布、抽查标注 | 数据集管理 | 递归扫描、类别统计、按类别筛选、随机抽样、聚焦预览 |

当前界面围绕**水平矩形框目标检测**设计，不提供训练、模型评估或模型导出入口。

## 快速开始

### 直接运行 Windows 版本

如果已经拿到打包产物，在 Windows 10 / 11 64 位系统上运行：

- **文件夹版**：完整解压压缩包，双击文件夹内的 `YOLOToolBox.exe`。
- **单文件版**：双击 EXE；首次启动会解压运行环境，之后复用本机缓存。

打包版本自带 Python 运行环境、内置模型和绘图字体，无需另装 Python。

### 从源码运行

在项目根目录打开终端。依赖清单对应 **Python 3.10**，本仓库已在 Python **3.10.18** 环境验证。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe GUI.py
```

`python` 应指向已安装的 Python 3.10；若命令打开 Microsoft Store，请改用自己的 Python 安装路径。

项目附带 `yolov8n.pt`。使用自己的检测模型时，在「推理模型」中选择「自定义...」，加载本地 `.pt` 文件。选择未缓存的其他内置模型可能需要联网下载。

## 三个常用流程

### 1. 用模型识别图片或视频

1. 打开「智能识别」，选择模型，设置置信度、IoU 和跨类别去重。
2. 按下表选择输入并开始识别。
3. 在右侧查看检测框和结果表。视频可暂停、快进、快退及调整播放速度。
4. 点击「保存结果」，保存图片或视频、摄像头、桌面的当前帧；有检测目标时会额外保存同名 JSON，包含类别、置信度及像素框坐标。

| 输入 | 操作 |
| --- | --- |
| 单张图片 / MP4 | 「选择识别文件」→「开始识别」 |
| 图片文件夹 | 「选择图片文件夹」，自动识别第一张；点击列表或上一张 / 下一张继续查看 |
| 摄像头 / 桌面 | 切换对应模式→「开始识别」；桌面可选屏幕，摄像头使用默认设备 `0` |

图片文件夹只读取**当前层**，按张浏览和识别。整段视频导出尚未实现。

### 2. 绘制或修改标注

1. 打开「数据集标注」，选择数据集目录和类别文件。
2. 选择标注格式：`VOC XML` 或 `YOLO TXT`，点击「加载数据集」。
3. 选择图片和当前类别，按 `W` 进入绘制模式，按住鼠标左键拖出检测框。
4. 绘制完成后自动返回浏览模式：点击框可移动，拖动手柄可缩放，双击框可修改类别。
5. 按 `Ctrl+S` 保存，再切换到下一张。

左侧候选类别支持点击或按 `1～9` 选择。画布上方显示当前倍率，可切换「适应窗口」或「1:1」原始像素查看。滚轮缩放，右键拖动平移，`C` 切换十字辅助线。

**切换格式会重新读取对应的标注文件，不会把 XML 转为 TXT 或把 TXT 转为 XML。** 两种格式分别保存。

关闭窗口、重载数据集或更换类别文件前，会询问是否保存修改；取消或保存失败时保留当前编辑。修复说明和验证范围见[审查修复记录](docs/CODE_REVIEW.md)。

### 3. 统计和抽查数据集

1. 打开「数据集管理」，点击「打开数据集文件夹」，递归扫描图片和标注。
2. 对 YOLO TXT 或数字类别名 XML，加载类别名列表，将数字 ID 显示为类别名称。
3. 在「按类别筛选」中选择类别，逐张查看；预览可聚焦该类全部框，或只聚焦其中最大的框。
4. 随机抽查当前筛选结果。类别分布预览展示实例最多的 5 类，点击「全部类别」查看完整的框数和图片数。

此页面只读源数据。扫描会检查检测 TXT 的列数与坐标，无效标注单独提示，不计入实例与空标。统计适合了解分布和人工抽查，训练前仍需检查类别映射、图片质量与数据划分。

## 数据格式与目录

### 类别文件

支持以下两种常用写法，类别 ID **从 0 开始**。标注页还支持 `.yml`；管理页请选择 `.yaml` 或 `.txt`。

`classes.txt`：每行一个类别，第一行对应 ID `0`。

```text
person
helmet
```

`data.yaml`：读取其中的 `names`，支持列表或从 `0` 开始连续编号的字典。

```yaml
names:
  0: person
  1: helmet
```

### 图片与标注配对

支持图片与同名标注放在同一目录，也支持 `images` / `labels` 对应目录：

```text
dataset/
├── data.yaml
├── images/
│   ├── train/001.jpg
│   └── val/002.jpg
└── labels/
    ├── train/001.txt
    └── val/002.txt
```

- 图片和标注文件主名一致，例如 `001.jpg` ↔ `001.txt`。
- 标注页只查找当前选中的格式；管理页先找图片同目录的 XML、TXT，再查找 `images` 对应的 `labels` 目录。
- 保存时优先写回已找到的标注文件。新建 `images` 布局中的标注时，自动创建对应 `labels` 子目录。
- YOLO TXT 每行是 `class_id cx cy width height`，坐标按图片宽高归一化。分割、姿态和旋转框 TXT 不适用；标注页会拒绝用检测框格式覆盖无法完整解析的标注。

### 图片格式

| 入口 | 支持格式 |
| --- | --- |
| 识别：单文件选择 | PNG、JPG、JPEG；视频为 MP4 |
| 识别：图片文件夹 | PNG、JPG、JPEG、BMP、WebP、TIF、TIFF |
| 数据集标注 | JPG、JPEG、PNG、BMP、TIFF |
| 数据集管理 | JPG、JPEG、PNG、BMP、WebP、TIF、TIFF |

### 标注快捷键

在标注画布获得焦点时使用：

| 操作 | 快捷键 / 鼠标 |
| --- | --- |
| 开始 / 退出绘制框 | `W` |
| 上一张 / 下一张 | `A` / `D`，或 `←` / `→` |
| 切换候选类别 | `1～9` |
| 沿用选中框的类别，供后续绘制使用 | `R` |
| 开关十字辅助线 | `C` |
| 修改单个框的类别 | 双击框 |
| 删除选中框 | `Delete` |
| 取消当前绘制 | `Esc` |
| 保存标注 | `Ctrl+S` |
| 缩放 / 平移 | 滚轮 / 右键拖动 |

## 开发与打包

### 代码导航

```text
GUI.py                   主窗口、页面组装、退出处理、自检入口
core/
├── detection.py         模型加载、图片推理、视频及实时输入
├── annotation.py        标注编辑、类别选择、XML / TXT 保存
├── dataset.py           标注定位与解析、数据集扫描、统计预览
├── settings.py          配置持久化、资源路径查找
├── utils.py             图像读写、缩放画布、加载提示、字体部署
└── theme.py             界面配色与样式
assets/                  图标、绘图字体
config/                  本地配置（JSON 不提交到仓库）
scripts/                 独立的数据处理脚本
sfx/launcher.py          单文件版解压和启动
build_release.py         构建及生成分发包
YOLOToolBox.spec         PyInstaller 配置
tests/                   故障回归测试（标准库 unittest + 离屏 Qt）
docs/CODE_REVIEW.md      审查问题的修复说明与验证范围
```

`scripts/` 不参与 GUI 的日常流程。部分脚本含本机路径，并会移动、删除或覆盖文件，运行前应检查路径和处理逻辑，先使用数据副本。

### 构建 Windows 版本

在已安装运行依赖的环境中安装 PyInstaller；下面命令均在项目根目录执行。

构建脚本会隔离 DLL 搜索路径，仅使用 Windows 系统目录和当前 Python 环境，避免其他工具的同名运行库混入程序。

```powershell
python -m pip install pyinstaller==6.22.2
python build_release.py             # 文件夹版
python build_release.py --onefile   # 单文件自解压版
```

如果使用上文创建的虚拟环境，将 `python` 替换为 `.\.venv\Scripts\python.exe`。

| 模式 | 本地产物 | 分发产物 |
| --- | --- | --- |
| 文件夹版 | `dist/YOLOToolBox/YOLOToolBox.exe` 及整个目录 | `release/YOLOToolBox_win64_<日期>.zip` |
| 单文件版 | `dist/YOLOToolBox.exe` | `release/YOLOToolBox_win64_<日期>.exe` |

单文件版将程序解压到 `%LOCALAPPDATA%\YOLOToolBox\app\`，按载荷摘要判断是否需要更新。构建时旧产物可能改名为 `*_stale_*`，确认不再需要后可用 `python build_release.py --purge-stale` 清理。

### 自检与排错

```powershell
python GUI.py --selftest selftest.txt
.\dist\YOLOToolBox\YOLOToolBox.exe --selftest selftest.txt
```

自检报告应包含 `model_loaded = True`、`inference = OK` 和末尾的 `SELFTEST OK`。这验证启动、内置模型推理和绘图链路，不覆盖标注保存或真实摄像头操作。

配置默认保存在程序目录的 `config/user_settings.json`；目录不可写时回落到 `%APPDATA%\YOLOToolBox\config\user_settings.json`。其中保存模型路径、识别参数和上次使用的数据路径。

启动异常可查看程序目录的 `crash_log.txt`；单文件版另有 `%LOCALAPPDATA%\YOLOToolBox\launcher.log`。需要查看构建后程序的控制台输出时，在 PowerShell 设置 `$env:YOLOBOX_CONSOLE = "1"` 后重新构建。

### 运行回归测试

```powershell
python -m unittest discover -s tests -t . -v
```

测试覆盖未保存标注保护、保存失败、标签路径与格式、推理退出、解压锁恢复及图片/XML 配对。测试使用临时目录和离屏界面，配置与个人数据隔离。

## 许可证

仓库许可证见 [LICENSE](LICENSE)。


