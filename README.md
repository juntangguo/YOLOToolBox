# YOLO 工作台

一个基于 Ultralytics YOLO 的计算机视觉工具，提供智能识别、数据集标注、数据集管理一体化解决方案。

## 功能特点

### 🕵️‍♂️ 智能识别
- **多源输入支持**：图片/视频识别、摄像头实时检测、桌面屏幕捕获
- **高性能推理**：基于 Ultralytics YOLO 模型，支持自定义模型加载
- **实时可视化**：实时显示检测结果、置信度和边界框
- **灵活参数调整**：可调节置信度阈值、IOU阈值等推理参数
- **结果保存**：支持保存检测结果图像

### 📝 数据集标注
- **双格式标注**：VOC XML（像素坐标）与 YOLO TXT（归一化坐标）一键切换，
  切换后只读写对应格式的文件，互不覆盖
- **十字辅助线**：labelImg 风格，鼠标移动时显示贯穿整幅图像的横竖辅助线，
  便于把框边精准对齐目标边缘（快捷键 C 开关）
- **直观标注工具**：鼠标拖拽绘制边界框，支持拖动移动、手柄缩放
- **类别配置**：支持YAML/TXT格式类别文件，类别下拉框可搜索
- **视图操作**：支持图像滚轮缩放、右键平移和一键复位
- **标注信息管理**：实时显示和编辑标注信息（双击类别可改类）

### 🗂️ 数据集管理
- **数据源扫描**：递归扫描图片与标注，自动识别 XML / TXT
- **类别实例分布**：横向条形图展示各类别实例数，支持滚轮浏览全部
- **按类别筛选**：可搜索下拉框（输入「二化」即可命中「二化螟」），
  一键筛出包含该类别**全部图片**，并显示「N 张图 / M 个框」
- **居中聚焦查看**：选中类别后预览自动缩放并居中到该类别的标注框，
  大图（如 5472×3648）里几十像素的小目标也能看清；
  可选「全部实例（看整体）」或「单个实例（看清细节）」
- **淡化其它类别**：筛选后其余类别的框自动变淡，一眼分清目标
- **逐张浏览**：上一张 / 下一张按钮在筛选结果内翻页，显示「第 x / n 张」
- **随机抽样**：在当前筛选结果内随机抽取 N 张
- **预览**：叠加显示标注框与类别名，支持滚轮缩放 / 右键拖拽

## 技术栈

- **前端框架**：PyQt6
- **深度学习**：Ultralytics YOLO、PyTorch
- **图像处理**：OpenCV
- **屏幕捕获**：MSS
- **配置管理**：JSON（`config/user_settings.json`）

## 项目结构

```
YOLOToolBox/
├── GUI.py                 # 主界面文件
├── core/
│   ├── detection.py       # 智能识别模块
│   ├── annotation.py      # 数据集标注模块
│   ├── dataset.py         # 数据集管理模块 + 标注读写纯函数
│   ├── settings.py        # 参数持久化
│   └── utils.py           # 工具函数模块
└── README.md              # 项目说明文档
```

## 安装要求

### Python版本要求
开发环境Python版本: 3.13.9

### 依赖包
项目依赖已在 `requirements.txt` 文件中统一管理，包含以下库：
- PyQt6
- ultralytics
- opencv-python
- numpy
- mss
- torch
- PyYAML
- matplotlib（ultralytics 的间接依赖，程序本身不直接使用）

### 安装方法

#### 方法一：使用requirements.txt（推荐）
```bash
pip install -r requirements.txt
```

#### 方法二：手动安装
```bash
# 安装PyQt6
pip install PyQt6

# 安装YOLO和相关依赖
pip install ultralytics opencv-python numpy matplotlib mss torch PyYAML
```

## 使用说明

### 启动应用
```bash
python GUI.py
```

### 智能识别
1. 在左侧控制面板选择识别模式（图片/视频、摄像头、桌面）
2. 选择或加载YOLO模型
3. 调整置信度和IOU阈值
4. 点击"开始识别"按钮
5. 实时查看检测结果

### 数据集标注
1. 选择数据集目录和类别文件，并选择标注格式（VOC XML / YOLO TXT）
2. 点击"加载数据集"按钮
3. 在图像列表中选择要标注的图像
4. 选择目标类别，按 W 或点击"绘制框"进入绘制模式
5. 鼠标拖拽绘制边界框（十字辅助线帮助对齐）
6. 使用缩放和平移功能调整视图，Ctrl+S 保存

### 数据集管理
1. 点「📂 打开数据集文件夹」选择目录（含 txt 或数字名 XML 时，再点「类别名列表」加载）
2. 在「按类别筛选」里输入或选择类别（例如「二化螟」），表格只留下含该类别的图片
3. 预览会自动放大并居中到该类别的标注框；用「上一张 / 下一张」逐张过一遍
4. 想看清单个目标细节时，把「聚焦方式」切到「单个实例」；
   想看到该类全部目标时用「全部实例」
5. 需要抽查训练样本时，用「随机抽 N 张」在当前筛选结果里抽样

## 快捷键

| 快捷键 | 功能 |
|--------|------|
| W | 进入 / 退出绘制框模式 |
| A / D | 上一张 / 下一张（← → 同样可用） |
| C | 开关十字辅助线 |
| Delete | 删除选中的框 |
| Esc | 取消当前绘制 |
| Ctrl+S | 保存标注 |
| 滚轮 | 图像缩放 |
| 右键拖拽 | 图像平移 |

## 打包发布

打包脚本 `build_release.py` 必须用**打包环境 `yolo` 的解释器**运行
（它装了 PyInstaller / PyQt6 / torch）：

```bat
:: 单文件自解压 exe：dist/YOLOToolBox.exe + release/YOLOToolBox_win64_<日期>.exe
C:\Users\root\.conda\envs\yolo\python.exe build_release.py --onefile

:: 文件夹绿色版：dist/YOLOToolBox/ + release/YOLOToolBox_win64_<日期>.zip
C:\Users\root\.conda\envs\yolo\python.exe build_release.py

:: 只清理构建留下的 *_stale_* 旧产物
C:\Users\root\.conda\envs\yolo\python.exe build_release.py --purge-stale
```

> **别直接敲 `python`。** 本机 `python` 没有装、被 Windows 的「应用执行别名」占着，
> 会跳到 Microsoft Store 里并报
> `Python was not found; run without arguments to install from the Microsoft Store...`。
> 用上面那种绝对路径，或者先把 `C:\Users\root\.conda\envs\yolo` 加进 PATH。

### 单文件版是怎么做到"启动快"的

纯 PyInstaller 单文件 exe 每次启动都要把内置环境（约 890 MB、4700 多个文件）
解压到 `%TEMP%`，启动要 60~70 秒，而且**每次启动都重来一遍**。本项目改成
「自解压 + 缓存」：

```
[ 启动器 exe ][ 载荷 payload.zip ][ 40 字节页脚 ]
```

- 启动器本身很小（约 6.5 MB），秒级启动，源码在 `sfx/launcher.py`；
- 只在本机**没有该版本缓存**时才把载荷解压到
  `%LOCALAPPDATA%\YOLOToolBox\app\`，解压时显示进度条；
  版本号 = 载荷内容摘要，**内容变了才重新解压**；
- 之后每次启动直接运行缓存里的 `YOLOToolBox.exe`。

因为程序目录固定，升级时**不会清掉**你的 `config\` 设置和自己放进来的模型
文件。想彻底卸载，删掉 `%LOCALAPPDATA%\YOLOToolBox\` 即可。

| | 文件夹绿色版 | 单文件 exe（自解压） |
|---|---|---|
| 产物 | 一个目录（约 891 MB）+ zip | 单个 exe（约 311 MB） |
| 首次启动 | 10~30 秒 | 约 1 分钟（解压一次，带进度条） |
| 之后启动 | 10~30 秒 | 10~30 秒（直接用缓存，不再解压） |
| 适用 | 自己长期使用 | 发给别人、要求单文件 |

两种模式共用 `YOLOToolBox.spec`，由环境变量 `YOLOBOX_ONEFILE` 切换
（脚本会自动设置，无需手动传）。排错时可加 `YOLOBOX_CONSOLE=1` 保留控制台窗口。

单文件版还提供几个命令行开关：

```bash
YOLOToolBox.exe --sfx-info      # 查看内嵌载荷信息与缓存状态
YOLOToolBox.exe --sfx-extract   # 只解压不启动
YOLOToolBox.exe --sfx-reset     # 强制重新解压
```

自检打包结果：

```bash
YOLOToolBox.exe --selftest selftest.txt   # 期望末尾 SELFTEST OK
```

> 构建前脚本会清掉上次产物。文件数较多的目录（如 `dist/YOLOToolBox`）会改名成
> `*_stale_<时间>` 而不是直接删除，事后用 `--purge-stale` 清理即可。

## 注意事项

1. 首次使用时，请确保已安装所有依赖包
2. 桌面识别模式下，若出现无限放大问题，请尝试切换屏幕选择
3. 标注 TXT 格式时，请先加载类别文件（每行一个类别名，行号即 class_id）
4. 保存的检测结果和标注文件会写在指定目录下

## 未来改进

- [ ] 添加批量处理功能
- [ ] 支持更多YOLO模型版本
- [ ] 添加模型评估功能
- [ ] 改进数据集管理界面
- [ ] 添加更多标注工具（如多边形标注）

## 许可证

本项目采用MIT许可证，详情请参考LICENSE文件。

## 贡献

欢迎提交Issue和Pull Request来帮助改进这个项目！


