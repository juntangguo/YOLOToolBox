# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置 — YOLO 工作台（Windows / CPU 版）

构建：
    python build_release.py                  # 常规构建（文件夹绿色版，无控制台窗口）
    python build_release.py --onefile        # 单文件 exe（免安装单文件）
    YOLOBOX_CONSOLE=1 pyinstaller ...        # 排错时带控制台

环境变量：
    YOLOBOX_CONSOLE=1   保留控制台窗口
    YOLOBOX_ONEFILE=1   构建单文件 exe（否则构建文件夹绿色版）

产物：
    文件夹版：dist/YOLOToolBox/YOLOToolBox.exe
    单文件版：dist/YOLOToolBox.exe
"""
import os
from pathlib import Path
from PyInstaller.utils.hooks import (collect_data_files, collect_submodules,
                                     copy_metadata)

# SPECPATH 是 spec 文件所在目录（PyInstaller 用 os.path.split 得到），
# 这里做一次兼容判断，两种语义下都能拿到项目根目录。
_here = Path(SPECPATH).resolve()
PROJ = _here.parent if _here.is_file() else _here
CONSOLE = os.environ.get("YOLOBOX_CONSOLE", "0") == "1"
# 单文件模式：把所有依赖打进 exe（启动时解压到临时目录）
ONEFILE = os.environ.get("YOLOBOX_ONEFILE", "0") == "1"

if not (PROJ / "GUI.py").exists():
    raise SystemExit(f"[spec] 项目根目录识别错误: {PROJ}")

datas = []
hiddenimports = []

# 1) 内置模型：随程序分发，避免目标机器首次运行去联网下载
model = PROJ / "yolov8n.pt"
if model.exists():
    datas.append((str(model), "."))
else:
    print("[spec] 警告：未找到 yolov8n.pt，内置模型将缺失")

# 1.5) 应用图标：窗口运行时图标（exe 图标由 EXE(icon=...) 写入）
for icon_name in ("app.ico", "app.png"):
    icon_file = PROJ / "assets" / icon_name
    if icon_file.exists():
        datas.append((str(icon_file), "assets"))

# 1.6) ultralytics 画框字体：默认由 ultralytics 联网下载，
#      必须随包分发，否则目标机器没网时画不出识别结果
font_dir = PROJ / "assets" / "fonts"
if font_dir.is_dir():
    datas.append((str(font_dir), "assets/fonts"))
else:
    print("[spec] 警告：未找到 assets/fonts，离线绘图将不可用")

# 2) ultralytics 的资源（cfg/datasets/*.yaml 等）与动态导入的子模块
datas += collect_data_files("ultralytics")
hiddenimports += collect_submodules(
    "ultralytics", filter=lambda name: ".tests" not in name
)

# 3) 包元数据：ultralytics / torch 启动时会用 importlib.metadata 做版本校验
for pkg in ("ultralytics", "torch", "torchvision"):
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass

# 4) 动态导入、静态分析扫不到的模块
hiddenimports += [
    # matplotlib：本程序不再直接用（训练页已移除），但 ultralytics 内部会用到，
    # 其后端属运行时动态选择，静态分析扫不到，故显式声明
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_qt5agg",
    "matplotlib.backends.backend_agg",
    # torch / torchvision
    "torchvision", "torchvision.ops", "torchvision.models",
    "torch._C", "torch._VF", "torch.utils.data",
    # 其他运行时按需导入
    "yaml", "requests", "psutil", "mss", "PIL.Image",
]

excludes = [
    # 其他 Qt 绑定（环境里只有 PyQt6，排除掉避免误收集）
    "PyQt5", "PySide2", "PySide6", "shiboken2", "shiboken6",
    # 用不到的重型/开发期依赖
    "tkinter", "IPython", "jupyter", "notebook", "nbformat",
    "pytest", "sphinx", "docutils", "tensorboard", "seaborn",
    "scipy", "sklearn", "onnx", "onnxruntime", "openvino",
    # polars：ultralytics 把它列为依赖，且在 to_df / to_csv / plot_labels /
    # plot_results / benchmark / read_results_csv 里有**函数内 `import polars`**
    # ——PyInstaller 的静态分析连函数内导入也会收集，于是把 polars 和它带出的
    # `_polars_runtime_32`（单包 179MB）整个打进来。这些函数本程序一个都不走
    # （训练页已删除），推理路径完全用不到，排掉可省约 20% 体积。
    "polars", "polars_runtime_32",
    # Qt 中未被使用的模块
    "PyQt6.QtQuick", "PyQt6.QtQml", "PyQt6.QtQuickWidgets",
    "PyQt6.QtMultimedia", "PyQt6.QtMultimediaWidgets",
    "PyQt6.QtWebEngineCore", "PyQt6.QtWebEngineWidgets", "PyQt6.QtWebChannel",
    "PyQt6.QtBluetooth", "PyQt6.QtNfc", "PyQt6.QtPositioning",
    "PyQt6.QtSerialPort", "PyQt6.QtSql", "PyQt6.QtTest",
    "PyQt6.QtDesigner", "PyQt6.QtHelp", "PyQt6.QtUiTools",
    "PyQt6.QtCharts", "PyQt6.QtDataVisualization", "PyQt6.Qt3DCore",
    "PyQt6.QtPdf", "PyQt6.QtPdfWidgets",
]
# 注意：**不要**排除 torch.* / torchvision.* 的子模块。torchvision 的
# __init__ 里有 `from torchvision import datasets, io, ...`，torch 也会在
# 导入期引用若干子模块；排掉会直接 ImportError，而总共只能省十几 MB，
# 收益远小于风险。

a = Analysis(
    ["GUI.py"],
    pathex=[str(PROJ)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

# ---- 精简分发包：默认剔除 CUDA / cuDNN 运行库（CPU 推理）----
# 应用所有推理调用都不指定 GPU 设备；缺少 CUDA 库时 Ultralytics 自动使用 CPU。
# 需要 GPU 推理时设置环境变量 YOLOBOX_CUDA=1 重新打包。
KEEP_CUDA = os.environ.get("YOLOBOX_CUDA", "0") == "1"
if not KEEP_CUDA:
    _CUDA_PREFIXES = (
        "torch/lib/cublas", "torch/lib/cudart", "torch/lib/cudnn",
        "torch/lib/cufft", "torch/lib/curand", "torch/lib/cusolver",
        "torch/lib/cusparse", "torch/lib/cupti", "torch/lib/c10_cuda",
        "torch/lib/caffe2_nvrtc", "torch/lib/torch_cuda", "torch/lib/nv",
        "nvidia/",
    )

    def _is_cuda_entry(entry):
        dest = entry[0].replace("\\", "/").lower()
        return dest.startswith(_CUDA_PREFIXES)

    _cuda_entries = [entry for entry in a.binaries if _is_cuda_entry(entry)]
    if _cuda_entries:
        a.binaries = [entry for entry in a.binaries if not _is_cuda_entry(entry)]
        _saved = 0
        for _entry in _cuda_entries:
            try:
                _saved += Path(_entry[1]).stat().st_size
            except OSError:
                pass
        print(f"[spec] CPU 精简：剔除 {len(_cuda_entries)} 个 CUDA 运行库"
              f"（原始约 {_saved / 1048576:.0f} MB）；设 YOLOBOX_CUDA=1 可保留 GPU 支持")

pyz = PYZ(a.pure)

_EXE_COMMON = dict(
    name="YOLOToolBox",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,                     # 不能用 UPX：会压坏 Qt / torch 的 DLL
    console=CONSOLE,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(PROJ / "assets" / "app.ico"),
)

if ONEFILE:
    # ---- 单文件模式：binaries / datas 全部塞进 EXE，不生成 COLLECT 目录 ----
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        **_EXE_COMMON,
    )
else:
    # ---- 文件夹模式：EXE 只放脚本，依赖平铺到 COLLECT 目录 ----
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        **_EXE_COMMON,
    )

    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name="YOLOToolBox",
    )
