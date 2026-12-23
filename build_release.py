# -*- coding: utf-8 -*-
"""一键打包：把 YOLO 工作台构建成 Windows 绿色版 / 单文件免安装 exe

用法（在项目根目录下执行）：
    C:\\Users\\root\\.conda\\envs\\yolo\\python.exe build_release.py
    C:\\Users\\root\\.conda\\envs\\yolo\\python.exe build_release.py --onefile
    C:\\Users\\root\\.conda\\envs\\yolo\\python.exe build_release.py --onefile --sfx-repack
    C:\\Users\\root\\.conda\\envs\\yolo\\python.exe build_release.py --purge-stale

  --onefile        单文件免安装 exe（自解压）；用户默认要这个
  --sfx-repack     复用已有 dist/ 与 build_sfx/payload.zip，只重新拼接 exe
                   （改了 sfx/launcher.py 时能省掉 10 分钟的主程序构建）
  --purge-stale    删掉历史遗留的 *_stale_* 目录（见下方"关于旧产物"）

排错（保留控制台窗口，能看到启动报错）：
    set YOLOBOX_CONSOLE=1
    python build_release.py

体积（默认 CPU 精简版）：
    默认在 spec 中剔除 CUDA / cuDNN 运行库，单文件版约 295MB、载荷约 284MB。
    需要 GPU 推理时先设置 YOLOBOX_CUDA=1 再打包（体积恢复到约 2GB）。

产物：
    文件夹版：dist/YOLOToolBox/                      绿色版本体，双击 YOLOToolBox.exe 运行
             release/YOLOToolBox_win64_<日期>.zip   发给别人的压缩包
    单文件版：dist/YOLOToolBox.exe                   自解压单文件，双击即用
             release/YOLOToolBox_win64_<日期>.exe   发给别人的单个 exe

单文件版是怎么做到"启动快"的
--------------------------------------------------------------
纯 PyInstaller 单文件 exe 每次启动都要把内置环境（CPU 精简版约 760MB / 4100 个文件）
解压到 %TEMP%，启动 60~70 秒且每次都重来。这里改成"自解压 + 缓存"：

    [ 启动器 exe ][ 载荷 payload.zip ][ 40 字节页脚 ]
         ↑ 极小（约 15MB，秒级启动）      ↑ 绿色版整包

启动器只在「首次运行」或「载荷内容变了」时把载荷解压到
%LOCALAPPDATA%\\YOLOToolBox\\app\\，之后直接启动里面的 YOLOToolBox.exe。
对外依旧只有一个 exe 文件，但第二次以后启动就是绿色版的速度。

关于旧产物
--------------------------------------------------------------
构建前脚本会清掉上次的产物。**大规模删除在本机 AI 沙箱里会被拦截，并
直接打断当前进程**，所以对"文件数超过 40 的目录"脚本不删除、只改名成
`*_stale_<时间>`（改名是原子操作，不受拦截）。想清掉这些目录，直接在
命令行里执行（那里没有拦截）：

    "C:\\Users\\root\\.conda\\envs\\yolo\\python.exe" build_release.py --purge-stale

注意：**不要直接敲 `python`** —— 本机的 `python` 被 Windows「应用执行
别名」占着，会跳 Microsoft Store 并报 "Python was not found"。永远用上面
那个绝对路径，或者先把 `C:\\Users\\root\\.conda\\envs\\yolo` 加进 PATH。
"""
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

PROJ = Path(__file__).resolve().parent
BUILD = PROJ / "build"                          # 主程序 PyInstaller 工作目录
DIST = PROJ / "dist" / "YOLOToolBox"            # 文件夹版输出目录
DIST_EXE = PROJ / "dist" / "YOLOToolBox.exe"    # 单文件版输出（自解压 exe）
RELEASE = PROJ / "release"

# ---- 自解压（SFX）相关 ----
SFX_SRC = PROJ / "sfx" / "launcher.py"
SFX_BUILD = PROJ / "build_sfx"                  # 启动器构建目录（含载荷压缩包）
SFX_WORK = SFX_BUILD / "work"
SFX_LAUNCHER_DIST = SFX_BUILD / "launcher_dist"
PAYLOAD = SFX_BUILD / "payload.zip"
LAUNCHER_EXE_NAME = "YOLOToolBoxLauncher"
FOOTER_FMT = "<8sQQ16s"
FOOTER_MAGIC = b"YOLOBOX!"

ONEFILE = ("--onefile" in sys.argv) or os.environ.get("YOLOBOX_ONEFILE") == "1"
# 只重新拼接 exe（复用已有的 dist/ 与 payload.zip），用于快速迭代启动器
SFX_REPACK = "--sfx-repack" in sys.argv
# 只清理历史遗留的 *_stale_* 产物
PURGE = "--purge-stale" in sys.argv


README = r"""YOLO 工作台 — 使用说明（文件夹版）
================================================================

一、启动
完整解压压缩包，双击文件夹内的 YOLOToolBox.exe。
适用 Windows 10 / 11 64 位，无需另装 Python。
程序自带 yolov8n.pt；自己的检测模型可在「推理模型」中选择「自定义...」加载。

二、四个页面怎么用
智能识别：选择图片、MP4、摄像头或桌面，设置模型和阈值，开始识别。
  图片文件夹只读取当前层，点击列表或上一张 / 下一张逐张识别。
  「保存结果」保存图片或视频、摄像头、桌面的当前帧；有检测目标时，
  同时保存同名 JSON（类别、置信度及像素框坐标）。不提供批量导出或整段视频导出。
数据集标注：选择数据集目录、类别文件和 VOC XML / YOLO TXT 格式后加载。
  W 绘制框，双击框改类别，Delete 删除，Ctrl+S 保存；滚轮缩放，右键平移。
  格式选择只读写对应文件，不做 XML 与 TXT 转换。
  TXT 类别 ID 从 0 开始；classes.txt 每行一个类别，也可加载 YAML 的 names。
  「模型预测」：选择 .pt 并加载，对当前图预测，新框追加到图上并写入标签文件
  （同类别且与现有框重叠度 IoU≥0.85 的预测跳过）；Ctrl+Z 或「撤销」按钮撤销上一步。
分割标注：Labelme 逐点多边形，W 绘制，右键 / 双击 / 回车 / 点首点闭合，
  Ctrl+左键在边上插点，Delete 删点或删块，Ctrl+S 保存同名 .json（shape_type=polygon）。
  左侧「模型预测」选择 .pt 后把预测多边形写入 JSON；Ctrl+Z 撤销上一步
  （Backspace 仍用于撤销绘制中的上一个顶点）。
旋转框标注：X-AnyLabeling 旋转框（rotation），W 拖出初始框，Esc 取消选中；左键点选后拖动移动，
  拖 8 个手柄缩放，双击改类别，Delete 删除，Ctrl+S 保存同名 .json（旋转框 JSON）。
  旋转快捷键（先点选旋转框，小幅度 1°、大幅度 5°）：
  Z 逆时针 5°（大幅），X 逆时针 1°（小幅），C 顺时针 1°（小幅），V 顺时针 5°（大幅）；
  选中框时 C 为顺时针旋转 1°，未选中框时 C 仍为十字线开关（H 始终可开关十字线）；
  Ctrl+Z 撤销上一步。
  本页只读写 X-AnyLabeling rotation JSON；遇到 polygon / rectangle 等其它图形会判为无效并禁止保存。

三、数据保护
图片与标注主名要一致，可同目录存放，也可使用对应的 images / labels 目录。
关闭、重载或更换类别文件前会询问是否保存；取消或保存失败时保留当前编辑。
无法完整解析的标注不会被检测框格式直接覆盖（JSON 与 OBB 页同样禁止覆盖）。
三个标注页都支持 Ctrl+Z 撤销上一次动作（最多 60 步）。
重要数据请先备份。当前界面用于水平矩形框检测、多边形分割与旋转框标注，
没有训练、评估或模型导出入口。

四、配置与排错
配置：程序目录的 config/user_settings.json，记住模型、参数和上次的数据路径。
目录不可写时，改存 %APPDATA%\YOLOToolBox\config\user_settings.json。
程序日志：程序目录的 crash_log.txt。
文件夹版直接使用本目录，不需要单文件版的解压缓存。

自检：在程序文件夹打开 PowerShell，执行：
  $report = Join-Path $env:TEMP "YOLOToolBox_selftest.txt"
  .\YOLOToolBox.exe --selftest $report
报告应有 model_loaded = True、inference = OK，末尾为 SELFTEST OK。
自检验证启动、内置模型推理和绘图；不覆盖真实摄像头或标注保存操作。
"""


ONE_FILE_README = r"""YOLO 工作台 — 使用说明（单文件版）
================================================================

一、启动
双击 YOLOToolBox.exe，适用 Windows 10 / 11 64 位，无需另装 Python。
首次启动会显示解压进度；之后复用本机缓存，载荷版本变化时自动更新。
程序自带 yolov8n.pt；自己的检测模型可在「推理模型」中选择「自定义...」加载。

二、四个页面怎么用
智能识别：选择图片、MP4、摄像头或桌面，设置模型和阈值，开始识别。
  图片文件夹只读取当前层，点击列表或上一张 / 下一张逐张识别。
  「保存结果」保存图片或视频、摄像头、桌面的当前帧；有检测目标时，
  同时保存同名 JSON（类别、置信度及像素框坐标）。不提供批量导出或整段视频导出。
数据集标注：选择数据集目录、类别文件和 VOC XML / YOLO TXT 格式后加载。
  W 绘制框，双击框改类别，Delete 删除，Ctrl+S 保存；滚轮缩放，右键平移。
  格式选择只读写对应文件，不做 XML 与 TXT 转换。
  TXT 类别 ID 从 0 开始；classes.txt 每行一个类别，也可加载 YAML 的 names。
  「模型预测」：选择 .pt 并加载，对当前图预测，新框追加到图上并写入标签文件
  （同类别且与现有框重叠度 IoU≥0.85 的预测跳过）；Ctrl+Z 或「撤销」按钮撤销上一步。
分割标注：Labelme 逐点多边形，W 绘制，右键 / 双击 / 回车 / 点首点闭合，
  Ctrl+左键在边上插点，Delete 删点或删块，Ctrl+S 保存同名 .json（shape_type=polygon）。
  左侧「模型预测」选择 .pt 后把预测多边形写入 JSON；Ctrl+Z 撤销上一步
  （Backspace 仍用于撤销绘制中的上一个顶点）。
旋转框标注：X-AnyLabeling 旋转框（rotation），W 拖出初始框，Esc 取消选中；左键点选后拖动移动，
  拖 8 个手柄缩放，双击改类别，Delete 删除，Ctrl+S 保存同名 .json（旋转框 JSON）。
  旋转快捷键（先点选旋转框，小幅度 1°、大幅度 5°）：
  Z 逆时针 5°（大幅），X 逆时针 1°（小幅），C 顺时针 1°（小幅），V 顺时针 5°（大幅）；
  选中框时 C 为顺时针旋转 1°，未选中框时 C 仍为十字线开关（H 始终可开关十字线）；
  Ctrl+Z 撤销上一步。
  本页只读写 X-AnyLabeling rotation JSON；遇到 polygon / rectangle 等其它图形会判为无效并禁止保存。

三、数据保护
图片与标注主名要一致，可同目录存放，也可使用对应的 images / labels 目录。
关闭、重载或更换类别文件前会询问是否保存；取消或保存失败时保留当前编辑。
无法完整解析的标注不会被检测框格式直接覆盖（JSON 与 OBB 页同样禁止覆盖）。
三个标注页都支持 Ctrl+Z 撤销上一次动作（最多 60 步）。
重要数据请先备份。当前界面用于水平矩形框检测、多边形分割与旋转框标注，
没有训练、评估或模型导出入口。

四、缓存、配置与排错
程序缓存：%LOCALAPPDATA%\YOLOToolBox\app\
配置：缓存内的 config/user_settings.json，记住模型、参数和上次的数据路径。
目录不可写时，改存 %APPDATA%\YOLOToolBox\config\user_settings.json。
启动器日志：%LOCALAPPDATA%\YOLOToolBox\launcher.log
程序日志：%LOCALAPPDATA%\YOLOToolBox\app\crash_log.txt
更新以覆盖方式解压，保留配置和用户额外放入的模型；删除缓存前请备份这些文件。

在 EXE 所在文件夹打开 PowerShell，可执行：
  .\YOLOToolBox.exe --sfx-info      查看载荷和缓存状态（同时写入启动器日志）
  .\YOLOToolBox.exe --sfx-extract   只解压，不启动主程序
  .\YOLOToolBox.exe --sfx-reset     强制重新解压并启动
解压使用进程锁；意外退出后重新运行即可恢复，不需要手动删除锁文件。

自检使用绝对报告路径，便于在缓存目录外查找：
  $report = Join-Path $env:TEMP "YOLOToolBox_selftest.txt"
  .\YOLOToolBox.exe --selftest $report
报告应有 model_loaded = True、inference = OK，末尾为 SELFTEST OK。
自检验证启动、内置模型推理和绘图；不覆盖真实摄像头或标注保存操作。
"""


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def human(n):
    return f"{n / 1048576:,.0f} MB"


def build_environment(environ=None, *, prefix=None, base_prefix=None):
    """只让 PyInstaller 从 Windows 和当前 Python 环境查找 DLL。

    继承整份 PATH 会把 Poppler 等外部工具的同名 DLL 收进包里。
    系统目录优先，Python/Conda 的 DLL、Library/bin 仍保留供 ffi/Tcl/Tk 使用；
    虚拟环境还需保留基础解释器目录。此函数不修改当前进程的环境。
    """
    env = dict(os.environ if environ is None else environ)
    if sys.platform != 'win32':
        return env

    def get_variable(name):
        return next((value for key, value in env.items() if key.upper() == name), None)

    system_root = get_variable('SYSTEMROOT') or get_variable('WINDIR')
    if not system_root:
        raise RuntimeError('无法确定 Windows 系统目录：缺少 SystemRoot / WINDIR')
    system_root = Path(system_root)
    paths = [system_root / 'System32', system_root]
    for location in (prefix or sys.prefix, base_prefix or sys.base_prefix):
        location = Path(location)
        paths.extend((location, location / 'Library' / 'bin',
                      location / 'DLLs', location / 'Scripts'))

    # 不接受外部 Python/Qt 搜索目录；其余构建开关和运行时隔离设置照常保留。
    remove = {'PATH', 'PYTHONPATH', 'PYTHONHOME', 'QT_PLUGIN_PATH',
              'QML_IMPORT_PATH', 'QML2_IMPORT_PATH'}
    env = {key: value for key, value in env.items() if key.upper() not in remove}
    unique = {}
    for path in paths:
        unique.setdefault(os.path.normcase(os.path.normpath(str(path))), str(path))
    env['PATH'] = os.pathsep.join(unique.values())
    return env


def replace_with_retry(src: Path, dst: Path, tries: int = 8, delay: float = 1.5):
    """把 src 改名/覆盖到 dst，遇到「拒绝访问」重试。

    Windows 上刚写完的大文件（几百 MB 的 payload.zip）常被 Defender 实时扫描
    或索引服务**短暂持有句柄**，这时 `Path.replace` 会报
    `PermissionError: [WinError 5] 拒绝访问`（实测在 273MB 的载荷上必现一次），
    而文件内容其实完好。退避重试几次通常就过了；再不行就删掉目标再改名，
    最后退回 shutil.move(cover)。全程不做批量删除，不触碰沙箱删除额度。
    """
    last = None
    for i in range(tries):
        try:
            src.replace(dst)
            return
        except OSError as e:          # PermissionError 是 OSError 子类
            last = e
            time.sleep(delay)
    try:
        if dst.exists():
            dst.unlink()              # 单个文件，不是批量删除
        src.replace(dst)
        return
    except OSError as e:
        last = e
    try:
        shutil.move(str(src), str(dst))
        return
    except OSError:
        raise last


# 同一次运行里只提示一次"怎么清理旧产物"
_hinted = {"stale": False}


def prepare_output(p: Path, stamp: str):
    """把上次产物挪走。

    **一律改名，绝不删除。** 原因：本机（AI 沙箱）对批量删除有拦截，且是
    「按轮次累计删除条目数」的额度制 —— 一轮内删够 N 个之后，后续任何删除
    都会直接打断当前进程（不是抛异常，try/except 接不住），并打印
    `[safe-delete][SAFE_DELETE_BULK_CONFIRM_REQUIRED]`。改名是原子的、
    不受拦截，所以整个构建流程做到零删除。
    代价是留下 `*_stale_*` 目录，在普通终端里用
    `python build_release.py --purge-stale` 清理（那里没有拦截）。
    """
    if not p.exists():
        return
    stale = p.with_name(f"{p.name}_stale_{stamp}")
    i = 0
    while stale.exists():
        i += 1
        stale = p.with_name(f"{p.name}_stale_{stamp}_{i}")
    try:
        p.rename(stale)
        kind = "文件" if stale.is_file() else "目录"
        print(f"  [清理] 旧{kind}已改名为 {stale.name}")
        if not _hinted["stale"]:
            _hinted["stale"] = True
            print(f"         清掉这些旧产物：\"{sys.executable}\" "
                  f"{Path(__file__).name} --purge-stale")
    except Exception as e:
        print(f"  [警告] 无法挪走 {p}: {e}")


def purge_stale():
    """删掉所有 *_stale_* 目录 / 文件（在普通终端里执行，沙箱会拦）"""
    targets = []
    for base in (PROJ, PROJ / "dist"):
        if not base.is_dir():
            continue
        for p in base.iterdir():
            if "_stale_" in p.name:
                targets.append(p)
    if not targets:
        print("没有需要清理的陈旧产物。")
        return 0
    total = 0
    for p in targets:
        try:
            if p.is_file():
                total += p.stat().st_size
                p.unlink()
            else:
                total += sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
                shutil.rmtree(p)
            print(f"  已删除 {p.relative_to(PROJ)}")
        except Exception as e:
            print(f"  [失败] {p.relative_to(PROJ)}: {e}")
    print(f"\n共释放约 {human(total)}")
    return 0


def run_spec_build(env):
    """按 YOLOToolBox.spec 构建主程序。

    注意：spec 模式下 PyInstaller 只接受少量命令行参数，--workpath /
    --distpath / --specpath 都可能被拒绝，所以这里保持最简调用，
    输出位置固定为 ./build 与 ./dist（构建前已清空）。
    """
    cmd = [sys.executable, "-m", "PyInstaller", "YOLOToolBox.spec",
           "--noconfirm", "--log-level=WARN"]
    print("\n执行: " + " ".join(cmd) + "\n", flush=True)
    return subprocess.run(cmd, cwd=str(PROJ), env=env).returncode


def run_launcher_build(env):
    """构建启动器脚本（普通 .py 构建，可自由指定路径）"""
    for d in (SFX_WORK, SFX_LAUNCHER_DIST):
        prepare_output(d, datetime.now().strftime("%H%M%S"))
    cmd = [sys.executable, "-m", "PyInstaller",
           "--onefile", "--noconsole", "--name", LAUNCHER_EXE_NAME,
           "--icon", str(PROJ / "assets" / "app.ico"),
           "--exclude-module", "PyQt6", "--exclude-module", "PyQt5",
           "--exclude-module", "PySide2", "--exclude-module", "PySide6",
           "--exclude-module", "numpy", "--exclude-module", "torch",
           "--exclude-module", "cv2", "--exclude-module", "ultralytics",
           "--exclude-module", "matplotlib", "--exclude-module", "scipy",
           "--exclude-module", "pandas", "--exclude-module", "PIL",
           "--noconfirm", "--log-level=WARN",
           "--workpath", str(SFX_WORK),
           "--distpath", str(SFX_LAUNCHER_DIST),
           "--specpath", str(SFX_BUILD),
           str(SFX_SRC)]
    print("\n执行: " + " ".join(cmd) + "\n", flush=True)
    return subprocess.run(cmd, cwd=str(PROJ), env=env).returncode


def make_payload(src_dir: Path, out_zip: Path):
    """把绿色版目录压成载荷包（包内不含顶层目录名，解压即得程序本体）"""
    print(f"\n压缩载荷（{src_dir.name} → payload.zip，体积较大请耐心等待）...",
          flush=True)
    t0 = time.time()
    n = 0
    tmp = out_zip.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in src_dir.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(src_dir))
                n += 1
    replace_with_retry(tmp, out_zip)
    print(f"  载荷: {out_zip.name}  {human(out_zip.stat().st_size)}  "
          f"({n} 个文件, {time.time() - t0:.0f}s)")
    return out_zip


def build_launcher(env):
    """构建自解压启动器（很小的 onefile exe）"""
    rc = run_launcher_build(env)
    if rc != 0:
        return None
    exe = SFX_LAUNCHER_DIST / f"{LAUNCHER_EXE_NAME}.exe"
    if not exe.is_file():
        print(f"[失败] 未找到启动器 {exe}")
        return None
    print(f"  启动器: {exe.name}  {human(exe.stat().st_size)}")
    return exe


def concat_sfx(launcher: Path, payload: Path, out: Path):
    """[启动器][载荷][页脚] → 单文件 exe"""
    print(f"\n拼接自解压 exe → {out.name} ...", flush=True)
    h = hashlib.sha256()
    with open(payload, "rb") as f:
        while True:
            b = f.read(4 << 20)
            if not b:
                break
            h.update(b)
    version = h.hexdigest()[:16]

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as dst:
        with open(launcher, "rb") as f:
            shutil.copyfileobj(f, dst, 4 << 20)
        offset = dst.tell()
        with open(payload, "rb") as f:
            shutil.copyfileobj(f, dst, 4 << 20)
        length = dst.tell() - offset
        dst.write(struct.pack(FOOTER_FMT, FOOTER_MAGIC, offset, length,
                              version.encode("ascii")))
    tmp.replace(out)
    print(f"  payload offset={offset:,} length={length:,} version={version}")
    return version


# ---------------------------------------------------------------------------
def main():
    if PURGE:
        print("清理历史遗留的 *_stale_* 产物 ...")
        return purge_stale()

    mode = "单文件免安装 exe（自解压）" if ONEFILE else "绿色版（文件夹）"
    print("=" * 62)
    print(f" YOLO 工作台 — 打包为 Windows {mode}")
    if SFX_REPACK:
        print(" 模式：--sfx-repack（复用已有 dist/ 与 payload.zip）")
    print("=" * 62)

    print(f"Python : {sys.version.split()[0]}")
    if sys.version_info[:2] != (3, 10):
        print("        提示：开发环境为 3.10.x，版本不一致可能有兼容问题")

    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("\n缺少 PyInstaller，请先执行：")
        print("    python -m pip install pyinstaller")
        return 1

    stamp = datetime.now().strftime("%Y%m%d")
    clock = datetime.now().strftime("%H%M%S")
    env = build_environment()
    RELEASE.mkdir(exist_ok=True)

    # ================= 文件夹绿色版 =================
    if not ONEFILE:
        for d in (BUILD, DIST):
            prepare_output(d, clock)

        env["YOLOBOX_ONEFILE"] = "0"
        rc = run_spec_build(env)
        if rc != 0:
            print("\n[失败] PyInstaller 返回非零退出码，请查看上面的输出。")
            return rc

        exe = DIST / "YOLOToolBox.exe"
        if not exe.exists():
            print(f"\n[失败] 构建结束但没有找到 {exe}")
            return 1

        (DIST / "使用说明.txt").write_text(README, encoding="utf-8")

        zip_path = RELEASE / f"YOLOToolBox_win64_{stamp}.zip"
        print(f"\n压缩分发包（体积较大，请耐心等待）...")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED,
                             compresslevel=6) as z:
            for p in DIST.rglob("*"):
                if p.is_file():
                    z.write(p, p.relative_to(DIST.parent))

        dist_bytes = sum(f.stat().st_size for f in DIST.rglob("*") if f.is_file())
        print("\n" + "=" * 62)
        print(" 打包完成")
        print("=" * 62)
        print(f" 绿色版目录 : {DIST}   ({human(dist_bytes)})")
        print(f" 分发包     : {zip_path}   ({human(zip_path.stat().st_size)})")
        print(f" 验证一下   : {exe} --selftest selftest.txt")
        return 0

    # ================= 单文件免安装 exe（自解压） =================
    if not SFX_REPACK:
        for d in (BUILD, DIST, DIST_EXE, SFX_BUILD):
            prepare_output(d, clock)

        # 1) 先构建 onedir 绿色版 —— 它就是要塞进 exe 的载荷
        env["YOLOBOX_ONEFILE"] = "0"
        rc = run_spec_build(env)
        if rc != 0:
            print("\n[失败] PyInstaller（主程序）返回非零退出码。")
            return rc
        if not (DIST / "YOLOToolBox.exe").exists():
            print(f"\n[失败] 构建结束但没有找到 {DIST / 'YOLOToolBox.exe'}")
            return 1

        (DIST / "使用说明.txt").write_text(ONE_FILE_README, encoding="utf-8")

        # 2) 打包载荷
        SFX_BUILD.mkdir(parents=True, exist_ok=True)
        make_payload(DIST, PAYLOAD)

    for p, what in ((PAYLOAD, "载荷包"), (DIST / "YOLOToolBox.exe", "程序本体")):
        if not p.is_file():
            print(f"\n[失败] 缺少{what}：{p}")
            print("        去掉 --sfx-repack 重新完整构建一次。")
            return 1

    # 3) 始终重新构建启动器；repack 只复用主程序与载荷。
    print("\n构建启动器 ...")
    launcher = build_launcher(env)
    if launcher is None:
        print("[失败] 启动器构建失败。")
        return 1

    # 4) 拼接 → dist/YOLOToolBox.exe 与 release/...
    version = concat_sfx(launcher, PAYLOAD, DIST_EXE)
    out_exe = RELEASE / f"YOLOToolBox_win64_{stamp}.exe"
    shutil.copy2(DIST_EXE, out_exe)
    (RELEASE / "使用说明.txt").write_text(ONE_FILE_README, encoding="utf-8")

    payload_mb = PAYLOAD.stat().st_size / 1048576
    out_mb = out_exe.stat().st_size / 1048576
    print("\n" + "=" * 62)
    print(" 打包完成（单文件自解压）")
    print("=" * 62)
    print(f" 启动器     : {launcher.name}   ({human(launcher.stat().st_size)})")
    print(f" 载荷       : {PAYLOAD}   ({payload_mb:,.0f} MB)")
    print(f" 载荷版本号 : {version}   （内容变化时自动重新解压）")
    print(f" 单文件 exe : {DIST_EXE}   ({out_mb:,.0f} MB)")
    print(f" 分发包     : {out_exe}   ({out_mb:,.0f} MB)")
    print(f" 验证一下   : {out_exe} --selftest selftest.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
