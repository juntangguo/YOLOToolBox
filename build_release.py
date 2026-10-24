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

产物：
    文件夹版：dist/YOLOToolBox/                      绿色版本体，双击 YOLOToolBox.exe 运行
             release/YOLOToolBox_win64_<日期>.zip   发给别人的压缩包
    单文件版：dist/YOLOToolBox.exe                   自解压单文件，双击即用
             release/YOLOToolBox_win64_<日期>.exe   发给别人的单个 exe

单文件版是怎么做到"启动快"的
--------------------------------------------------------------
纯 PyInstaller 单文件 exe 每次启动都要把内置环境（约 770MB / 4700 个文件）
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


README = """YOLO 工作台 — 使用说明
================================================================

一、怎么运行
----------------------------------------------------------------
1. 把整个 YOLOToolBox 文件夹解压到任意位置（桌面、D 盘都行，
   路径建议不要带中文和空格，能少踩一些坑）。
2. 双击文件夹里的 YOLOToolBox.exe 即可启动。
3. 首次启动会慢一些（10~30 秒），因为要加载 PyTorch，属正常现象。

不需要安装 Python，也不需要安装任何环境。目标电脑要求：
Windows 10 / 11，64 位。


二、包含哪些功能
----------------------------------------------------------------
1. 智能识别   单图 / 整个文件夹批量 / 摄像头 / 桌面截屏 / 视频
2. 数据集标注 VOC XML / YOLO TXT 两种标注格式，可一键切换查看与编辑
              · 标注格式下拉框切换 XML（像素坐标）或 TXT（归一化坐标），
                切换后只读写对应格式的文件，互不覆盖
              · 十字辅助线（labelImg 风格）贯穿整幅图像，方便精准贴合
                虫体边缘；按钮或快捷键 C 开关，状态会被记住
              · 保存 TXT 前需要先加载「类别文件」（每行一个类别名，
                行号即 class_id）
              · 候选类别面板：左栏列出「本图已框」的类别（按框数降序）
                与「数据集常用」类别，点一下或按数字键即可换目标类别；
                打开图片还会自动预选本图最高频类别
              · 框按类别配色（同一类别在标注页与数据集管理页颜色一致），
                框线细致（普通 1px / 选中 2px），类别名是纯文字不带底色，
                选中框另有 8 个手柄可拖拽缩放
              · 支持拖拽移动 / 手柄缩放 / 在图上双击框改类别 / Delete 删除
              · 快捷键：W 进入或退出绘制框，A / D 上一张 / 下一张
                （← → 同样可用），1~9 选第 N 个候选类别，R 沿用选中框的
                类别，C 开关十字辅助线，Delete 删除选中框，Esc 取消绘制
3. 数据集管理 类别实例分布（色条按框数分级：≥1000 绿 / 500~1000 黄 /
              <500 红，高度随类别数撑开、一次列完，点击弹出完整数量表）、
              按标注状态 / 类别 / 文件名筛选、按类别筛选后自动居中放大到
              该类的标注框、随机抽样、叠加标注框预览
4. 界面      浅色主题，配色统一；按钮分主次 —— 主操作是实心蓝按钮，
              清空所有 / 删除框 这类破坏性操作是红字描边、悬停才填色，
              翻页等轻量动作是无边框文字按钮。图像显示区保留深色视口。


三、关于模型
----------------------------------------------------------------
1. 程序自带一个 yolov8n.pt（COCO 80 类通用模型），开箱可用。
2. 用你自己训练的模型：把 .pt 文件拷到本文件夹下，然后在
   「推理模型」下拉框里选「自定义...」选中它。
3. 换电脑后如果之前在别的盘符存过模型路径，程序会自动忽略
   失效路径并回退到内置模型，不会报错。


四、参数会记住吗
----------------------------------------------------------------
会。程序会把上次用的模型、置信度、IoU、NMS 开关、上次打开的
文件夹和图片记在 config\\user_settings.json 里，下次启动自动恢复。
标注页也会记住上次的数据集目录、类别文件、标注格式（XML/TXT）
以及十字辅助线的开关状态。
如果程序目录不可写（比如装在 C:\\Program Files），配置会自动
改存到 %APPDATA%\\YOLOToolBox\\config\\ 下。


五、出问题了怎么办
----------------------------------------------------------------
1. 先看程序目录下的 crash_log.txt，里面有具体的报错信息。
2. 如果双击没反应，可以用命令行运行 exe 看输出：
       YOLOToolBox.exe > log.txt 2>&1
3. 显卡提示：本包是 CPU 版，用的是 CPU 推理，不依赖显卡驱动。
   单张 5472x3648 的大图约 1~3 秒。
"""


ONE_FILE_README = """YOLO 工作台 — 使用说明（单文件版）
================================================================

一、怎么运行
----------------------------------------------------------------
1. 双击 YOLOToolBox.exe 即可启动，不需要解压、不需要安装。

2. 首次启动会慢一些（约 1 分钟）：程序要把内置运行环境（约 770MB）
   解压到本机缓存目录，界面上会有一个进度条，请耐心等它跑完。
   这次解压只做一次，之后每次启动都很快。

3. 缓存位置（想彻底卸载时删掉这个文件夹即可）：
       %LOCALAPPDATA%\\YOLOToolBox\\
   里面 app\\ 是程序本体，launcher.log 是启动日志。

4. 换用新版本时，程序会自动检测并覆盖更新，不会清掉你的配置和
   模型文件。

不需要安装 Python，也不需要安装任何环境。目标电脑要求：
Windows 10 / 11，64 位。


二、包含哪些功能
----------------------------------------------------------------
1. 智能识别   单图 / 整个文件夹批量 / 摄像头 / 桌面截屏 / 视频
2. 数据集标注 VOC XML / YOLO TXT 两种标注格式，可一键切换查看与编辑
              · 十字辅助线（labelImg 风格）贯穿整幅图像
              · 候选类别面板：左栏列出「本图已框」前 6 个类别
                「数据集常用」前 3 个类别，点一下或按数字键即可
                换目标类别；打开图片还会自动预选本图最高频类别
              · 在图上双击某个框，可弹出下拉框改它的类别
              · 图像列表上方显示「当前第几张 / 共多少张」（如 100 / 2928），
                导入数据集后自动显示第一张图
              · 框按类别配色（同一类别在标注页与数据集管理页颜色一致），
                框线细致（普通 1px / 选中 2px），类别名是纯文字不带底色；
                选中框另有 8 个手柄可拖拽缩放
              · 快捷键：W 进入或退出绘制框，A / D 上一张 / 下一张
                （← → 同样可用），1~9 选第 N 个候选类别，
                R 沿用选中框的类别，C 开关十字辅助线，
                Delete 删除选中框，Esc 取消绘制，Ctrl+S 保存
3. 数据集管理 类别实例分布（色条按框数分级：≥1000 绿 / 500~1000 黄 /
              <500 红，高度随类别数撑开、一次列完，点击弹出完整数量表）、
              按标注状态 / 类别 / 文件名筛选、
              按类别筛选后自动居中放大到该类的标注框、
              随机抽样、叠加标注框预览
4. 图像预览   自动等比铺满显示区，切页签 / 拖窗口大小都会重新适配；
              显示框会跟随图片自身的宽高比（不再出现两侧的空白条），
              手动缩放或平移后保持你的视角，「复位视图」回到自适应
5. 界面      浅色主题，配色统一；按钮分主次 —— 主操作是实心蓝按钮
              （开始识别 / 保存标注 / 打开数据集文件夹），
              清空所有 / 删除框 这类破坏性操作是红字描边、悬停才填色，
              翻页等轻量动作是无边框文字按钮。
              图像显示区保留深色视口，便于看清框线和小目标。


三、关于模型
----------------------------------------------------------------
1. 程序自带一个 yolov8n.pt（COCO 80 类通用模型），开箱可用。
2. 用你自己训练的模型：在「推理模型」下拉框里选「自定义...」选中 .pt。


四、参数会记住吗
----------------------------------------------------------------
会。配置随程序缓存在 %LOCALAPPDATA%\\YOLOToolBox\\app\\config\\
user_settings.json，下次启动自动恢复（含标注页的数据集目录、
类别文件、标注格式、十字辅助线开关、候选类别「自动预选」开关）。


五、出问题了怎么办
----------------------------------------------------------------
1. 先看 %LOCALAPPDATA%\\YOLOToolBox\\launcher.log（启动器日志）
   与 %LOCALAPPDATA%\\YOLOToolBox\\app\\crash_log.txt（程序日志）。
2. 启动异常时可在命令行执行：
       YOLOToolBox.exe --sfx-info      查看内嵌载荷信息
       YOLOToolBox.exe --sfx-reset     强制重新解压
3. 本包是 CPU 版，不依赖显卡驱动；单张 5472x3648 大图约 1~3 秒。
"""


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def human(n):
    return f"{n / 1048576:,.0f} MB"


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
    env = dict(os.environ)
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

    # 3) 构建启动器
    launcher = SFX_LAUNCHER_DIST / f"{LAUNCHER_EXE_NAME}.exe"
    if not launcher.is_file():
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
