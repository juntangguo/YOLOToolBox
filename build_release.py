# -*- coding: utf-8 -*-
"""一键打包：把 YOLO 工作台构建成 Windows 绿色版，并生成 zip 分发包

用法（在项目根目录下执行）：
    C:\\Users\\root\\.conda\\envs\\yolo\\python.exe build_release.py

排错（保留控制台窗口，能看到启动报错）：
    set YOLOBOX_CONSOLE=1
    python build_release.py

产物：
    dist/YOLOToolBox/                      绿色版本体，双击 YOLOToolBox.exe 运行
    release/YOLOToolBox_win64_<日期>.zip   发给别人的压缩包
"""
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

PROJ = Path(__file__).resolve().parent
BUILD = PROJ / "build"
DIST = PROJ / "dist" / "YOLOToolBox"
RELEASE = PROJ / "release"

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
              · 支持拖拽移动 / 手柄缩放 / 双击类别单元格改类 / Delete 删除
              · 快捷键：W 进入或退出绘制框，A / D 上一张 / 下一张
                （← → 同样可用），C 开关十字辅助线，Delete 删除选中框，
                Esc 取消绘制
3. 数据集管理 类别实例分布（滚轮浏览全部类别）、按标注状态 / 类别 /
              文件名筛选、随机抽样、叠加标注框预览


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


def main():
    print("=" * 62)
    print(" YOLO 工作台 — 打包为 Windows 绿色版")
    print("=" * 62)

    ver = sys.version.split()[0]
    print(f"Python : {ver}")
    if sys.version_info[:2] != (3, 10):
        print("        提示：开发环境为 3.10.x，版本不一致可能有兼容问题")

    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("\n缺少 PyInstaller，请先执行：")
        print("    python -m pip install pyinstaller")
        return 1

    # 1) 清理上次产物（保留 dist 目录本身，只清里面的程序文件夹）
    for d in (BUILD, DIST):
        if d.exists():
            print(f"清理 {d} ...")
            shutil.rmtree(d, ignore_errors=True)

    # 2) 调用 PyInstaller
    cmd = [sys.executable, "-m", "PyInstaller", "YOLOToolBox.spec",
           "--noconfirm", "--clean", "--log-level=WARN"]
    print("\n执行: " + " ".join(cmd) + "\n")
    r = subprocess.run(cmd, cwd=str(PROJ))
    if r.returncode != 0:
        print("\n[失败] PyInstaller 返回非零退出码，请查看上面的输出。")
        return r.returncode

    exe = DIST / "YOLOToolBox.exe"
    if not exe.exists():
        print(f"\n[失败] 构建结束但没有找到 {exe}")
        return 1

    # 3) 附带使用说明
    (DIST / "使用说明.txt").write_text(README, encoding="utf-8")

    # 4) 压缩成分发包
    RELEASE.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d")
    zip_path = RELEASE / f"YOLOToolBox_win64_{stamp}.zip"
    print(f"\n压缩分发包（体积较大，请耐心等待）...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in DIST.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(DIST.parent))

    dist_mb = sum(f.stat().st_size for f in DIST.rglob("*") if f.is_file()) / 1048576
    zip_mb = zip_path.stat().st_size / 1048576

    print("\n" + "=" * 62)
    print(" 打包完成")
    print("=" * 62)
    print(f" 绿色版目录 : {DIST}   ({dist_mb:,.0f} MB)")
    print(f" 分发包     : {zip_path}   ({zip_mb:,.0f} MB)")
    print(f" 验证一下   : {exe} --selftest selftest.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
