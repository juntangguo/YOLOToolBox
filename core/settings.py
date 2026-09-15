"""用户设置持久化（JSON 文件）

用途：让「智能识别」「数据集标注」等页面记住上次的参数与路径，
下次启动自动恢复，不必每次重新选择模型 / 文件夹。

存储位置：
    - 源码运行： <项目根目录>/config/user_settings.json
    - 打包运行： <exe 同级目录>/config/user_settings.json（绿色版，配置随程序走）
      若程序目录不可写（例如装在 Program Files），自动回落到
      %APPDATA%\\YOLOToolBox\\config\\user_settings.json

写入策略：内存缓存 + 显式落盘（save）。
    - 高频变更（拖动滑块）只改内存，退出时统一 save，避免频繁写盘；
    - 关键操作（选文件夹 / 选文件 / 选模型）后立即 save，防止异常退出丢配置。
"""
import json
import os
import sys
import threading
from pathlib import Path


def _resolve_app_dir():
    """程序目录：源码运行 = 项目根；打包运行 = exe 所在目录"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


APP_DIR = _resolve_app_dir()
# PyInstaller 打包后的资源解包目录（onedir 模式即 exe 同级的 _internal）
RESOURCE_DIR = Path(getattr(sys, "_MEIPASS", str(APP_DIR)))

CONFIG_DIR = APP_DIR / "config"
CONFIG_FILE = CONFIG_DIR / "user_settings.json"
_FALLBACK_FILE = (Path(os.environ.get("APPDATA", str(Path.home())))
                  / "YOLOToolBox" / "config" / "user_settings.json")

_lock = threading.RLock()
_cache = None


def app_resource(name):
    """查找随程序分发的资源文件（如内置模型 yolov8n.pt）。

    查找顺序：exe 同级目录 -> 打包资源目录 -> 源码项目根目录。
    返回绝对路径，找不到返回 None。
    """
    for base in (APP_DIR, RESOURCE_DIR, Path(__file__).resolve().parent.parent):
        p = Path(base) / name
        if p.exists():
            return str(p)
    return None


def load():
    """读取全部设置（带缓存），失败时返回空字典而不抛异常"""
    global _cache, CONFIG_DIR, CONFIG_FILE
    with _lock:
        if _cache is not None:
            return _cache
        # 程序目录没有配置时，看看用户目录里有没有（程序目录不可写的场景）
        path = CONFIG_FILE
        if not path.exists() and _FALLBACK_FILE.exists():
            path = _FALLBACK_FILE
            CONFIG_DIR, CONFIG_FILE = _FALLBACK_FILE.parent, _FALLBACK_FILE
        data = {}
        try:
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    data = loaded
        except Exception as e:
            print(f"[settings] 读取配置失败，使用默认值: {e}")
            data = {}
        _cache = data
        return _cache


def get_section(name, default=None):
    """取某个模块的设置字典（返回副本，调用方可安全读取）"""
    data = load()
    sec = data.get(name)
    if isinstance(sec, dict):
        return dict(sec)
    return dict(default) if default else {}


def set_section(name, values, flush=True):
    """更新某个模块的设置字段（合并写入）。

    flush=False 时只写内存，适合高频调用（滑块 valueChanged）。
    """
    with _lock:
        data = load()
        sec = data.get(name)
        if not isinstance(sec, dict):
            sec = {}
            data[name] = sec
        sec.update(values)
    if flush:
        save()


def save():
    """把内存中的设置落到磁盘（先写临时文件再原子替换，避免写坏配置）"""
    global CONFIG_DIR, CONFIG_FILE
    with _lock:
        data = load()
        err = None
        # 优先写程序目录；不可写则回落到用户目录
        for path in (CONFIG_FILE, _FALLBACK_FILE):
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + ".tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                tmp.replace(path)
                if path != CONFIG_FILE:
                    CONFIG_DIR, CONFIG_FILE = path.parent, path
                    print(f"[settings] 程序目录不可写，配置改存到: {path}")
                return
            except Exception as e:
                err = e
        print(f"[settings] 保存配置失败: {err}")
