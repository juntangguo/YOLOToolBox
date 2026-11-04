# -*- coding: utf-8 -*-
"""YOLO 工作台 —— 自解压启动器（self-extracting launcher）

背景
----
PyInstaller 单文件 exe 每次启动都要把内置运行环境（约 890 MB / 4700 个文件）
解压到 %TEMP%\\_MEIxxxxxx，启动要 60~70 秒，而且每次启动都重来一遍。
本启动器把「解压」从每次变成只在版本变化时做一次：

    首次运行 / 换了新版本：解压载荷 → <vault>\\app\\  → 启动主程序（较慢，仅一次）
    之后运行            ：检测到版本一致 → 直接启动（秒级）

对使用者而言依旧只是一个 exe 文件。

文件结构
--------
    [ 启动器 exe 本体 ][ 载荷 payload.zip ][ 40 字节页脚 ]

页脚（小端 struct '<8sQQ16s'）:
    magic    8s   b'YOLOBOX!'
    offset   Q    载荷起始偏移
    length   Q    载荷字节数
    version 16s   ASCII，载荷内容摘要（内容变了就会重新解压）

解压目录
--------
    %LOCALAPPDATA%\\YOLOToolBox\\app\\        ← 程序本体（固定，不随版本变）
    %LOCALAPPDATA%\\YOLOToolBox\\launcher.log ← 启动器日志
    %LOCALAPPDATA%\\YOLOToolBox\\app\\config\\user_settings.json
    %LOCALAPPDATA%\\YOLOToolBox\\app\\payload.id ← 已解压版本标记

因为程序目录固定，`config\\`（用户设置）与用户自己放进来的 .pt 模型
在升级时不会被清掉；升级只做「覆盖解压」，不删任何旧文件。

命令行
------
    直接运行        → 解压（如需）并启动主程序（分离进程，启动器随即退出）
    --selftest 文件 → 解压后前台运行并透传退出码（便于自动化验证）
    --sfx-info     → 打印内嵌载荷信息并退出
    --sfx-extract  → 只解压不启动
    --sfx-reset    → 强制重新解压
    其它参数       → 原样透传给主程序
"""
import errno
import io
import os
import struct
import subprocess
import sys
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

MAGIC = b'YOLOBOX!'
FOOTER_FMT = '<8sQQ16s'
FOOTER_SIZE = struct.calcsize(FOOTER_FMT)      # 40
APP_NAME = 'YOLOToolBox'
APP_EXE = 'YOLOToolBox.exe'
VAULT_DIR = 'app'
MARKER = 'payload.id'
LOG_NAME = 'launcher.log'
CHUNK = 4 << 20                                # 4 MB
DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200

try:
    import tkinter as tk
    from tkinter import ttk
except Exception:                              # pragma: no cover
    tk = None


# ---------------------------------------------------------------------------
# 路径 / 日志
# ---------------------------------------------------------------------------
def vault_dir():
    local = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
    return Path(local) / APP_NAME


def app_dir():
    return vault_dir() / VAULT_DIR


def log(msg):
    try:
        d = vault_dir()
        d.mkdir(parents=True, exist_ok=True)
        with open(d / LOG_NAME, 'a', encoding='utf-8') as f:
            f.write(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}\n')
    except Exception:
        pass
    try:
        print(msg, flush=True)
    except Exception:
        pass


def fatal(title, msg):
    log(f'ERROR {title}: {msg}')
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, str(msg), str(title), 0x10)
    except Exception:
        pass
    sys.exit(1)


# ---------------------------------------------------------------------------
# 页脚 / 载荷
# ---------------------------------------------------------------------------
def self_path():
    """外层 exe 自身的路径。

    启动器本身也是 PyInstaller onefile（frozen 时 sys.executable 就是外层
    exe），实测在其尾部追加数据后 PyInstaller 仍能正确定位自己的归档。
    """
    if getattr(sys, 'frozen', False):
        return Path(sys.executable)
    return Path(os.path.abspath(__file__))


def read_footer(exe):
    try:
        size = exe.stat().st_size
        if size < FOOTER_SIZE:
            return None
        with open(exe, 'rb') as f:
            f.seek(size - FOOTER_SIZE)
            raw = f.read(FOOTER_SIZE)
        magic, offset, length, ver = struct.unpack(FOOTER_FMT, raw)
        if magic != MAGIC or length <= 0 or offset + length > size:
            return None
        return offset, length, ver.decode('ascii', 'replace').strip('\x00')
    except Exception:
        return None


class _Slice(io.RawIOBase):
    """把 [offset, offset+length) 这段区间包装成独立可寻址流。

    zipfile 要从流末尾往回找中央目录，所以不能把整个 exe 交给它，
    必须让它「看到」的末尾正好是载荷的末尾。
    """

    def __init__(self, fp, offset, length):
        self.fp = fp
        self.offset = offset
        self.length = length
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, pos, whence=0):
        if whence == 0:
            self.pos = pos
        elif whence == 1:
            self.pos += pos
        else:
            self.pos = self.length + pos
        self.pos = max(0, min(self.length, self.pos))
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.length - self.pos
        n = min(n, self.length - self.pos)
        if n <= 0:
            return b''
        self.fp.seek(self.offset + self.pos)
        data = self.fp.read(n)
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


@contextmanager
def open_payload(exe, offset, length):
    # ZipFile 不会关闭调用者传入的流，须分别管理外层文件和切片流。
    with open(exe, 'rb') as source:
        with io.BufferedReader(_Slice(source, offset, length), 1 << 20) as stream:
            with zipfile.ZipFile(stream) as archive:
                yield archive


# ---------------------------------------------------------------------------
# 进度窗口
# ---------------------------------------------------------------------------
class ProgressWindow:
    TITLE = 'YOLO 工作台'

    def __init__(self, headline='首次运行：正在解压运行环境',
                 note=('约需 30~60 秒，完成后会自动打开程序。\n'
                       '这一步只需做一次，以后启动很快。')):
        self.root = None
        self.bar = None
        self.label = None
        if tk is None or os.environ.get('YOLOBOX_SFX_NOUI') == '1':
            return
        try:
            self.root = tk.Tk()
            self.root.title(self.TITLE)
            self.root.resizable(False, False)
            self.root.attributes('-topmost', True)
            frame = ttk.Frame(self.root, padding=20)
            frame.pack(fill='both', expand=True)
            ttk.Label(frame, text=headline,
                      font=('Microsoft YaHei', 12, 'bold')).pack()
            ttk.Label(frame, text=note, justify='left',
                      font=('Microsoft YaHei', 9)).pack(pady=(8, 14))
            self.bar = ttk.Progressbar(frame, length=400, maximum=1000)
            self.bar.pack()
            self.label = ttk.Label(frame, text='0%', font=('Microsoft YaHei', 9))
            self.label.pack(pady=(8, 0))
            self.root.update_idletasks()
            w, h = self.root.winfo_reqwidth(), self.root.winfo_reqheight()
            x = (self.root.winfo_screenwidth() - w) // 2
            y = (self.root.winfo_screenheight() - h) // 3
            self.root.geometry(f'+{x}+{y}')
            self.root.protocol('WM_DELETE_WINDOW', lambda: None)   # 不允许关掉
            self.root.update()
        except Exception as e:                     # pragma: no cover
            log(f'进度窗口创建失败（退化为无界面）: {e}')
            self.root = None

    def set(self, frac, text=None):
        if self.root is None:
            return
        try:
            self.bar['value'] = int(max(0.0, min(1.0, frac)) * 1000)
            self.label.config(text=text or f'{int(frac * 100)}%')
            self.root.update()
        except Exception:
            pass

    def close(self):
        if self.root is None:
            return
        try:
            self.root.destroy()
        except Exception:
            pass
        self.root = None


# ---------------------------------------------------------------------------
# 解压
# ---------------------------------------------------------------------------
def is_ready(target, version):
    marker = target / MARKER
    try:
        return (marker.is_file()
                and marker.read_text(encoding='utf-8').strip() == version
                and (target / APP_EXE).is_file())
    except Exception:
        return False


def extract(target, exe, offset, length, version):
    """覆盖式解压到 target。已有文件直接覆盖，不做删除，保留 config/ 与用户模型。"""
    target.mkdir(parents=True, exist_ok=True)
    # 必须在持有解压锁时调用；覆盖任何文件前先取消就绪状态。
    (target / MARKER).unlink(missing_ok=True)
    win = ProgressWindow()
    t0 = time.time()
    try:
        with open_payload(exe, offset, length) as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            total = sum(i.file_size for i in infos) or 1
            done = 0
            last = 0.0
            for info in infos:
                dest = target / info.filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(dest, 'wb') as dst:
                    while True:
                        chunk = src.read(CHUNK)
                        if not chunk:
                            break
                        dst.write(chunk)
                        done += len(chunk)
                        now = time.time()
                        if now - last > 0.08:          # 限流，别让 UI 拖慢解压
                            last = now
                            frac = done / total
                            win.set(frac, f'{int(frac * 100)}%   '
                                          f'{done / 1048576:.0f} / {total / 1048576:.0f} MB'
                                          f'   {now - t0:.0f}s')
        # 主程序必须存在，否则算失败
        if not (target / APP_EXE).is_file():
            raise RuntimeError(f'解压后未找到 {APP_EXE}')
        (target / MARKER).write_text(version, encoding='utf-8')
        win.set(1.0, f'100%   完成（{time.time() - t0:.0f}s）')
    finally:
        win.close()


class _ExtractionLock:
    """持有 OS 文件锁；即使进程被强杀，系统也会释放锁。"""

    def __init__(self, fd):
        self.fd = fd

    def release(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def acquire_lock():
    """尝试取得解压锁，忙时返回 None，其余 I/O 错误直接报告。

    锁文件始终保留，不能在释放时删除：删除再创建会让不同进程锁住
    不同文件。文件里的 PID 仅供诊断，互斥和崩溃恢复由操作系统保证。
    """
    vault_dir().mkdir(parents=True, exist_ok=True)
    fd = os.open(vault_dir() / 'extract.lock', os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            if e.errno in (errno.EACCES, errno.EAGAIN):
                os.close(fd)
                return None
            raise
        pid = f'{os.getpid()}\n'.encode('ascii')
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, pid)
        os.ftruncate(fd, len(pid))
        return _ExtractionLock(fd)
    except BaseException:
        os.close(fd)
        raise


def wait_for_lock(timeout=600):
    """等待正在解压的实例释放锁；持有者退出后也可继续恢复。"""
    win = ProgressWindow('另一个实例正在解压',
                         '请稍候，解压完成后会自动打开程序。')
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            lock = acquire_lock()
            if lock is not None:
                return lock
            win.set(0, '等待另一个实例完成解压…')
            time.sleep(0.5)
        return None
    finally:
        win.close()


# ---------------------------------------------------------------------------
def main():
    exe = self_path()
    footer = read_footer(exe)
    args = sys.argv[1:]

    if footer is None:
        fatal('YOLO 工作台',
              f'这不是一个有效的自解压包。\n\n{exe}\n\n'
              '文件可能下载不完整，请重新下载。')
    offset, length, version = footer
    target = app_dir()

    if '--sfx-info' in args:
        log(f'launcher={exe} size={exe.stat().st_size:,} '
            f'payload={length:,} version={version} '
            f'target={target} ready={is_ready(target, version)}')
        return 0

    force = '--sfx-reset' in args
    try:
        lock = acquire_lock()
        if lock is None:
            log('另一个实例已在解压，等待其完成 ...')
            lock = wait_for_lock()
            if lock is None:
                fatal('YOLO 工作台',
                      '等待另一个实例解压超时。请关闭所有窗口后重试。')
    except OSError as e:
        fatal('YOLO 工作台 — 无法锁定缓存', f'{e}\n\n目标目录：{target}')

    try:
        # 缓存检查和 reset 都在锁内进行，不能破坏另一个实例的解压状态。
        if force or not is_ready(target, version):
            log(f'解压载荷 {length / 1048576:.0f} MB → {target} '
                f'(version={version})')
            t0 = time.time()
            try:
                extract(target, exe, offset, length, version)
            except Exception as e:
                try:
                    (target / MARKER).unlink(missing_ok=True)
                except Exception:
                    pass
                fatal('YOLO 工作台 — 解压失败',
                      f'{type(e).__name__}: {e}\n\n'
                      f'目标目录：{target}\n\n'
                      '请确认磁盘空间充足、且程序未在运行，然后重试。')
            log(f'解压完成，用时 {time.time() - t0:.1f}s')

        if '--sfx-extract' in args:
            return 0

        app = target / APP_EXE
        if not app.is_file():
            fatal('YOLO 工作台', f'启动文件缺失：{app}\n\n请用 --sfx-reset 重新解压。')

        # 创建主进程前持续持锁，避免 reset 在检查与启动之间覆盖缓存。
        log(f'启动 {app}  args={args}')
        if args:
            process = subprocess.Popen([str(app)] + args, cwd=str(target))
        else:
            subprocess.Popen([str(app)], cwd=str(target),
                             creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
                             close_fds=True)
    finally:
        lock.release()

    if args:
        # 仅等待主进程退出，不占用解压锁；--selftest 等参数透传退出码。
        return process.wait()
    return 0


if __name__ == '__main__':
    sys.exit(main())
