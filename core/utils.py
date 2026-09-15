import shutil

import cv2
import numpy as np
from pathlib import Path
from PyQt6.QtCore import QObject, pyqtSignal, QMutex, Qt, QPoint, QTimer, QRectF
from PyQt6.QtGui import (QImage, QPixmap, QPainter, QColor, QPen, QFont,
                         QPainterPath)
from PyQt6.QtWidgets import QWidget, QLabel

# 用于捕获 print 输出并发送信号
class StreamRedirector(QObject):
    text_written = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.buffer = ''
        self.mutex = QMutex()  # 防止多线程访问冲突

    def write(self, text):
        self.mutex.lock()
        try:
            # 处理不同类型的输入
            if isinstance(text, bytes):
                # 尝试不同编码解码
                try:
                    text = text.decode('utf-8')
                except UnicodeDecodeError:
                    try:
                        text = text.decode('gbk')
                    except UnicodeDecodeError:
                        text = text.decode('latin-1', errors='replace')
            elif not isinstance(text, str):
                text = str(text)

            # 累积文本
            self.buffer += text
            
            # 当遇到换行符或缓冲区过大时发送信号
            if '\n' in text or len(self.buffer) > 1000:
                self.text_written.emit(self.buffer)
                self.buffer = ''
        finally:
            self.mutex.unlock()

    def flush(self):
        self.mutex.lock()
        try:
            if self.buffer:
                self.text_written.emit(self.buffer)
                self.buffer = ''
        finally:
            self.mutex.unlock()


def cv_img_to_qt(cv_img):
    """
    将 OpenCV 图像转换为 QPixmap
    [重要修复]：增加了 .copy() 以确保内存安全
    """
    rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb_image.shape
    bytes_per_line = ch * w
    # 必须使用 .copy()，否则 rgb_image 被回收后 QImage 会指向垃圾内存导致崩溃
    qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
    
    # 直接返回原始尺寸的 Pixmap，确保图片完整显示
    return QPixmap.fromImage(qt_image)


def imread_unicode(path):
    """读取图片，兼容中文 / 空格路径。

    Windows 下 cv2.imread 内部走 ANSI 编码，遇到中文路径会直接返回 None
    （报 can't open/read file，但文件其实是完好的）。改用 numpy 读字节流
    再由 cv2.imdecode 解码即可绕开该缺陷。
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path, img, ext=None):
    """保存图片，兼容中文 / 空格路径（cv2.imwrite 有同样的路径编码缺陷）。

    返回 True/False；ext 可显式指定（如 '.png'），默认取路径后缀。
    """
    try:
        if ext is None:
            ext = Path(path).suffix or '.png'
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except Exception:
        return False


from PyQt6.QtWidgets import QWidget, QLabel


def ensure_ultralytics_assets():
    """确保 ultralytics 绘图所需的字体就位，使程序完全离线可用。

    ultralytics 在首次调用 results.plot() 画检测框时，会去 USER_CONFIG_DIR
    找 Arial 字体，缺失就联网下载（Arial.Unicode.ttf 有 20MB+）。
    目标电脑没网时这一步会失败、导致画不出识别结果，所以改为随程序分发字体，
    启动时复制到 ultralytics 的配置目录。
    """
    try:
        from ultralytics.utils import USER_CONFIG_DIR
    except Exception as e:
        print(f"[assets] 无法定位 ultralytics 配置目录: {e}")
        return

    try:
        USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"[assets] ultralytics 配置目录不可写: {e}")
        return

    from .settings import app_resource
    for name in ("Arial.ttf", "Arial.Unicode.ttf"):
        dst = USER_CONFIG_DIR / name
        try:
            if dst.exists() and dst.stat().st_size > 0:
                continue
        except OSError:
            continue
        src = app_resource(f"assets/fonts/{name}")
        if not src:
            continue
        try:
            shutil.copyfile(src, dst)
            print(f"[assets] 已部署字体 {name}")
        except Exception as e:
            print(f"[assets] 部署字体 {name} 失败: {e}")


class LoadingOverlay(QWidget):
    """
    识别等待遮罩层（盖在图像显示区上）：
    - 半透明深色圆角面板 + 旋转圆环(spinner) + 中心大号百分比
    - set_target(pct, text) 设置目标进度，内部 QTimer 平滑逼近（进度条不跳变）
    - 圆环每帧自转，期间主线程空闲可正常重绘（推理在后台线程时使用）
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._angle = 0.0        # spinner 当前旋转角
        self._pct = 0.0          # 当前显示的进度（平滑值）
        self._target = 0.0       # 目标进度
        self._main_text = "正在识别…"
        self._sub_text = ""

        # 单个定时器同时驱动“圆环旋转”与“进度平滑逼近”
        self._timer = QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._on_tick)

        # 面板配色（随应用深色风格）
        self.panel_bg = QColor(20, 20, 20, 190)
        self.ring_base = QColor(70, 70, 70)
        self.ring_fg = QColor(0, 188, 212)      # #00bcd4 青色
        self.text_main = QColor(255, 255, 255)
        self.text_sub = QColor(160, 170, 180)

    # ---------- 公共接口 ----------
    def start_loading(self, main_text="正在识别…", sub_text=""):
        """开始显示等待遮罩，进度归零并启动动画"""
        self._pct = 0.0
        self._target = 0.0
        self._angle = 0.0
        self._main_text = main_text
        self._sub_text = sub_text
        self.show()
        self.raise_()
        self._timer.start()

    def set_target(self, pct, text=None):
        """设置目标进度（0-100）。text 不为空时同时更新副标题"""
        self._target = max(0.0, min(100.0, float(pct)))
        if text:
            self._main_text = text

    def set_sub_text(self, text):
        self._sub_text = text

    def finish_loading(self):
        """立即完成：进度冲到 100% 后关闭遮罩"""
        self._target = 100.0
        self._pct = 100.0
        self._timer.stop()
        self.hide()
        self.update()

    def _on_tick(self):
        # 1) 进度平滑逼近目标
        if self._pct < self._target:
            diff = self._target - self._pct
            step = max(0.8, diff / 6.0)
            self._pct = min(self._target, self._pct + step)
        # 2) 圆环旋转
        self._angle = (self._angle + 8.0) % 360.0
        self.update()

    # ---------- 绘制 ----------
    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            w, h = self.width(), self.height()
            if w <= 0 or h <= 0:
                return

            # 面板：宽 240，高度按内容自适应
            pw, ph = 240, 200
            px, py = int((w - pw) / 2), int((h - ph) / 2)
            path = QPainterPath()
            path.addRoundedRect(QRectF(px, py, pw, ph), 14, 14)
            p.fillPath(path, self.panel_bg)
            # 细边框
            p.setPen(QPen(QColor(80, 90, 100, 160), 1))
            p.drawPath(path)

            # 面板内布局
            cx = int(w / 2)
            spinner_d = 66
            spinner_r = int(spinner_d / 2)
            sy = py + 42          # spinner 圆心 y

            # 1) 底座圆环
            p.setPen(QPen(self.ring_base, 5))
            p.drawEllipse(cx - spinner_r, sy - spinner_r, spinner_d, spinner_d)
            # 2) 旋转弧（从当前角起画 100°）
            p.setPen(QPen(self.ring_fg, 5,
                          cap=Qt.PenCapStyle.RoundCap))
            p.drawArc(cx - spinner_r, sy - spinner_r, spinner_d, spinner_d,
                      int(self._angle * 16), int(100 * 16))

            # 3) 中心大号百分比
            p.setPen(self.text_main)
            f1 = QFont()
            f1.setPixelSize(24)
            f1.setBold(True)
            p.setFont(f1)
            pct_rect = QRectF(cx - 60, sy - 30, 120, 48)
            p.drawText(pct_rect, Qt.AlignmentFlag.AlignCenter,
                       f"{int(round(self._pct))}%")

            # 4) 主标题 / 副标题
            f2 = QFont()
            f2.setPixelSize(13)
            f2.setBold(True)
            p.setFont(f2)
            p.setPen(self.text_main)
            main_rect = QRectF(px + 12, py + 106, pw - 24, 22)
            p.drawText(main_rect, Qt.AlignmentFlag.AlignCenter, self._main_text)

            f3 = QFont()
            f3.setPixelSize(11)
            p.setFont(f3)
            p.setPen(self.text_sub)
            sub_rect = QRectF(px + 12, py + 130, pw - 24, 18)
            sub_text = self._sub_text
            if len(sub_text) > 30:
                sub_text = sub_text[:27] + "…"
            p.drawText(sub_rect, Qt.AlignmentFlag.AlignCenter, sub_text)

            # 5) 底部细进度条（体现整体进度）
            bar_w, bar_h = pw - 48, 4
            bar_x, bar_y = px + 24, py + 162
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(self.ring_base)
            p.drawRoundedRect(QRectF(bar_x, bar_y, bar_w, bar_h), 2, 2)
            fill_w = int(bar_w * min(1.0, self._pct / 100.0))
            if fill_w > 0:
                p.setBrush(self.ring_fg)
                p.drawRoundedRect(QRectF(bar_x, bar_y, fill_w, bar_h), 2, 2)
        finally:
            p.end()


class ZoomableImageLabel(QLabel):
    """
    可缩放/拖拽的图像显示控件
    - set_image(cv_img, detections): 设置图像（detections 参数保留以兼容调用方，
      但不在此控件内绘制——由调用方在传入 cv_img 前自行渲染，如 YOLO 的 results[0].plot()）
    - 自动 fit-to-window（图像变化后等比缩放到适合当前控件大小，居中）
    - 鼠标滚轮缩放（围绕鼠标位置）
    - 右键/中键拖拽平移
    - 无图像时显示 setText 设置的文字（"等待输入..."等）
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(320, 240)
        self.setStyleSheet(
            "background-color: #000; border: 2px solid #333; "
            "border-radius: 5px; color: #888;"
        )

        # 图像数据
        self.qt_pixmap = None          # 原始 QPixmap（用于最终绘制）
        self.img_width = 0
        self.img_height = 0

        # 缩放/平移状态
        self.scale_factor = 1.0
        self.offset = QPoint(0, 0)     # 屏幕坐标系下的平移
        self.min_scale = 0.05
        self.max_scale = 20.0

        # 交互
        self.panning = False
        self.last_mouse_pos = None

        # 检测框字段（保留以兼容 set_image API；实际不在控件内绘制，避免与
        # 调用方已在 cv_img 上渲染好的检测结果叠加产生两层标签）
        self.detections = []

        # 首次 resize 时自动 fit
        self._first_show = True

        # 绑定事件
        self.mousePressEvent = self._on_mouse_press
        self.mouseMoveEvent = self._on_mouse_move
        self.mouseReleaseEvent = self._on_mouse_release
        self.wheelEvent = self._on_wheel
        self.paintEvent = self._on_paint
        self.resizeEvent = self._on_resize

    # ---------- 公共接口 ----------
    def set_image(self, cv_img, detections=None, reset_view=True):
        """
        设置图像和检测结果（图像坐标系）。
        reset_view=True 且图像尺寸发生变化（或首次设置）时，自动 fit_to_window；
        视频流场景可传 reset_view=False 以保留用户当前的缩放/平移状态。
        """
        if cv_img is None or not hasattr(cv_img, 'size') or cv_img.size == 0:
            return
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
        self.qt_pixmap = QPixmap.fromImage(qimg)

        size_changed = (self.img_width != w or self.img_height != h) or self.qt_pixmap is None and True
        first_load = self.img_width == 0 or self.img_height == 0
        self.img_width = w
        self.img_height = h
        self.detections = list(detections) if detections else []
        # 清空 fallback 文字，避免覆盖图像
        self.setText("")
        if reset_view and (first_load or size_changed):
            self.fit_to_window()
        else:
            self.update()

    def clear_image(self):
        """清除图像与检测框，回到文字占位状态"""
        self.qt_pixmap = None
        self.detections = []
        self.update()

    def fit_to_window(self):
        """等比缩放到刚好适合当前控件大小，居中显示"""
        if self.qt_pixmap is None or self.img_width == 0 or self.img_height == 0:
            return
        if self.width() <= 0 or self.height() <= 0:
            return
        sx = self.width() / self.img_width
        sy = self.height() / self.img_height
        self.scale_factor = max(self.min_scale, min(sx, sy))
        scaled_w = self.img_width * self.scale_factor
        scaled_h = self.img_height * self.scale_factor
        self.offset = QPoint(
            int((self.width() - scaled_w) / 2),
            int((self.height() - scaled_h) / 2),
        )
        self.update()

    # ---------- 坐标转换 ----------
    def img_to_screen(self, ix, iy):
        """图像坐标 -> 屏幕坐标"""
        return (
            int(ix * self.scale_factor + self.offset.x()),
            int(iy * self.scale_factor + self.offset.y()),
        )

    def screen_to_img(self, sx, sy):
        """屏幕坐标 -> 图像坐标"""
        return (
            (sx - self.offset.x()) / self.scale_factor,
            (sy - self.offset.y()) / self.scale_factor,
        )

    # ---------- 事件 ----------
    def _on_mouse_press(self, event):
        if self.qt_pixmap is None:
            return
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self.panning = True
            self.last_mouse_pos = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def _on_mouse_move(self, event):
        if self.panning and self.last_mouse_pos is not None:
            delta = event.position().toPoint() - self.last_mouse_pos
            self.offset += delta
            self.last_mouse_pos = event.position().toPoint()
            self.update()

    def _on_mouse_release(self, event):
        if self.panning:
            self.panning = False
            self.last_mouse_pos = None
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def _on_wheel(self, event):
        if self.qt_pixmap is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        old_scale = self.scale_factor
        factor = 1.2 if delta > 0 else 1.0 / 1.2
        new_scale = max(self.min_scale, min(self.max_scale, old_scale * factor))
        if abs(new_scale - old_scale) < 1e-6:
            return
        # 围绕鼠标位置缩放：保持鼠标处图像坐标不变
        mouse_pos = event.position().toPoint()
        img_x = (mouse_pos.x() - self.offset.x()) / old_scale
        img_y = (mouse_pos.y() - self.offset.y()) / old_scale
        self.offset.setX(int(mouse_pos.x() - img_x * new_scale))
        self.offset.setY(int(mouse_pos.y() - img_y * new_scale))
        self.scale_factor = new_scale
        self.update()

    def _on_resize(self, event):
        super().resizeEvent(event)
        # 首次获得有效尺寸时自动 fit
        if self._first_show and self.qt_pixmap is not None and self.width() > 0 and self.height() > 0:
            self.fit_to_window()
            self._first_show = False
        else:
            self.update()

    def _on_paint(self, event):
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), QColor(0, 0, 0))
            if self.qt_pixmap is None:
                painter.setPen(QColor("#888"))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text() or "等待输入...")
                return

            # 1) 绘制缩放后的图像
            # 注意：检测结果的可视化由调用方在传入 cv_img 前自行渲染
            # （如 YOLO 的 results[0].plot()），不再在控件内二次叠加，
            # 否则会出现两层标签。
            scaled = self.qt_pixmap.scaled(
                max(1, int(self.img_width * self.scale_factor)),
                max(1, int(self.img_height * self.scale_factor)),
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            painter.drawPixmap(self.offset, scaled)
        finally:
            painter.end()