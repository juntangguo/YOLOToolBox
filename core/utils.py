import shutil

import cv2
import numpy as np
from pathlib import Path
from PyQt6.QtCore import (QObject, pyqtSignal, QMutex, Qt, QPoint, QTimer, QRectF,
                         QSize)
from PyQt6.QtGui import (QImage, QPixmap, QPainter, QColor, QPen, QFont,
                         QPainterPath)
from PyQt6.QtWidgets import QWidget, QLabel, QGridLayout, QLayout

from . import theme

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
    """将 OpenCV 帧转换为原始尺寸、独立持有像素的 QPixmap。"""
    if cv_img.ndim != 3 or cv_img.shape[2] != 3:
        cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGRA2BGR)
    frame = np.ascontiguousarray(cv_img)
    height, width = frame.shape[:2]
    image = QImage(frame.data, width, height, frame.strides[0], QImage.Format.Format_BGR888)
    # 转成 Qt 绘制用的格式时拷贝一次，避免先分配 RGB 数组再拷贝 QImage。
    return QPixmap.fromImage(image.convertToFormat(QImage.Format.Format_RGB32))


def draw_visible_pixmap(painter, pixmap, target, viewport):
    """将原图的可见区域映射到画布，避免分配整张放大位图。"""
    visible = target.intersected(viewport)
    if visible.isEmpty():
        return
    sx = pixmap.width() / target.width()
    sy = pixmap.height() / target.height()
    source = QRectF(
        (visible.x() - target.x()) * sx, (visible.y() - target.y()) * sy,
        visible.width() * sx, visible.height() * sy,
    )
    painter.drawPixmap(visible, pixmap, source)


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



def set_variant(widget, variant):
    """给控件打上样式表变体（primary / danger / ghost），用于区分操作主次。

    Qt 的样式表属性选择器 ``QPushButton[variant="primary"]`` 只在**控件重新
    polish 之后**才认这个属性，所以光 setProperty 不够，必须 unpolish/polish
    一次；属性要在控件显示前设置更稳妥。
    """
    if widget is None:
        return widget
    widget.setProperty("variant", variant)
    st = widget.style()
    if st is not None:
        st.unpolish(widget)
        st.polish(widget)
    widget.update()
    return widget


# 图像显示区的默认宽高比（测报灯原生图 5472x3648）
DEFAULT_IMAGE_RATIO = 5472 / 3648


class AspectRatioFrame(QWidget):
    """把一个子控件锁成固定宽高比并居中，用于图像显示区。

    **为什么需要**：图像框原来是「填满可用区域」，而图片会按自身比例缩放，
    两者比例不一致时就会在框内留出画布底色的空条（深色主题下看起来就是黑边）。
    这里把**框本身**做成「容器内能放下的最大同比例矩形」，图片正好铺满，
    多出来的宽度就不会变成空条（可以让给别的控件）。

    子控件的尺寸由本控件在每次 resize 时算好并 setFixedSize 钉住；子控件自己的
    resizeEvent 照常触发（图像自适应逻辑靠它生效）。
    """

    def __init__(self, child, ratio=DEFAULT_IMAGE_RATIO, parent=None):
        super().__init__(parent)
        self._child = child
        self._ratio = self._clean_ratio(ratio)
        self._auto_size = True
        lay = QGridLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        # 不让子控件的固定尺寸反过来约束本控件/窗口的最小尺寸
        lay.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        lay.addWidget(child, 0, 0, Qt.AlignmentFlag.AlignCenter)

    @staticmethod
    def _clean_ratio(r):
        try:
            r = float(r)
        except (TypeError, ValueError):
            return DEFAULT_IMAGE_RATIO
        # 防呆：比例离谱（0 / 负数 / 极端长条）时回落默认值
        return r if 0.05 <= r <= 20.0 else DEFAULT_IMAGE_RATIO

    def minimumSizeHint(self):
        return QSize(120, 80)

    def ratio(self):
        return self._ratio

    def set_auto_size(self, enable):
        """默认 True：每次 resize 都把子控件锁成比例尺寸（框即图像区）。

        False：不再接管子控件尺寸 —— 给「要自己钉精确几何」的场景用
        （离屏测试、生成对比图）。关掉后子控件仍被居中放置。
        """
        self._auto_size = bool(enable)
        if self._auto_size:
            self._apply()

    def set_ratio(self, ratio):
        """换图片时更新比例（传图片的宽/高）"""
        r = self._clean_ratio(ratio)
        if abs(r - self._ratio) > 1e-6:
            self._ratio = r
            self._apply()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply()

    def showEvent(self, event):
        super().showEvent(event)
        self._apply()

    def _apply(self):
        if not self._auto_size:
            return
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            return
        tw = min(w, int(round(h * self._ratio)))
        th = int(round(tw / self._ratio))
        if th > h:                      # 四舍五入后可能超出，回退一步
            th, tw = h, int(round(h * self._ratio))
        tw, th = max(1, tw), max(1, th)
        if self._child.width() != tw or self._child.height() != th:
            self._child.setFixedSize(tw, th)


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
        # 画布：深色视口（图像是焦点，叠加的框线/文字对比度最好），配色取自主题
        self.setStyleSheet(
            f"background-color: {theme.CANVAS};"
            f" border: 1px solid {theme.CANVAS_BORDER};"
            f" border-radius: {theme.R_CTRL}px; color: {theme.CANVAS_TEXT};"
        )
        self._size_cb = None           # 图片尺寸变化回调（见 set_size_callback）

        # 图像数据
        self.qt_pixmap = None          # 原始 QPixmap（用于最终绘制）
        self.img_width = 0
        self.img_height = 0
        self._fit_cache = None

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

        # 预览页可始终直绘可见区域。其他画布仅缓存能放进视口的缩小图。
        self.region_render = False

        # 视图「意图」：决定控件尺寸变化时怎么自动适配
        #   None                  = 用户已手动缩放/平移，不再自动改变视角
        #   ('fit',)              = 保持整图适应
        #   ('focus', rect, ...)  = 保持聚焦到该图像坐标矩形
        # 必要性：后台 Tab 里的控件从没拿到过真实尺寸（一直是默认 640x480），
        # 若只在 set_image 时适配一次，切过去就会「图很小、框很大」——
        # 所以尺寸一变就按这个意图重新适配。
        self._auto_view = ('fit',)

        # 绑定事件
        self.mousePressEvent = self._on_mouse_press
        self.mouseMoveEvent = self._on_mouse_move
        self.mouseReleaseEvent = self._on_mouse_release
        self.wheelEvent = self._on_wheel
        self.paintEvent = self._on_paint
        self.resizeEvent = self._on_resize

    # ---------- 公共接口 ----------
    def set_size_callback(self, fn):
        """图片尺寸变化时回调 ``fn(img_width, img_height)``。

        图像显示区外面通常套一层 :class:`AspectRatioFrame`，靠这个回调在换图时
        把框的宽高比同步成新图片的比例（否则宽高比不一致就会在两侧留空条）。
        """
        self._size_cb = fn

    def set_image(self, cv_img, detections=None, reset_view=True):
        """
        设置图像和检测结果（图像坐标系）。

        自动适配规则（配合 _auto_view 意图）：
        - 首张图一定按控件大小适配（此时没有「用户的视角」需要保留）；
        - reset_view=True 且图像尺寸变化时重新适配；
        - reset_view=False 时保留视角，但若用户从未手动缩放/平移过仍会适配
          （摄像头/桌面/视频首帧走这条，否则会以 100% 原尺寸裁切显示）。
        另外控件尺寸变化时（拖窗口、切到本页）会自动按意图重新适配。
        """
        if cv_img is None or not hasattr(cv_img, 'size') or cv_img.size == 0:
            return
        h, w = cv_img.shape[:2]

        first_load = self.img_width == 0 or self.img_height == 0
        size_changed = (self.img_width != w or self.img_height != h)

        self.qt_pixmap = cv_img_to_qt(cv_img)
        self._fit_cache = None
        self.img_width = w
        self.img_height = h
        # 通知外部（AspectRatioFrame 靠它把显示框锁成图片的宽高比）
        if (first_load or size_changed) and self._size_cb is not None:
            try:
                self._size_cb(w, h)
            except Exception:
                pass
        self.detections = list(detections) if detections else []
        # 清空 fallback 文字，避免覆盖图像
        if self.text():
            self.setText("")
        # 需要重新适配的三种情况：
        #  1) 本控件的首张图 —— 没有任何「用户视角」需要保留
        #  2) 调用方要求复位（reset_view=True）且图像尺寸发生了变化
        #  3) 调用方要求保留视角、但用户其实从未手动缩放/平移过（_auto_view 还在）
        #     —— 摄像头/桌面/视频的首帧属于这类，否则会以 100% 原尺寸裁切显示
        if first_load or (size_changed and (reset_view or self._auto_view is not None)):
            self.fit_to_window()
        else:
            self.update()

    def clear_image(self):
        """清除图像与检测框，回到文字占位状态"""
        self.qt_pixmap = None
        self._fit_cache = None
        self.img_width = self.img_height = 0
        self.detections = []
        self._auto_view = ('fit',)
        self.update()

    def fit_to_window(self):
        """等比缩放到刚好适合当前控件大小，居中显示（并把视图意图记为「整图适应」）"""
        self._auto_view = ('fit',)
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

    def focus_on_rect(self, x1, y1, x2, y2, pad=0.14, max_scale=None):
        """把图像坐标矩形 (x1,y1)-(x2,y2) 居中放大到控件视野内。

        用于「定位到某个小目标」：自动算出刚好容纳该矩形（外加 pad 比例边距）
        的缩放比，并平移使矩形中心落在控件中心。
        """
        if self.qt_pixmap is None or self.img_width <= 0 or self.img_height <= 0:
            return False
        if self.width() <= 0 or self.height() <= 0:
            return False

        x1, x2 = sorted((float(x1), float(x2)))
        y1, y2 = sorted((float(y1), float(y2)))
        # 夹到图像范围内，容忍标注越界
        x1 = max(0.0, min(float(self.img_width), x1))
        x2 = max(0.0, min(float(self.img_width), x2))
        y1 = max(0.0, min(float(self.img_height), y1))
        y2 = max(0.0, min(float(self.img_height), y2))

        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        vw = max(1.0, bw * (1.0 + 2 * pad))
        vh = max(1.0, bh * (1.0 + 2 * pad))

        scale = min(self.width() / vw, self.height() / vh)
        upper = self.max_scale if max_scale is None else max_scale
        self.scale_factor = max(self.min_scale, min(upper, scale))

        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        self.offset = QPoint(
            int(self.width() / 2.0 - cx * self.scale_factor),
            int(self.height() / 2.0 - cy * self.scale_factor),
        )
        # 记住「聚焦这个矩形」的意图：窗口尺寸变化后按新尺寸重新聚焦，而不是被 fit 冲掉
        self._auto_view = ('focus', (x1, y1, x2, y2), pad, max_scale)
        self.update()
        return True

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
            # 用户开始手动平移 -> 退出「自适应」，之后尺寸变化不再改视角
            self._auto_view = None

    def _on_mouse_move(self, event):
        if self.panning and self.last_mouse_pos is not None:
            delta = event.position().toPoint() - self.last_mouse_pos
            self.offset += delta
            self.last_mouse_pos = event.position().toPoint()
            if not delta.isNull():
                self._auto_view = None   # 真的拖动了才算用户接管视角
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
        # 用户手动缩放过 -> 退出「自适应」
        self._auto_view = None
        self.update()

    def reapply_auto_view(self):
        """按当前「视图意图」重新适配（控件尺寸变化 / 页面刚拿到真实尺寸时调用）"""
        v = self._auto_view
        if v is None or self.qt_pixmap is None:
            self.update()
            return
        if v[0] == 'fit':
            self.fit_to_window()
        else:
            _, (x1, y1, x2, y2), pad, max_scale = v
            self.focus_on_rect(x1, y1, x2, y2, pad=pad, max_scale=max_scale)

    def _on_resize(self, event):
        super().resizeEvent(event)
        # 尺寸一变就按意图重新适配（拖窗口、或后台 Tab 第一次拿到真实尺寸）
        self.reapply_auto_view()

    def _on_paint(self, event):
        painter = QPainter(self)
        try:
            # 画布底色统一取自 theme.CANVAS（深色视口，框线/十字线在它上面才够清楚）
            painter.fillRect(self.rect(), QColor(theme.CANVAS))
            if self.qt_pixmap is None:
                painter.setPen(QColor(theme.CANVAS_TEXT))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text() or "等待输入...")
                return

            width = self.img_width * self.scale_factor
            height = self.img_height * self.scale_factor
            target = QRectF(self.offset.x(), self.offset.y(), width, height)
            dpr = self.devicePixelRatioF()
            if (not self.region_render and self.scale_factor * dpr < 1
                    and width <= self.width() and height <= self.height()):
                size = (max(1, round(width * dpr)), max(1, round(height * dpr)))
                key = (*size, dpr)
                if self._fit_cache is None or self._fit_cache[0] != key:
                    scaled = self.qt_pixmap.scaled(
                        *size, Qt.AspectRatioMode.IgnoreAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    scaled.setDevicePixelRatio(dpr)
                    self._fit_cache = (key, scaled)
                painter.drawPixmap(self.offset, self._fit_cache[1])
            else:
                self._fit_cache = None
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                draw_visible_pixmap(painter, self.qt_pixmap, target, QRectF(self.rect()))
        finally:
            painter.end()
