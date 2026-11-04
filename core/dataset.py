# -*- coding: utf-8 -*-
"""
数据集管理模块 DatasetModule
================================
设计参考（开源生态成熟思路的本地化落地）：
- FiftyOne (Voxel51)                        : 可视化浏览、按类别筛选、分布一眼可见
- Roboflow                                  : 数据健康度总览（图数/标注/类别/格式）
- Datumaro (Intel)                          : 标注自动识别（VOC XML / YOLO txt / images->labels）

当前功能：扫描统计 / 类别实例分布（滚轮浏览）/ 按类别筛选 / 随机抽样 /
         逐图预览 + 居中聚焦到目标类别标注。
核心原则：
1) 只读源数据 —— 本模块只读不写，绝不修改原数据集；
2) 自动识别标注格式 —— 每张图优先找同名 .xml(VOC)，否则同名 .txt(YOLO 归一化)，
   再回退 images/xxx -> labels/xxx 的 Ultralytics 布局；
3) XML 中历史遗留的纯数字 name / TXT 的 class id，在加载"类别名列表"
   (data.yaml 或 classes.txt) 后可回译为中文。
"""
import random
import math
from pathlib import Path
from collections import OrderedDict, defaultdict

import cv2
import xml.etree.ElementTree as ET

from PyQt6.QtCore import Qt, QTimer, QRectF, QSize, pyqtSignal
from PyQt6.QtGui import QPainter, QColor, QPen, QFont, QFontMetrics
from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel, QComboBox, QSpinBox, QPushButton,
    QGroupBox, QVBoxLayout, QHBoxLayout, QLineEdit, QCheckBox, QCompleter,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QAbstractItemView, QFileDialog, QMessageBox, QScrollArea,
    QSplitter, QPlainTextEdit, QDialog,
)

from .utils import (ZoomableImageLabel, set_variant, imread_unicode,
                    AspectRatioFrame, DEFAULT_IMAGE_RATIO)
from . import theme

# ---------------------------------------------------------------------------
# 常量与颜色
# ---------------------------------------------------------------------------
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}

# 类别色盘分两套：预览框画在**深色画布**上（要亮），分布图条画在**浅色面板**上（要深）。
# 混用会出现「浅黄条在白底上看不见」这类问题。
PALETTE = theme.PALETTE            # 深色画布上的叠加框
CHART_PALETTE = theme.PALETTE_LIGHT  # 浅色面板上的条形图


def class_color(name):
    """预览框取色（深色画布用）"""
    return PALETTE[sum(ord(c) for c in str(name)) % len(PALETTE)]


def chart_color(name):
    """分布图取色（浅色面板用）"""
    return CHART_PALETTE[sum(ord(c) for c in str(name)) % len(CHART_PALETTE)]


def _name_from_id(cid, class_names=None):
    """txt class id -> 显示名"""
    if class_names is not None and 0 <= cid < len(class_names):
        return class_names[cid]
    return f"类#{cid}"


def _resolve_name(raw, class_names=None):
    """XML name 归一化：纯数字且已加载类别列表时回译为中文；否则保留原样"""
    s = (raw or '').strip()
    if not s:
        return None
    if s.isdigit() and class_names is not None:
        i = int(s)
        return class_names[i] if i < len(class_names) else f"类#{s}"
    return s


# ---------------------------------------------------------------------------
# 纯函数：标注文件定位 / 解析（无 GUI 依赖，便于测试）
# ---------------------------------------------------------------------------
def find_label_path(img_path):
    """
    返回 (label_path, fmt)。查找顺序：
    1) 同目录同名 .xml
    2) 同目录同名 .txt
    3) images -> labels 兄弟目录同名 .xml / .txt（Ultralytics 布局）
    """
    for suffix, fmt in (('.xml', 'xml'), ('.txt', 'txt')):
        p = img_path.with_suffix(suffix)
        if p.is_file():
            return p, fmt
    if 'images' in img_path.parts:
        idx = len(img_path.parts) - 1 - img_path.parts[::-1].index('images')
        base = Path(*img_path.parts[:idx], 'labels', *img_path.parts[idx + 1:])
        for suffix, fmt in (('.xml', 'xml'), ('.txt', 'txt')):
            cand = base.with_suffix(suffix)
            if cand.is_file():
                return cand, fmt
    return None, None


class LabelFormatError(ValueError):
    """标注无法完整解析；调用方不能把不完整结果写回源文件。"""


def read_xml_objects(xml_path, class_names=None):
    """解析 VOC XML -> [{cls_id, name, x1,y1,x2,y2}]（像素坐标）"""
    objs = []
    try:
        root = ET.parse(str(xml_path)).getroot()
        if root.tag != 'annotation':
            raise ValueError("缺少 VOC annotation 根节点")
        # 读取 XML 内声明尺寸（若存在，供 txt 归一化）
        w_el, h_el = root.find('size/width'), root.find('size/height')
        img_w = int(w_el.text) if (w_el is not None and w_el.text) else None
        img_h = int(h_el.text) if (h_el is not None and h_el.text) else None
        for obj in root.findall('object'):
            name_el = obj.find('name')
            bnd = obj.find('bndbox')
            if name_el is None or bnd is None:
                raise ValueError("object 缺少 name 或 bndbox")
            raw = (name_el.text or '').strip()
            name = _resolve_name(raw, class_names)
            if not name:
                raise ValueError("object 类别名为空")
            x1, x2 = sorted((int(float(bnd.findtext('xmin'))),
                             int(float(bnd.findtext('xmax')))))
            y1, y2 = sorted((int(float(bnd.findtext('ymin'))),
                             int(float(bnd.findtext('ymax')))))
            if x2 <= x1 or y2 <= y1:
                raise ValueError("object 检测框宽高必须大于 0")
            # 类别索引：有类别表时按名称查；无类别表且为纯数字名时原样当索引（历史遗留）
            if class_names is not None:
                cid = class_names.index(name) if name in class_names else -1
            else:
                cid = int(raw) if raw.isdigit() else -1
            objs.append({'cls_id': cid, 'name': name, 'raw': raw,
                         'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'w': img_w, 'h': img_h})
    except (OSError, ET.ParseError, ValueError, TypeError, OverflowError) as exc:
        raise LabelFormatError(f"{Path(xml_path).name} 不是有效的 VOC 检测标注: {exc}") from exc
    return objs


def read_txt_annotations(txt_path):
    """读取检测框 TXT，先验证整文件，拒绝其他任务格式与非法坐标。"""
    txt_path = Path(txt_path)
    try:
        text = txt_path.read_text(encoding='utf-8-sig')
    except (OSError, UnicodeError) as exc:
        raise LabelFormatError(f"无法读取 {txt_path.name}: {exc}") from exc
    rows = []
    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        reason = None
        if len(parts) != 5:
            reason = "检测标注必须恰好为 5 列：class_id cx cy width height"
        else:
            try:
                if not parts[0].isascii() or not parts[0].isdigit():
                    raise ValueError("类别 ID 必须是十进制非负整数")
                cid = int(parts[0])
                cx, cy, bw, bh = (float(v) for v in parts[1:])
                if cid < 0:
                    reason = "class_id 必须是非负整数"
                elif not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
                    reason = "坐标必须为有限数值"
                elif not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                    reason = "中心坐标须在 0～1，宽高须大于 0 且不超过 1"
                # 六位小数保存会产生至多约 1e-6 的边界误差。
                elif (cx - bw / 2 < -1e-6 or cy - bh / 2 < -1e-6
                      or cx + bw / 2 > 1 + 1e-6 or cy + bh / 2 > 1 + 1e-6):
                    reason = "检测框超出图片边界"
            except (ValueError, OverflowError):
                reason = "class_id 必须是整数，坐标必须是数值"
        if reason:
            raise LabelFormatError(f"{txt_path.name} 第 {line_no} 行：{reason}")
        rows.append((cid, cx, cy, bw, bh))
    return rows


def read_txt_objects(txt_path, img_w, img_h, class_names=None):
    """完整验证检测 TXT 后换算为像素；无效文件抛出 LabelFormatError。"""
    objs = []
    for cid, cx, cy, bw, bh in read_txt_annotations(txt_path):
        # 用 round 而非 int()：1/480 这类归一化值有浮点噪声，截断会造成 1px 系统性偏移，
        # 导致 XML->TXT->XML 往返坐标漂移。
        x1 = int(round(max(0.0, (cx - bw / 2.0) * img_w)))
        y1 = int(round(max(0.0, (cy - bh / 2.0) * img_h)))
        x2 = int(round(min(float(img_w), (cx + bw / 2.0) * img_w)))
        y2 = int(round(min(float(img_h), (cy + bh / 2.0) * img_h)))
        objs.append({'cls_id': cid, 'name': _name_from_id(cid, class_names),
                     'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'w': img_w, 'h': img_h})
    return objs


def read_objects(sample, class_names=None):
    """按 sample 的 fmt 自动选择解析器（需要图像尺寸以渲染/换算 txt）"""
    img = imread_unicode(str(sample['img']))
    if img is None:
        return img, []
    h, w = img.shape[:2]
    objs = []
    if sample['label'] and sample['fmt'] == 'xml':
        try:
            objs = read_xml_objects(sample['label'], class_names)
            sample['label_error'] = None
        except LabelFormatError as exc:
            sample['label_error'] = str(exc)
        for o in objs:                       # 补齐缺失尺寸（xml 无 size 时用真实图）
            o.setdefault('w', w)
            o['w'] = o['w'] or w
            o['h'] = o['h'] or h
    elif sample['label'] and sample['fmt'] == 'txt':
        try:
            objs = read_txt_objects(sample['label'], w, h, class_names)
            sample['label_error'] = None
        except LabelFormatError as exc:
            sample['label_error'] = str(exc)
    return img, objs


# ---------------------------------------------------------------------------
# 纯函数：扫描文件夹
# ---------------------------------------------------------------------------
def scan_folder(root, class_names=None, progress_cb=None):
    """
    递归扫描数据集目录。
    返回 (samples, stats, class_stats)：
    - samples: [{img, label, fmt, n, classes(list), has_digit_name}]
    - stats  : {imgs, labeled, empty_label, unlabeled, xml, txt, objs, mean, classes, has_digit}
    - class_stats: 按首现顺序 [(name, 实例数, 图数)]
    """
    samples = []
    cls_map = OrderedDict()        # name -> {'objs':int, 'imgs':set}
    stats = dict(imgs=0, labeled=0, empty_label=0, invalid_label=0, unlabeled=0,
                 xml=0, txt=0, objs=0, has_digit=False)
    files = sorted(p for p in Path(root).rglob('*') if p.is_file() and p.suffix.lower() in IMG_EXTS)
    total = len(files)
    for idx, img_path in enumerate(files):
        label, fmt = find_label_path(img_path)
        n = 0
        classes = []
        digit = False
        label_error = None
        if label:
            stats['xml' if fmt == 'xml' else 'txt'] += 1
            if fmt == 'xml':
                try:
                    for o in read_xml_objects(label, class_names):
                        # 未解析数字名：未加载类别表，或数字索引越界
                        if (o['raw'].isdigit() and (class_names is None
                                                    or int(o['raw']) >= len(class_names))):
                            digit = True
                        n += 1
                        classes.append(o['name'])
                except LabelFormatError as exc:
                    label_error = str(exc)
                    stats['invalid_label'] += 1
            else:  # 与预览共用整文件校验，错误标注不计作背景或有效实例。
                try:
                    for cid, _cx, _cy, _bw, _bh in read_txt_annotations(label):
                        digit = digit or cid >= (len(class_names) if class_names else 0)
                        n += 1
                        classes.append(_name_from_id(cid, class_names))
                except LabelFormatError as exc:
                    label_error = str(exc)
                    stats['invalid_label'] += 1
        # 收集类别统计
        uniq = []
        for c in classes:
            if c not in cls_map:
                cls_map[c] = {'objs': 0, 'imgs': set()}
                uniq.append(c)
            cls_map[c]['objs'] += 1
            cls_map[c]['imgs'].add(idx)
        if n == 0 and label is not None and not label_error:
            stats['empty_label'] += 1
        samples.append({
            'img': img_path, 'label': label, 'fmt': fmt,
            'n': n, 'classes': list(dict.fromkeys(classes)), 'has_digit': digit,
            'label_error': label_error,
        })
        stats['imgs'] += 1
        stats['objs'] += n
        if label is not None:
            stats['labeled'] += 1
        else:
            stats['unlabeled'] += 1
        stats['has_digit'] = stats['has_digit'] or digit
        if progress_cb and (idx % 200 == 0 or idx == total - 1):
            progress_cb(idx + 1, total)

    class_stats = [(name, v['objs'], len(v['imgs'])) for name, v in cls_map.items()]
    stats['classes'] = len(class_stats)
    stats['mean'] = (stats['objs'] / stats['labeled']) if stats['labeled'] else 0.0
    return samples, stats, class_stats


# ---------------------------------------------------------------------------
# GUI：类别分布条形图（自绘，无第三方图表依赖）
# ---------------------------------------------------------------------------
class ClassBarChart(QWidget):
    """横向条形图：每行 = 类别名 + 实例数色条 + 计数。

    - 高度随类别数自动扩展（由 set_data 设置），**不套滚动条**，全部类别一次列完。
    - **色条按框数分级**（不是按类别名取色了）：≥1000 绿、500~1000 黄、<500 红。
    - **点击整栏**发 ``clicked``（无参），由外部弹一张完整的「所有类别数量」表。
    """

    ROW_H = 20        # 每行像素高
    PAD_TOP = 8
    PAD_BOT = 10

    # 框数分级阈值（按实例框数，不是图数）
    THRESH_GREEN = 1000
    THRESH_YELLOW = 500

    clicked = pyqtSignal()               # 点击整栏 -> 外部弹完整表

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data = []
        self.setMinimumHeight(60)
        self.setMinimumWidth(120)      # 没有它，放进 widgetResizable 的 QScrollArea 时宽度会塌成 0
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self):
        return QSize(240, max(60, self.height()))

    def set_data(self, data):
        """data: [(name, objs, imgs)]，按降序排列或保持传入顺序（调用方负责）"""
        self._data = list(data)
        if data:
            new_h = self.PAD_TOP + self.PAD_BOT + len(data) * self.ROW_H
            self.setFixedHeight(max(60, new_h))
        else:
            self.setFixedHeight(60)
        self.update()

    @staticmethod
    def _bar_color(objs):
        """按框数分级取色：≥1000 绿 / 500~1000 黄 / <500 红"""
        if objs >= ClassBarChart.THRESH_GREEN:
            return QColor(theme.OK)
        if objs >= ClassBarChart.THRESH_YELLOW:
            return QColor(theme.WARN)
        return QColor(theme.DANGER)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            w = self.width()
            # 面板底色取自主题（滚入滚动区后仍与主题一致）
            p.fillRect(self.rect(), QColor(theme.SURFACE))
            if not self._data:
                p.setPen(QColor(theme.TEXT_MUTE))
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "暂无数据")
                return
            data = self._data
            max_objs = max((d[1] for d in data), default=1) or 1

            fm = QFontMetrics(p.font())
            row_h = self.ROW_H
            name_w = 118
            cnt_w = 92
            bar_x0 = 10 + name_w
            bar_w_max = max(20, w - 20 - name_w - cnt_w)
            y = self.PAD_TOP
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            for name, objs, imgs in data:
                # 类别名（超长省略）
                p.setPen(QColor(theme.TEXT))
                elided = fm.elidedText(str(name), Qt.TextElideMode.ElideRight, name_w - 4)
                p.drawText(QRectF(10, y, name_w - 4, row_h),
                           Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)
                # 色条（按框数分级：绿/黄/红）
                bw = max(4, int(bar_w_max * objs / max_objs))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(self._bar_color(objs))
                p.drawRoundedRect(QRectF(bar_x0, y + row_h * 0.22, bw, row_h * 0.56), 3, 3)
                # 计数
                p.setPen(QColor(theme.TEXT_SUB))
                p.drawText(QRectF(bar_x0 + bar_w_max + 2, y, cnt_w - 2, row_h),
                           Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                           f"{objs} 框 · {imgs} 图")
                y += row_h
        finally:
            p.end()


# ---------------------------------------------------------------------------
# GUI：可叠加标签框的预览图控件
# ---------------------------------------------------------------------------
class DatasetPreviewLabel(ZoomableImageLabel):
    """
    在 ZoomableImageLabel 基础上叠加标注框 + 中文类别名。
    框与文字使用 QPainter（Qt 字体渲染，天然支持中文），几何经 img_to_screen 换算。
    - 支持「高亮某类别」：传入 highlight 后，其余类别的框与标签整体淡化，
      以便在一张图里一眼分辨出要找的目标；
    - 开启区域渲染（region_render）：放大到几十像素的小目标时不会生成超大中间位图。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._objs = []
        self._highlight = None
        self.region_render = True
        self.paintEvent = self._on_paint  # 覆盖基类同名 monkey-patch

    def set_objects(self, objs, highlight=None):
        self._objs = list(objs)
        self._highlight = highlight
        self.update()

    def highlight(self):
        return self._highlight

    def _on_paint(self, event):
        super()._on_paint(event)          # 先画底图
        if not self._objs or self.qt_pixmap is None:
            return
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            # 下限 2px：整图/低倍率下 1px 抗锯齿线会被背景噪点吃掉，看不清框在哪
            pen_w = max(2, min(10, int(2.2 * self.scale_factor)))
            font = QFont()
            fs = int(12 * self.scale_factor)
            fs = max(10, min(30, fs))
            font.setPixelSize(fs)
            font.setBold(True)
            painter.setFont(font)
            fm = QFontMetrics(font)
            # 需要像素面积才显示文字（缩太小只画框）
            show_label = fs >= 12
            hi = str(self._highlight) if self._highlight else None
            for o in self._objs:
                sx1, sy1 = self.img_to_screen(o['x1'], o['y1'])
                sx2, sy2 = self.img_to_screen(o['x2'], o['y2'])
                dimmed = hi is not None and str(o['name']) != hi
                col = QColor(class_color(str(o['name'])))
                if dimmed:
                    col.setAlpha(70)
                painter.setPen(QPen(col, pen_w if not dimmed else max(1, pen_w - 1)))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(min(sx1, sx2), min(sy1, sy2),
                                 abs(sx2 - sx1), abs(sy2 - sy1))
                if show_label:
                    txt = str(o['name'])
                    tw = fm.horizontalAdvance(txt) + 8
                    th = fs + 6
                    lx = min(sx1, sx2)
                    ly = min(sy1, sy2)
                    ty = ly - th if ly - th >= 0 else ly
                    # 半透明底 + 文字（淡化时整体降低不透明度）
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(0, 0, 0, 90 if dimmed else 150))
                    painter.drawRoundedRect(QRectF(lx, ty, tw, th), 3, 3)
                    tc = QColor('#ffffff')
                    if dimmed:
                        tc.setAlpha(95)
                    painter.setPen(tc)
                    painter.drawText(QRectF(lx, ty, tw, th), Qt.AlignmentFlag.AlignCenter, txt)
        finally:
            painter.end()


# ---------------------------------------------------------------------------
# 主模块
# ---------------------------------------------------------------------------
class DatasetModule:
    def __init__(self, parent):
        self.parent = parent
        self.root = None                 # 数据集根目录 Path
        self.samples = []                # scan_folder 结果
        self.stats = {}
        self.class_stats = []            # [(name, objs, imgs)]
        self.class_names = None          # 已加载的类别名列表（txt/数字回译/导出索引）
        self.class_names_src = None
        self._vis_rows = []              # 表格当前显示行 -> samples 索引
        self._subset = None              # 随机抽样子集（set of sample idx），None=不过滤
        self._filter_name = None         # 类别筛选
        self._pv_objs = []               # 当前预览图的标注框（供聚焦/淡化复用，避免重读大图）
        self._loading = False

    # ================= UI =================
    @staticmethod
    def _section_label(layout, text):
        """卡片内的小节标题（把子区块并进同一张卡片时用，少一层分组边框）"""
        lab = QLabel(text)
        lab.setStyleSheet(
            f"color:{theme.TEXT_SUB};font-size:{theme.FS_SMALL}px;font-weight:600;"
            f"background:transparent;padding-top:8px;")
        layout.addWidget(lab)
        return lab

    def init_ui(self, tab_dataset):
        # 整体纵向：上=左栏+中央两栏，下=底部日志
        outer = QVBoxLayout(tab_dataset)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        outer.addLayout(top_row, 1)

        # ---------- 左控制栏 ----------
        left_pane = QWidget()
        left_pane.setFixedWidth(330)
        left = QVBoxLayout(left_pane)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(8)

        # 1) 数据源
        g_src = QGroupBox("数据集来源")
        v = QVBoxLayout(g_src)
        self.btn_open_folder = QPushButton("📂 打开数据集文件夹")
        set_variant(self.btn_open_folder, "primary")
        self.btn_open_folder.clicked.connect(self.choose_folder)
        v.addWidget(self.btn_open_folder)
        self.edit_root = QLineEdit()
        self.edit_root.setReadOnly(True)
        self.edit_root.setPlaceholderText("尚未选择文件夹")
        v.addWidget(self.edit_root)
        self.btn_rescan = QPushButton("🔄 重新扫描")
        self.btn_rescan.setEnabled(False)
        self.btn_rescan.clicked.connect(self._do_scan)
        v.addWidget(self.btn_rescan)

        # 类别名列表（可选）：原来单占一个分组框（只有一个按钮 + 一句说明），
        # 属于空壳分组，并进「数据集来源」同一张卡片，少一层边框。
        self._section_label(v, "类别名列表（可选）")
        h = QHBoxLayout()
        self.edit_names = QLineEdit()
        self.edit_names.setReadOnly(True)
        self.edit_names.setPlaceholderText("未加载")
        self.btn_names = QPushButton("…")
        self.btn_names.setFixedWidth(34)
        self.btn_names.setToolTip("加载类别名列表（.txt / data.yaml names），用于回译数字名")
        self.btn_names.clicked.connect(self.load_class_names)
        h.addWidget(self.edit_names, 1)
        h.addWidget(self.btn_names)
        v.addLayout(h)
        note = QLabel("用于回译历史数字名 / 输出 data.yaml names；含 txt 或数字 xml 时必须加载")
        note.setWordWrap(True)
        note.setStyleSheet(f"color:{theme.TEXT_MUTE};font-size:{theme.FS_SMALL}px;background:transparent;")
        v.addWidget(note)
        left.addWidget(g_src)

        # 3) 统计总览
        g_sum = QGroupBox("统计总览")
        v = QVBoxLayout(g_sum)
        self.summary_label = QLabel("点击上方按钮选择一个数据集文件夹开始")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextFormat(Qt.TextFormat.RichText)
        self.summary_label.setStyleSheet("font-size:13px;")
        v.addWidget(self.summary_label)
        left.addWidget(g_sum)

        # 4) 类别筛选 / 抽样
        g_filter = QGroupBox("按类别筛选")
        v = QVBoxLayout(g_filter)
        v.addWidget(QLabel("找出包含某个类别的全部图片："))
        self.filter_combo = QComboBox()
        self.filter_combo.setEditable(True)                       # 支持输入类别名搜索
        self.filter_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.filter_combo.lineEdit().setPlaceholderText("输入类别名搜索，或点开下拉选择")
        self.filter_combo.lineEdit().returnPressed.connect(self._on_filter_text)
        cp = self.filter_combo.completer()
        if cp is not None:
            cp.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
            cp.setFilterMode(Qt.MatchFlag.MatchContains)          # 输入“二化”也能命中“二化螟”
            cp.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.filter_combo.currentIndexChanged.connect(self._on_filter_changed)
        v.addWidget(self.filter_combo)
        self.filter_state_label = QLabel("")
        self.filter_state_label.setWordWrap(True)
        self.filter_state_label.setStyleSheet(
            f"color:{theme.ACCENT};font-size:{theme.FS_SMALL}px;background:transparent;")
        v.addWidget(self.filter_state_label)
        self.chk_focus = QCheckBox("🎯 自动居中放大到该类标注")
        self.chk_focus.setChecked(True)
        self.chk_focus.setToolTip("选中某类别后，预览会自动缩放并居中到该类别的标注框，\n"
                                  "这样在大图里也能看清小目标的标注情况")
        self.chk_focus.toggled.connect(lambda _=False: self._refocus())
        v.addWidget(self.chk_focus)
        hf = QHBoxLayout()
        hf.addWidget(QLabel("聚焦方式"))
        self.combo_focus_mode = QComboBox()
        self.combo_focus_mode.addItem("全部实例（看整体）", "union")
        self.combo_focus_mode.addItem("单个实例（看清细节）", "largest")
        self.combo_focus_mode.setToolTip("一张图里有多个该类目标时：\n"
                                         "全部实例 = 缩放到能同时容纳它们（倍数偏小）\n"
                                         "单个实例 = 只对准最大的那个（放得更大、更清楚）")
        self.combo_focus_mode.currentIndexChanged.connect(lambda _=0: self._refocus())
        hf.addWidget(self.combo_focus_mode, 1)
        v.addLayout(hf)
        self.chk_dim = QCheckBox("淡化其它类别的框")
        self.chk_dim.setChecked(True)
        self.chk_dim.toggled.connect(lambda _=False: self._rehighlight())
        v.addWidget(self.chk_dim)

        v.addWidget(QLabel("随机抽样（在当前筛选结果内）："))
        h = QHBoxLayout()
        h.addWidget(QLabel("抽"))
        self.spin_sample = QSpinBox()
        self.spin_sample.setRange(1, 10000)
        self.spin_sample.setValue(20)
        self.btn_sample = QPushButton("抽 N 张")
        self.btn_sample.clicked.connect(self._apply_sample)
        h.addWidget(self.spin_sample)
        h.addWidget(self.btn_sample, 1)
        v.addLayout(h)
        self.btn_clear_sample = QPushButton("× 重置抽样，显示全部")
        set_variant(self.btn_clear_sample, "ghost")
        self.btn_clear_sample.clicked.connect(self._clear_sample)
        self.btn_clear_sample.setEnabled(False)
        v.addWidget(self.btn_clear_sample)
        self.sample_state_label = QLabel("")
        self.sample_state_label.setStyleSheet(
            f"color:{theme.WARN};font-size:{theme.FS_SMALL}px;background:transparent;")
        v.addWidget(self.sample_state_label)
        left.addWidget(g_filter)
        left.addStretch(1)

        # ---------- 中央区：分布图 + 表格 | 预览 ----------
        splitter = QSplitter(Qt.Orientation.Horizontal)
        center_left = QWidget()
        cl = QVBoxLayout(center_left)
        cl.setContentsMargins(0, 0, 0, 0)

        # 类别分布：高度随类别数自动撑开，一次列完所有类别，**不套滚动条**；
        # 点击整个这一栏 -> 弹一张完整的「所有类别数量」表
        g_chart = QGroupBox("类别实例分布（点击查看完整表）")
        cv_ = QVBoxLayout(g_chart)
        cv_.setContentsMargins(6, 4, 6, 6)
        self.chart = ClassBarChart()
        self.chart.setMinimumHeight(60)
        # 点击整栏弹完整表（去掉行级点击/悬停，之前的 _on_class_clicked 已删）
        self.chart.clicked.connect(self._show_class_table)
        cv_.addWidget(self.chart)
        cl.addWidget(g_chart, 0)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["文件名", "标注", "实例", "类别", "尺寸"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.table.currentCellChanged.connect(self._on_row_changed)
        cl.addWidget(self.table, 1)
        splitter.addWidget(center_left)

        right_pane = QWidget()
        rl = QVBoxLayout(right_pane)
        rl.setContentsMargins(0, 0, 0, 0)
        self.preview_name_label = QLabel("在左侧表格选择图片预览")
        self.preview_name_label.setStyleSheet(
            f"color:{theme.TEXT_SUB};font-size:{theme.FS}px;background:transparent;")
        self.preview_name_label.setWordWrap(True)
        rl.addWidget(self.preview_name_label)

        # 浏览 + 视角控制条
        nav = QHBoxLayout()
        nav.setSpacing(6)
        self.btn_prev = QPushButton("◀ 上一张")
        set_variant(self.btn_prev, "ghost")
        self.btn_prev.setToolTip("上一张（筛选结果内）")
        self.btn_prev.clicked.connect(lambda: self._goto(-1))
        self.btn_next = QPushButton("下一张 ▶")
        set_variant(self.btn_next, "ghost")
        self.btn_next.setToolTip("下一张（筛选结果内）")
        self.btn_next.clicked.connect(lambda: self._goto(1))
        self.nav_label = QLabel("0 / 0")
        self.nav_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.nav_label.setStyleSheet(
            f"color:{theme.TEXT_SUB};font-size:{theme.FS_SMALL}px;background:transparent;")
        self.btn_refocus = QPushButton("🎯 聚焦")
        self.btn_refocus.setToolTip("重新居中放大到当前筛选类别的标注框")
        self.btn_refocus.clicked.connect(self._refocus)
        self.btn_fitview = QPushButton("⤢ 整图")
        set_variant(self.btn_fitview, "ghost")
        self.btn_fitview.setToolTip("恢复整图适应窗口")
        self.btn_fitview.clicked.connect(self._fit_view)
        nav.addWidget(self.btn_prev)
        nav.addWidget(self.nav_label, 1)
        nav.addWidget(self.btn_next)
        nav.addSpacing(6)
        nav.addWidget(self.btn_refocus)
        nav.addWidget(self.btn_fitview)
        rl.addLayout(nav)

        self.preview_label = DatasetPreviewLabel()
        self.preview_label.setText("点击表格行 → 显示图片与标注框\n滚轮缩放 / 右键拖拽")
        # 套比例框：显示框锁成图片宽高比，图片铺满、两侧不留空条
        self.preview_frame = AspectRatioFrame(self.preview_label,
                                              ratio=DEFAULT_IMAGE_RATIO)
        self.preview_label.set_size_callback(
            lambda iw, ih: self.preview_frame.set_ratio(iw / max(1, ih)))
        rl.addWidget(self.preview_frame, 1)
        splitter.addWidget(right_pane)
        splitter.setSizes([720, 560])
        top_row.addWidget(left_pane)
        top_row.addWidget(splitter, 1)

        # 底部日志
        self.log_edit = QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setMaximumHeight(88)
        self.log_edit.setStyleSheet(
            f"QPlainTextEdit{{background:#fbfcfe;color:{theme.TEXT_SUB};"
            f"font-size:{theme.FS_SMALL}px;border:1px solid {theme.BORDER};"
            f"border-radius:{theme.R_CTRL}px;"
            f"font-family:Consolas,'Microsoft YaHei';}}")
        self.log_edit.setPlaceholderText("运行日志：扫描、导出进度与问题将显示在这里")
        outer.addWidget(self.log_edit)

        # 预览防抖定时器（连续翻行不反复读大图）
        self._pv_timer = QTimer(self.parent)
        self._pv_timer.setSingleShot(True)
        self._pv_timer.setInterval(180)
        self._pv_timer.timeout.connect(self._show_current)

    # ================= 数据集操作 =================
    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self.parent, "选择数据集文件夹（递归扫描）", ".")
        if folder:
            self.root = Path(folder)
            self.edit_root.setText(str(folder))
            self.btn_rescan.setEnabled(True)
            self._do_scan()

    def load_class_names(self):
        """从 data.yaml 或 classes.txt 加载类别名列表，加载后重扫以回译数字名"""
        fname, _ = QFileDialog.getOpenFileName(
            self.parent, '选择类别名文件', '.', "类别文件 (*.yaml *.txt);;YAML (*.yaml);;文本 (*.txt)")
        if not fname:
            return
        try:
            names = None
            if fname.lower().endswith('.yaml'):
                import yaml
                with open(fname, encoding='utf-8') as f:
                    cfg = yaml.safe_load(f) or {}
                nm = cfg.get('names')
                if isinstance(nm, dict):
                    names = [nm[k] for k in sorted(nm.keys(), key=lambda x: int(x) if str(x).isdigit() else x)]
                elif isinstance(nm, list):
                    names = [str(x) for x in nm]
            else:
                names = [ln.strip() for ln in Path(fname).read_text(encoding='utf-8', errors='ignore').splitlines()
                         if ln.strip()]
            if not names:
                QMessageBox.warning(self.parent, "提示", "文件中未解析到类别名")
                return
            self.class_names = names
            self.class_names_src = fname
            self.edit_names.setText(f"{Path(fname).name}（{len(names)} 类）")
            self.log(f"已加载类别列表：{names}")
            if self.root is not None:
                self._do_scan()  # 重新回译
        except Exception as e:
            QMessageBox.critical(self.parent, "错误", f"加载类别失败: {e}")

    def _do_scan(self):
        if self.root is None:
            return
        self.log(f"扫描 {self.root} …")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            samples, stats, class_stats = scan_folder(
                self.root, self.class_names,
                progress_cb=lambda d, t: self.log(f"扫描中 {d}/{t}"))
            self.samples = samples
            self.stats = stats
            self.class_stats = class_stats
        finally:
            QApplication.restoreOverrideCursor()
        self._subset = None
        self._filter_name = None
        self._pv_objs = []
        self._refresh_class_combo()
        self._update_filter_state()
        self.btn_clear_sample.setEnabled(False)
        self.sample_state_label.setText("")
        self._build_table()
        self._refresh_chart()
        self._refresh_summary()
        self.log(f"完成：{stats['imgs']} 张图 / {stats['objs']} 实例 / {stats['classes']} 类")
        for sample in samples:
            if sample.get('label_error'):
                self.log(f"标注无效：{sample['label']}：{sample['label_error']}")

    # ================= 统计 / 展示 =================
    def _refresh_class_combo(self):
        self._loading = True
        try:
            cur = self.filter_combo.currentData()
            self.filter_combo.clear()
            self.filter_combo.addItem("全部图片（含无标注）", None)
            for name, objs, imgs in self.class_stats:
                self.filter_combo.addItem(f"{name}（{objs} 框 / {imgs} 图）", name)
            if cur is not None:
                idx = self.filter_combo.findData(cur)
                if idx >= 0:
                    self.filter_combo.setCurrentIndex(idx)
            else:
                self.filter_combo.setCurrentIndex(0)   # 可编辑下拉：确保落在「全部图片」
        finally:
            self._loading = False

    def _on_filter_changed(self, idx):
        if self._loading:
            return
        if idx < 0:
            # 用户正在输入自由文本，等回车/下拉选择确认后再生效
            return
        self._filter_name = self.filter_combo.currentData()
        self._subset = None
        self._update_filter_state()
        self._build_table()

    def _on_filter_text(self):
        """在下拉框里手动输入类别名后回车：解析成真实的类别条目。

        支持只输入一部分（如“二化”命中“二化螟”）以及粘贴带计数的整条文本。
        """
        txt = self.filter_combo.currentText().strip()
        if not txt:
            self.filter_combo.setCurrentIndex(0)
            return
        name = txt.split('（')[0].strip()          # 去掉「（12 框 / 8 图）」后缀
        idx = self.filter_combo.findData(name)      # 先试精确匹配
        if idx < 0:
            for i in range(self.filter_combo.count()):
                d = self.filter_combo.itemData(i)
                if d and name and (name in str(d) or str(d).startswith(name)):
                    idx = i
                    break
        if idx < 0:
            self.log(f"未找到类别「{name}」，已重置为全部图片")
            idx = 0
        self.filter_combo.setCurrentIndex(idx)

    def _update_filter_state(self):
        if not self._filter_name:
            self.filter_state_label.setText("")
            return
        info = next((c for c in self.class_stats if c[0] == self._filter_name), None)
        if info:
            self.filter_state_label.setText(
                f"已筛选「{self._filter_name}」：{info[2]} 张图 / {info[1]} 个框")
        else:
            self.filter_state_label.setText(f"已筛选「{self._filter_name}」")

    # ---------- 预览视角：居中放大到目标类别的标注 ----------
    def _highlight_name(self):
        """需要淡化其它类别时返回当前筛选类别名；否则 None"""
        if self._filter_name and self.chk_dim.isChecked():
            return self._filter_name
        return None

    def _target_boxes(self):
        """当前筛选类别的标注框（未筛选时为 []）"""
        if not self._filter_name:
            return []
        return [o for o in self._pv_objs if str(o['name']) == str(self._filter_name)]

    def _refocus(self):
        """把预览居中放大到当前筛选类别的标注框；不满足条件时回到整图适应。"""
        if self.preview_label.qt_pixmap is None:
            return
        boxes = self._target_boxes()
        if not (self.chk_focus.isChecked() and boxes):
            self.preview_label.fit_to_window()
            return
        # 多实例时，「全部实例」取并集一次看全；「单个实例」挑面积最大的那个看细节
        if self.combo_focus_mode.currentData() == 'largest':
            b = max(boxes, key=lambda o: (o['x2'] - o['x1']) * (o['y2'] - o['y1']))
            x1, y1, x2, y2 = b['x1'], b['y1'], b['x2'], b['y2']
        else:
            x1 = min(o['x1'] for o in boxes)
            y1 = min(o['y1'] for o in boxes)
            x2 = max(o['x2'] for o in boxes)
            y2 = max(o['y2'] for o in boxes)
        if not self.preview_label.focus_on_rect(x1, y1, x2, y2):
            self.preview_label.fit_to_window()

    def _rehighlight(self):
        """只更新框的绘制（不重读图片），用于切换「淡化其它类别」"""
        self.preview_label.set_objects(self._pv_objs, highlight=self._highlight_name())

    def _fit_view(self):
        self.preview_label.fit_to_window()

    def _goto(self, step):
        """在（筛选后的）结果列表里上/下翻一张"""
        n = self.table.rowCount()
        if n <= 0:
            return
        r = self.table.currentRow()
        r = 0 if r < 0 else r
        r = max(0, min(n - 1, r + step))
        self.table.selectRow(r)
        item = self.table.item(r, 0)
        if item is not None:
            self.table.scrollToItem(item)

    def _update_nav_label(self):
        n = self.table.rowCount()
        r = self.table.currentRow()
        self.nav_label.setText(f"{r + 1} / {n}" if (n and r >= 0) else f"0 / {n}")

    def _apply_sample(self):
        pool = []
        for i, s in enumerate(self.samples):
            if self._filter_name and self._filter_name not in s['classes']:
                continue
            pool.append(i)
        if not pool:
            QMessageBox.information(self.parent, "提示", "当前筛选下没有图片")
            return
        k = min(self.spin_sample.value(), len(pool))
        self._subset = set(random.sample(pool, k))
        self._build_table()
        self.btn_clear_sample.setEnabled(True)
        self.sample_state_label.setText(f"已随机抽样 {k} 张（重置后可回到全部）")

    def _clear_sample(self):
        self._subset = None
        self._build_table()
        self.btn_clear_sample.setEnabled(False)
        self.sample_state_label.setText("")

    def _vis_indexes(self):
        vis = []
        for i, s in enumerate(self.samples):
            if self._filter_name and self._filter_name not in s['classes']:
                continue
            if self._subset is not None and i not in self._subset:
                continue
            vis.append(i)
        return vis

    def _build_table(self):
        self._vis_rows = self._vis_indexes()
        self.table.setRowCount(len(self._vis_rows))
        for r, si in enumerate(self._vis_rows):
            s = self.samples[si]
            fname = QTableWidgetItem(s['img'].name)
            if s.get('label_error'):
                st = QTableWidgetItem("无效")
                st.setForeground(QColor(theme.WARN))
                st.setToolTip(s['label_error'])
                fname.setToolTip(f"{s['img']}\n{s['label_error']}")
            elif s['fmt'] == 'xml':
                st = QTableWidgetItem("XML")
                st.setForeground(QColor('#4caf50'))
            elif s['fmt'] == 'txt':
                st = QTableWidgetItem("TXT")
                st.setForeground(QColor(theme.ACCENT))
            else:
                st = QTableWidgetItem("无")
                st.setForeground(QColor('#888'))
            st.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            n_it = QTableWidgetItem(str(s['n']))
            n_it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            cls_text = ",".join(s['classes'][:4]) + ("…" if len(s['classes']) > 4 else "") or "—"
            dim = "—"
            self.table.setItem(r, 0, fname)
            self.table.setItem(r, 1, st)
            self.table.setItem(r, 2, n_it)
            self.table.setItem(r, 3, QTableWidgetItem(cls_text))
            self.table.setItem(r, 4, QTableWidgetItem(dim))
        if self._vis_rows:
            self.table.selectRow(0)
            self._on_row_changed(0, 0, -1, -1)
        else:
            self.preview_name_label.setText("当前筛选下没有图片")
            self.preview_label.clear_image()
            self._pv_objs = []
        self._update_nav_label()

    def _refresh_chart(self):
        top = sorted(self.class_stats, key=lambda x: x[1], reverse=True)
        self.chart.set_data(top)

    def _show_class_table(self):
        """点击「类别实例分布」栏：弹一张完整的「所有类别数量」表。

        每行 = 序号 / 类别名 / 实例框数 / 出现图片数，按框数降序；
        框数列按分级（绿/黄/红）上色，和柱状条一致。可直接滚轮浏览、选中复制。
        """
        if not self.class_stats:
            QMessageBox.information(self.parent, "类别实例分布", "还没有数据，先选择数据集扫描。")
            return
        data = sorted(self.class_stats, key=lambda x: x[1], reverse=True)

        dlg = QDialog(self.parent)
        dlg.setWindowTitle("类别实例分布（全部）")
        dlg.resize(460, 560)

        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(12, 12, 12, 12)
        title = QLabel(f"共 {len(data)} 个类别")
        title.setStyleSheet(f"color:{theme.TEXT};font-weight:600;font-size:{theme.FS}px;")
        lay.addWidget(title)

        tbl = QTableWidget(len(data), 4)
        tbl.setHorizontalHeaderLabels(["#", "类别", "框数", "图数"])
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        tbl.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        tbl.verticalHeader().setVisible(False)
        tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        tbl.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

        for r, (name, objs, imgs) in enumerate(data):
            no = QTableWidgetItem(str(r + 1))
            no.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            nm = QTableWidgetItem(str(name))
            ob = QTableWidgetItem(str(objs))
            ob.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            ob.setForeground(ClassBarChart._bar_color(objs))   # 与柱状条同色
            im = QTableWidgetItem(str(imgs))
            im.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            tbl.setItem(r, 0, no)
            tbl.setItem(r, 1, nm)
            tbl.setItem(r, 2, ob)
            tbl.setItem(r, 3, im)
        lay.addWidget(tbl, 1)

        btns = QHBoxLayout()
        btns.addStretch(1)
        ok = QPushButton("关闭")
        set_variant(ok, "primary")
        ok.clicked.connect(dlg.accept)
        btns.addWidget(ok)
        lay.addLayout(btns)

        dlg.exec()

    def _refresh_summary(self):
        if not self.stats:
            self.summary_label.setText("点击上方按钮选择一个数据集文件夹开始")
            return
        s = self.stats
        html = (f"📷 图像 <b>{s['imgs']}</b>　🏷️ 已标注 <b>{s['labeled']}</b>"
                f"　<span style='color:{theme.WARN}'>空标 {s['empty_label']}</span>"
                f"　<span style='color:{theme.TEXT_MUTE}'>无标 {s['unlabeled']}</span><br>"
                f"📦 实例 <b>{s['objs']}</b>　平均 <b>{s['mean']:.2f}</b>/带标注图<br>"
                f"🧩 类别 <b>{s['classes']}</b>　格式 XML {s['xml']} · TXT {s['txt']}")
        if s.get('invalid_label'):
            html += (f"<br><span style='color:{theme.WARN}'>⚠ 无效标注 {s['invalid_label']} 个"
                     "（未计入实例与空标，详情见日志）</span>")
        if s['has_digit']:
            html += (f"<br><span style='color:{theme.WARN}'>⚠ 含未解析的数字名/纯 id 标注："
                     "加载「类别名列表」后可回译为中文</span>")
        self.summary_label.setText(html)

    # ================= 预览 =================
    def _on_row_changed(self, row, _c, _pr, _pc):
        self._update_nav_label()
        if row >= 0:
            self._pv_timer.start()

    def _show_current(self):
        row = self.table.currentRow()
        if row < 0 or row >= len(self._vis_rows):
            return
        s = self.samples[self._vis_rows[row]]
        self.preview_name_label.setText(f"{s['img']}")
        img, objs = read_objects(s, self.class_names)
        if img is None:
            self.log(f"无法读取图片：{s['img']}")
            self.preview_name_label.setText(f"无法读取：{s['img'].name}")
            self.preview_label.clear_image()
            self._pv_objs = []
            return
        # 尺寸回填
        if row < self.table.rowCount():
            h, w = img.shape[:2]
            self.table.item(row, 4).setText(f"{w}×{h}")
        self._pv_objs = objs
        # reset_view=False：视角统一交给 _refocus() 决定（聚焦 or 整图适应）
        self.preview_label.set_image(img, reset_view=False)
        self.preview_label.set_objects(objs, highlight=self._highlight_name())
        self._refocus()
        if s.get('label_error'):
            self.preview_name_label.setText(f"{s['img']}\n⚠ {s['label_error']}")
            return
        # 在文件名旁标出本次聚焦的类别与框数，方便核对
        if self._filter_name:
            nb = len(self._target_boxes())
            self.preview_name_label.setText(
                f"{s['img']}\n🎯 聚焦类别：{self._filter_name}（本图 {nb} 个框）")

    # ================= 工具 =================
    def log(self, text):
        self.log_edit.appendPlainText(text)
        sb = self.log_edit.verticalScrollBar()
        sb.setValue(sb.maximum())

    def stop(self):
        """窗口关闭时调用：本模块无后台线程，保留空实现以与其它模块接口一致"""
        pass

