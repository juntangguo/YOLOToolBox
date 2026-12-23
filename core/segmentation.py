# -*- coding: utf-8 -*-
"""分割标注模块 SegmentationModule
================================
labelme 风格「逐点多边形」分割标注页：

- 左键逐点落下顶点，右键 / 双击 / 回车 / 点击首点 闭合多边形；
- 编辑模式：拖顶点、拖整块多边形、Ctrl+左键在边上插点、双击改类别、Delete 删除；
- 保存为 **Labelme JSON**（与图片同目录同名 .json，可直接用 labelme 打开）；
- 交互习惯与本工具「数据集标注」页统一：
  候选类别药丸 + 数字键 1~9 直选 + R 沿用选中图形类别 + A/D 翻页 + C 十字线；
  画布同样支持滚轮缩放、右键平移、适应窗口 / 1:1 原始像素。

本模块只读写 `.json` 分割标注；不改动 VOC XML / YOLO TXT 检测标注。
"""
import copy
import json
import math
import os
import tempfile
from pathlib import Path

from PyQt6.QtCore import Qt, QPointF, QRectF, QTimer
from PyQt6.QtGui import (QColor, QPainter, QPen, QPainterPath, QPolygonF, QShortcut,
                         QKeySequence)
from PyQt6.QtWidgets import (QGroupBox, QFormLayout, QLineEdit, QPushButton, QVBoxLayout,
                             QHBoxLayout, QGridLayout, QComboBox, QTableWidget,
                             QTableWidgetItem, QHeaderView, QAbstractItemView, QLabel,
                             QMessageBox, QWidget, QFileDialog, QSizePolicy, QCompleter,
                             QCheckBox, QInputDialog, QScrollArea, QFrame, QApplication,
                             QDoubleSpinBox)

from .utils import (cv_img_to_qt, imread_unicode, set_variant, draw_visible_pixmap,
                    AspectRatioFrame, DEFAULT_IMAGE_RATIO)
from . import theme
from .settings import get_section, set_section
from .dataset import class_color
from .history import UndoHistory
from .predict import DEFAULT_CONF, PredictionError, load_model, predict_polygons


# ===========================================================================
# 纯函数：Labelme JSON 解析 / 写出 / 几何工具（无 GUI 依赖，便于单元测试）
# ===========================================================================

LABELME_VERSION = "5.5.0"
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
LEFT_COL_W = 350
STATUS_BROWSE = "浏览模式"
FIT_CACHE_MAX_PIXELS = 8_000_000
HIT_TOL_PX = 8.0        # 命中顶点 / 边 / 首点闭合的屏幕像素容差
HANDLE_PX = 7           # 顶点方块手柄的屏幕像素尺寸


class SegmentationFormatError(ValueError):
    """Labelme JSON 无法完整解析；调用方不得用不完整结果覆盖原文件。"""


def polygon_area(points):
    """鞋带公式求多边形面积（像素²，始终非负）。"""
    n = len(points)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def point_in_polygon(x, y, points):
    """射线法判断点是否在多边形内部。"""
    inside = False
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            cross_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < cross_x:
                inside = not inside
    return inside


def project_on_segment(px, py, x1, y1, x2, y2):
    """把点投影到线段上，返回 (投影点 x, 投影点 y, 参数 t∈[0,1])。"""
    dx, dy = x2 - x1, y2 - y1
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-12:
        return x1, y1, 0.0
    t = ((px - x1) * dx + (py - y1) * dy) / length_sq
    t = max(0.0, min(1.0, t))
    return x1 + t * dx, y1 + t * dy, t


def point_segment_distance(px, py, x1, y1, x2, y2):
    """点到线段的距离。"""
    qx, qy, _ = project_on_segment(px, py, x1, y1, x2, y2)
    return math.hypot(px - qx, py - qy)


def _shape_flags(shape):
    flags = shape.get('flags')
    return dict(flags) if isinstance(flags, dict) else {}


def _validate_points(raw_points, index):
    if not isinstance(raw_points, (list, tuple)) or len(raw_points) < 3:
        raise SegmentationFormatError(f"第 {index} 个图形顶点不足 3 个")
    points = []
    for pt in raw_points:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            raise SegmentationFormatError(f"第 {index} 个图形顶点格式无效")
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError) as exc:
            raise SegmentationFormatError(f"第 {index} 个图形顶点必须为数值") from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise SegmentationFormatError(f"第 {index} 个图形顶点必须为有限数值")
        points.append([x, y])
    if polygon_area(points) <= 1e-6:
        raise SegmentationFormatError(f"第 {index} 个图形面积必须大于 0")
    return points


def read_labelme_polygons(json_path):
    """读取 Labelme JSON -> [{'label', 'points', 'group_id', 'shape_flags'}].

    仅支持 ``shape_type == 'polygon'``；遇到矩形 / 圆等其它形状或损坏文件会抛出
    :class:`SegmentationFormatError`，避免加载时悄悄丢数据、保存时覆盖原标注。
    """
    json_path = Path(json_path)
    try:
        with open(json_path, 'r', encoding='utf-8-sig') as stream:
            data = json.load(stream)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SegmentationFormatError(f"Labelme JSON 无法解析: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get('shapes'), list):
        raise SegmentationFormatError("Labelme JSON 缺少 shapes 列表")

    polygons = []
    for index, shape in enumerate(data['shapes'], 1):
        if not isinstance(shape, dict):
            raise SegmentationFormatError(f"第 {index} 个图形格式无效")
        label = str(shape.get('label') or '').strip()
        if not label:
            raise SegmentationFormatError(f"第 {index} 个图形缺少 label")
        shape_type = str(shape.get('shape_type') or 'polygon').lower()
        if shape_type != 'polygon':
            raise SegmentationFormatError(
                f"第 {index} 个图形是 {shape_type}，目前只支持分割多边形（polygon）")
        points = _validate_points(shape.get('points'), index)
        polygons.append({
            'label': label,
            'points': points,
            'group_id': shape.get('group_id'),
            'shape_flags': _shape_flags(shape),
        })
    return polygons


def build_labelme_payload(polygons, img_path, save_path, width, height, flags=None):
    """把内存多边形组织成 Labelme JSON 字典（保存前做完整校验）。"""
    W, H = float(width), float(height)
    if not (math.isfinite(W) and math.isfinite(H)) or W <= 0 or H <= 0:
        raise ValueError("图片宽高必须是大于 0 的有限数值")

    shapes = []
    for index, poly in enumerate(polygons, 1):
        label = str(poly.get('label') or '').strip()
        if not label:
            raise ValueError(f"第 {index} 个多边形缺少类别名")
        raw_points = poly.get('points') or []
        if len(raw_points) < 3:
            raise ValueError(f"第 {index} 个多边形顶点不足 3 个")
        points = []
        for pt in raw_points:
            try:
                x, y = float(pt[0]), float(pt[1])
            except (TypeError, ValueError, IndexError) as exc:
                raise ValueError(f"第 {index} 个多边形顶点必须为数值") from exc
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"第 {index} 个多边形顶点必须为有限数值")
            x = max(0.0, min(x, W))
            y = max(0.0, min(y, H))
            points.append([round(x, 2), round(y, 2)])
        if polygon_area(points) <= 1e-6:
            raise ValueError(f"第 {index} 个多边形面积必须大于 0")
        group_id = poly.get('group_id')
        shape_flags = poly.get('shape_flags')
        shapes.append({
            'label': label,
            'points': points,
            'group_id': group_id,
            'shape_type': 'polygon',
            'flags': dict(shape_flags) if isinstance(shape_flags, dict) else {},
        })

    img_path = Path(img_path)
    save_path = Path(save_path)
    try:
        image_path = Path(os.path.relpath(img_path, save_path.parent)).as_posix()
    except ValueError:
        image_path = img_path.name

    return {
        'version': LABELME_VERSION,
        'flags': dict(flags) if isinstance(flags, dict) else {},
        'shapes': shapes,
        'imagePath': image_path,
        'imageData': None,
        'imageHeight': int(round(H)),
        'imageWidth': int(round(W)),
    }


def _atomic_write_text(path, text):
    """同目录写临时文件后替换，写入失败时保留原标注。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=f'.{path.name}.', suffix='.tmp',
                                         delete=False) as stream:
            temporary_path = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_labelme_json(save_path, polygons, img_path, width, height):
    """写出 Labelme JSON（UTF-8、中文 label 不转义、原子替换）。"""
    payload = build_labelme_payload(polygons, img_path, save_path, width, height)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + '\n'
    _atomic_write_text(save_path, text)


def _clean_polygon_points(points, *, eps=1e-6):
    """去掉连续重复顶点以及末尾与首点重合的顶点。"""
    cleaned = []
    for pt in points:
        x, y = float(pt[0]), float(pt[1])
        if cleaned and abs(cleaned[-1][0] - x) <= eps and abs(cleaned[-1][1] - y) <= eps:
            continue
        cleaned.append([x, y])
    while len(cleaned) > 1 and abs(cleaned[0][0] - cleaned[-1][0]) <= eps \
            and abs(cleaned[0][1] - cleaned[-1][1]) <= eps:
        cleaned.pop()
    return cleaned


def _chip_qss(kind, active):
    """候选类别小按钮样式（与标注页保持同一套视觉）。"""
    if active:
        return (f"QPushButton{{background-color:{theme.ACCENT};color:{theme.TEXT_ON_ACCENT};"
                f"border:1px solid {theme.ACCENT};border-radius:11px;padding:1px 8px;"
                f"font-size:{theme.FS_SMALL}px;font-weight:600;}}")
    if kind == 'image':
        return (f"QPushButton{{background-color:{theme.SURFACE};color:{theme.ACCENT};"
                f"border:1px solid {theme.ACCENT};border-radius:11px;padding:1px 8px;"
                f"font-size:{theme.FS_SMALL}px;font-weight:normal;}}"
                f"QPushButton:hover{{background-color:{theme.ACCENT_SOFT};}}")
    return (f"QPushButton{{background-color:{theme.SURFACE};color:{theme.TEXT_SUB};"
            f"border:1px solid {theme.BORDER_STRONG};border-radius:11px;padding:1px 8px;"
            f"font-size:{theme.FS_SMALL}px;font-weight:normal;}}"
            f"QPushButton:hover{{background-color:{theme.SURFACE_ALT};color:{theme.ACCENT};"
            f"border-color:{theme.ACCENT};}}")


# ===========================================================================
# 分割标注界面
# ===========================================================================

class SegmentationModule:
    def __init__(self, parent):
        self.parent = parent

        # ---- 数据 ----
        self.polygons = []              # [{'label','points':[[x,y],...], ...}]
        self.current_image_path = None
        self.image_list_data = []
        self.classes = []
        self._loaded_dataset_dir = ""
        self._loaded_classes_file = ""
        self._label_load_error = None

        # ---- 模型预测小模块 / 撤销（Ctrl+Z）----
        self.predict_model = None       # 已加载的 YOLO 模型（同一路径复用）
        self.predict_model_path = ""
        self._undo = UndoHistory()      # 动作前多边形快照栈
        self._saved_polygons = []       # 最近一次读入/保存到磁盘的多边形（判断未保存）
        self._drag_undo_state = None    # 拖动顶点/整块开始前的快照

        # ---- 当前图像 ----
        self.current_cv_img = None
        self.qt_pixmap = None
        self.img_width = 0
        self.img_height = 0
        self.is_modified = False
        self.last_selected_row = -1

        # ---- 选取 / 编辑状态 ----
        self.selected_poly = -1         # 选中的多边形索引
        self.selected_vertex = None     # 选中的顶点 (poly_idx, point_idx)
        self.drag_kind = None           # 'vertex' / 'polygon' / None
        self.drag_start_img = None
        self.drag_start_points = None

        # ---- 绘制状态（逐点多边形） ----
        self.drawing = False
        self.draft_points = []          # 正在绘制的多边形顶点
        self.mouse_img_pos = None       # 鼠标在图像坐标中的位置（浮点）

        # ---- 视图变换 ----
        self.scale_factor = 1.0
        self.offset = QPointF()
        self.panning = False
        self.last_mouse_pos = QPointF()
        self.auto_fit = True
        self._actual_pixels = False
        self._view_dpr = None
        self._scaled_pix = None
        self._scaled_key = None
        self._scaled_src = None

        # ---- 十字辅助线 ----
        self.crosshair_on = True
        self.crosshair_screen = None

        # ---- 候选类别 ----
        self.image_class_counts = {}
        self.dataset_class_counts = {}
        self._key_candidates = []
        self._cand_sig = None
        self.auto_pick_class = True

        # 打开/保存对话框等可注入（测试里用不到，保持与标注页一致）
        self._dataset_dialog = QFileDialog.getExistingDirectory
        self._file_dialog = QFileDialog.getOpenFileName

    # =====================================================================
    # 界面构建
    # =====================================================================

    def init_ui(self, tab_segment):
        outer = tab_segment.layout()
        if outer is None:
            outer = QHBoxLayout(tab_segment)
        outer.setContentsMargins(0, 0, 0, 0)

        # ---------------- 左侧控制面板 ----------------
        controls_layout = QVBoxLayout()
        controls_layout.setSpacing(10)
        controls_layout.setContentsMargins(0, 0, 4, 0)

        # 1. 数据集配置
        dataset_group = QGroupBox("数据集配置")
        dataset_form = QFormLayout()
        self.dataset_dir_edit = QLineEdit()
        self.dataset_dir_edit.setPlaceholderText("选择分割标注数据集目录")
        btn_dataset = QPushButton("浏览")
        btn_dataset.clicked.connect(self.select_dataset_dir)
        dataset_layout = QHBoxLayout()
        dataset_layout.addWidget(self.dataset_dir_edit)
        dataset_layout.addWidget(btn_dataset)

        self.classes_file_edit = QLineEdit()
        self.classes_file_edit.setPlaceholderText("可选：类别文件(.txt/.yaml)")
        btn_classes = QPushButton("浏览")
        btn_classes.clicked.connect(self.select_classes_file)
        classes_layout = QHBoxLayout()
        classes_layout.addWidget(self.classes_file_edit)
        classes_layout.addWidget(btn_classes)

        format_hint = QLabel("保存为同名 .json（Labelme 多边形格式）")
        format_hint.setStyleSheet(f"color: {theme.TEXT_MUTE}; font-size: {theme.FS_MICRO}px;")
        format_hint.setWordWrap(True)

        self.btn_load_dataset = QPushButton("加载数据集")
        set_variant(self.btn_load_dataset, "primary")
        self.btn_load_dataset.clicked.connect(lambda _checked=False: self.load_dataset())

        dataset_form.addRow("数据集目录:", dataset_layout)
        dataset_form.addRow("类别文件:", classes_layout)
        dataset_form.addRow("标注格式:", format_hint)
        dataset_form.addRow(self.btn_load_dataset)
        dataset_group.setLayout(dataset_form)

        # 2. 图像列表
        img_list_group = QGroupBox("图像列表")
        img_list_layout = QVBoxLayout()
        self.image_list = QTableWidget()
        self.image_list.setColumnCount(3)
        self.image_list.setHorizontalHeaderLabels(["文件名", "已标注", "数量"])
        self.image_list.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.image_list.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.image_list.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.image_list.verticalHeader().setVisible(False)
        self.image_list.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.image_list.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.image_list.setMinimumHeight(70)
        self.image_list.cellClicked.connect(self.on_image_list_clicked)
        img_list_layout.addWidget(self.image_list)
        img_list_group.setLayout(img_list_layout)

        # 3. 候选类别
        cand_group = QGroupBox("候选类别")
        cand_layout = QVBoxLayout()
        cand_layout.setSpacing(4)

        self.cand_img_label = QLabel("本图已标：还没有")
        self.cand_img_label.setStyleSheet(f"color: {theme.TEXT_MUTE}; font-size: {theme.FS_MICRO}px;")
        self.cand_img_grid = QGridLayout()
        self.cand_img_grid.setContentsMargins(0, 0, 0, 0)
        self.cand_img_grid.setSpacing(4)

        self.cand_data_label = QLabel("数据集常用：未统计")
        self.cand_data_label.setStyleSheet(f"color: {theme.TEXT_MUTE}; font-size: {theme.FS_MICRO}px;")
        self.cand_data_grid = QGridLayout()
        self.cand_data_grid.setContentsMargins(0, 0, 0, 0)
        self.cand_data_grid.setSpacing(4)

        self.chk_auto_pick = QCheckBox("自动预选")
        self.chk_auto_pick.setToolTip(
            "勾选后：打开一张已有分割标注的图片时，目标类别自动切成该图多边形最多的那一类，\n"
            "按 W 逐点绘制就能直接开始。")
        self.chk_auto_pick.setChecked(self.auto_pick_class)
        self.chk_auto_pick.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.chk_auto_pick.toggled.connect(self.on_auto_pick_toggled)

        cand_head = QHBoxLayout()
        cand_head.setContentsMargins(0, 0, 0, 0)
        cand_head.addWidget(self.cand_img_label)
        cand_head.addStretch()
        cand_head.addWidget(self.chk_auto_pick)

        cand_layout.addLayout(cand_head)
        cand_layout.addLayout(self.cand_img_grid)
        cand_layout.addWidget(self.cand_data_label)
        cand_layout.addLayout(self.cand_data_grid)
        cand_group.setLayout(cand_layout)

        # 3.5 模型预测小模块：加载模型 -> 预测当前图 -> 写入 Labelme JSON
        predict_group = QGroupBox("模型预测")
        predict_layout = QVBoxLayout()
        predict_layout.setSpacing(4)

        self.predict_model_edit = QLineEdit()
        self.predict_model_edit.setPlaceholderText("选择模型 (.pt)")
        self.predict_model_edit.setToolTip("预测模型路径；留空点「加载模型」会弹出文件选择框")
        predict_layout.addWidget(self.predict_model_edit)

        predict_row = QHBoxLayout()
        predict_row.setContentsMargins(0, 0, 0, 0)
        predict_row.setSpacing(6)
        predict_row.addWidget(QLabel("置信度"))
        self.predict_conf = QDoubleSpinBox()
        self.predict_conf.setRange(0.01, 0.99)
        self.predict_conf.setSingleStep(0.05)
        self.predict_conf.setDecimals(2)
        self.predict_conf.setValue(DEFAULT_CONF)
        self.predict_conf.setToolTip("只保留置信度不低于该阈值的预测结果")
        predict_row.addWidget(self.predict_conf, 1)

        self.btn_load_model = QPushButton("加载模型")
        self.btn_load_model.setToolTip(
            "选择并加载 YOLO 模型（.pt），加载后立即预测当前图片：\n"
            "· 预测结果转为多边形显示在图上，并写入同名 Labelme JSON；\n"
            "· 分割模型用预测掩码轮廓，检测模型把预测框转成矩形多边形；\n"
            "· 同一模型再次点击会复用已加载模型；与已有图形重叠的结果自动跳过。")
        self.btn_load_model.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(self.btn_load_model, "primary")
        self.btn_load_model.clicked.connect(self.load_predict_model)
        predict_row.addWidget(self.btn_load_model)
        predict_layout.addLayout(predict_row)
        predict_group.setLayout(predict_layout)

        # 4. 分割工具
        tools_group = QGroupBox("分割工具")
        tools_layout = QVBoxLayout()
        tools_layout.setSpacing(6)

        self.class_combo = QComboBox()
        self.class_combo.setEditable(True)
        self.class_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.class_combo.setMinimumContentsLength(8)
        self.class_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.class_combo.lineEdit().setPlaceholderText("选择或输入类别名…")
        self.class_combo.lineEdit().setClearButtonEnabled(True)
        completer = QCompleter(self.class_combo.model(), self.class_combo)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.class_combo.setCompleter(completer)
        self.class_combo.setToolTip("当前目标类别：多边形闭合时使用它的类别名（可直接输入新类名）")
        tools_layout.addWidget(QLabel("目标类别:"))
        tools_layout.addWidget(self.class_combo)

        self.btn_draw_poly = QPushButton("绘制多边形")
        self.btn_draw_poly.setCheckable(True)
        self.btn_draw_poly.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_draw_poly.setToolTip(
            "进入/退出逐点多边形绘制模式，快捷键：W\n"
            "进入后：左键逐点添加顶点；右键 / 双击 / 回车 / 点击首点 闭合多边形；\n"
            "Backspace 撤销上一点；Esc 取消当前草稿。")
        self.btn_draw_poly.clicked.connect(self.enable_draw_poly)

        self.btn_delete_poly = QPushButton("删除")
        self.btn_delete_poly.setToolTip("删除选中的顶点或整个多边形（Delete）")
        self.btn_delete_poly.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(self.btn_delete_poly, "danger")
        self.btn_delete_poly.clicked.connect(self.delete_selected)

        self.btn_clear_all = QPushButton("清空")
        self.btn_clear_all.setToolTip("清空当前图片的所有分割多边形")
        self.btn_clear_all.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(self.btn_clear_all, "danger")
        self.btn_clear_all.clicked.connect(self.clear_all_polygons)

        self.btn_undo = QPushButton("撤销")
        self.btn_undo.setToolTip("撤销上一次分割标注动作，回到操作前状态（Ctrl+Z）")
        self.btn_undo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(self.btn_undo, "ghost")
        self.btn_undo.clicked.connect(self.undo)

        # 四个按钮一行：绘制 / 删除 / 清空 / 撤销（左栏 350px 内紧凑排布）
        row1 = QHBoxLayout()
        row1.setSpacing(6)
        row1.addWidget(self.btn_draw_poly)
        row1.addWidget(self.btn_delete_poly)
        row1.addWidget(self.btn_clear_all)
        row1.addWidget(self.btn_undo)
        tools_layout.addLayout(row1)

        self.btn_undo_point = QPushButton("撤销点")
        self.btn_undo_point.setToolTip("绘制过程中撤销上一个顶点（Backspace）")
        self.btn_undo_point.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(self.btn_undo_point, "ghost")
        self.btn_undo_point.clicked.connect(self.undo_last_point)
        self.btn_close_poly = QPushButton("闭合多边形")
        self.btn_close_poly.setToolTip("把当前草稿闭合成多边形（Enter / 右键 / 双击）")
        self.btn_close_poly.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(self.btn_close_poly, "ghost")
        self.btn_close_poly.clicked.connect(self.finish_draft_polygon)
        row2 = QHBoxLayout()
        row2.setSpacing(6)
        row2.addWidget(self.btn_undo_point)
        row2.addWidget(self.btn_close_poly)
        tools_layout.addLayout(row2)

        self.btn_save_annot = QPushButton("保存标注")
        self.btn_save_annot.setObjectName("segment_save")
        self.btn_save_annot.setToolTip("保存当前图片的分割标注为同名 .json（Ctrl+S）")
        self.btn_save_annot.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(self.btn_save_annot, "primary")
        self.btn_save_annot.setEnabled(False)
        self.btn_save_annot.clicked.connect(self.save_annotation)

        self.btn_crosshair = QPushButton("十字线")
        self.btn_crosshair.setToolTip("开关贯穿整幅图像的十字辅助线（C）")
        self.btn_crosshair.setCheckable(True)
        self.btn_crosshair.setChecked(True)
        self.btn_crosshair.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(self.btn_crosshair, "ghost")
        self.btn_crosshair.toggled.connect(self.toggle_crosshair)

        row3 = QHBoxLayout()
        row3.setSpacing(6)
        row3.addWidget(self.btn_save_annot, 1)
        row3.addWidget(self.btn_crosshair)
        tools_layout.addLayout(row3)
        tools_group.setLayout(tools_layout)

        controls_layout.addWidget(dataset_group)
        controls_layout.addWidget(img_list_group)
        controls_layout.addWidget(cand_group)
        controls_layout.addWidget(predict_group)
        controls_layout.addWidget(tools_group)

        left_widget = QWidget()
        left_widget.setObjectName("segment_left_widget")
        left_widget.setLayout(controls_layout)
        left_scroll = QScrollArea()
        left_scroll.setObjectName("segment_left_scroll")
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setFixedWidth(LEFT_COL_W)
        left_scroll.setWidget(left_widget)
        outer.addWidget(left_scroll)

        # ---------------- 右侧图像区 ----------------
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(5, 5, 5, 5)
        right_layout.setSpacing(6)
        right_layout.addWidget(self._build_view_toolbar())

        self.image_label = QLabel("请加载数据集")
        self.image_label.setObjectName("segment_image_label")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet(
            f"background-color: {theme.CANVAS};"
            f" border: 1px solid {theme.CANVAS_BORDER}; border-radius: {theme.R_CTRL}px;")
        self.image_label.setMouseTracking(True)
        self.image_label.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.image_label.mousePressEvent = self.on_mouse_press
        self.image_label.mouseDoubleClickEvent = self.on_mouse_double_click
        self.image_label.mouseMoveEvent = self.on_mouse_move
        self.image_label.mouseReleaseEvent = self.on_mouse_release
        self.image_label.leaveEvent = self.on_mouse_leave
        self.image_label.wheelEvent = self.on_wheel_event
        self.image_label.keyPressEvent = self.on_key_press
        self.image_label.paintEvent = self.on_paint_event
        self.image_label.resizeEvent = self.on_label_resize
        self.image_label.showEvent = self.on_label_show

        # 比例框：框本身锁成图像的宽高比，图片正好铺满，不在两侧留画布底色空条
        self.image_frame = AspectRatioFrame(self.image_label, ratio=DEFAULT_IMAGE_RATIO)
        right_layout.addWidget(self.image_frame, 1)

        status_layout = QHBoxLayout()
        status_layout.setContentsMargins(0, 0, 0, 0)
        self.status_label = QLabel("就绪")
        self.status_label.setObjectName("segment_status_label")
        self.status_label.setProperty("role", "status")
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.status_label.setToolTip(
            "W 进入/退出多边形绘制；左键逐点添加；右键 / 双击 / 回车 / 点击首点 闭合；\n"
            "A / D 翻页；1～9 选候选类别；R 沿用选中图形类别；C 十字线；Delete 删除顶点/多边形；\n"
            "Ctrl+Z 撤销上一步；Ctrl+左键 在边线上插点；双击多边形改类别。")
        status_layout.addWidget(self.status_label, 1)
        right_layout.addLayout(status_layout)
        outer.addWidget(right_widget, 1)

        # 页面级 Ctrl+S：只在焦点位于本页时生效，避免与标注页快捷键冲突
        self._save_shortcut = QShortcut(QKeySequence("Ctrl+S"), tab_segment)
        self._save_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._save_shortcut.activated.connect(self.save_annotation)

        # Ctrl+Z 撤销：绑定在图像区上（只在画布有焦点时触发，不抢下拉框文本编辑的撤销）
        self._undo_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self.image_label)
        self._undo_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self._undo_shortcut.activated.connect(self.undo)

        self._refresh_draw_buttons()
        self._update_img_count()
        self._restore_settings()
        self.refresh_candidates()

    def _build_view_toolbar(self):
        toolbar = QWidget()
        toolbar.setObjectName("segment_view_toolbar")
        row = QHBoxLayout(toolbar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.btn_prev_image = QPushButton("上一张")
        self.btn_next_image = QPushButton("下一张")
        self.btn_prev_image.setToolTip("上一张（A 或左方向键）")
        self.btn_next_image.setToolTip("下一张（D 或右方向键）")
        self.btn_prev_image.clicked.connect(self.go_prev_image)
        self.btn_next_image.clicked.connect(self.go_next_image)
        self.img_count_label = QLabel("0 / 0")
        self.img_count_label.setProperty("role", "muted")
        self.img_count_label.setTextFormat(Qt.TextFormat.RichText)
        self.img_count_label.setToolTip("当前图片 / 图片总数")

        self.btn_reset_view = QPushButton("适应窗口")
        self.btn_reset_view.setToolTip("整张图片适应当前画布")
        self.btn_reset_view.setCheckable(True)
        self.btn_reset_view.clicked.connect(self.reset_view_fit)
        self.btn_actual_pixels = QPushButton("1:1")
        self.btn_actual_pixels.setToolTip("原图 1 像素对应屏幕 1 个物理像素")
        self.btn_actual_pixels.setCheckable(True)
        self.btn_actual_pixels.clicked.connect(self.show_actual_pixels)
        self.zoom_label = QLabel("—")
        self.zoom_label.setProperty("role", "muted")
        self.zoom_label.setMinimumWidth(46)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_label.setToolTip("相对于原图的物理像素倍率，滚轮可缩放")

        for button in (self.btn_prev_image, self.btn_next_image,
                       self.btn_reset_view, self.btn_actual_pixels):
            set_variant(button, "ghost")
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        row.addWidget(self.btn_prev_image)
        row.addWidget(self.img_count_label)
        row.addWidget(self.btn_next_image)
        row.addStretch()
        row.addWidget(self.btn_reset_view)
        row.addWidget(self.btn_actual_pixels)
        row.addWidget(self.zoom_label)
        return toolbar

    # =====================================================================
    # 配置持久化
    # =====================================================================

    def _restore_settings(self):
        s = get_section("segmentation")
        if hasattr(self, 'btn_crosshair'):
            self.crosshair_on = bool(s.get("crosshair", True))
            self.btn_crosshair.blockSignals(True)
            self.btn_crosshair.setChecked(self.crosshair_on)
            self.btn_crosshair.blockSignals(False)
        if hasattr(self, 'chk_auto_pick'):
            self.auto_pick_class = bool(s.get("auto_pick", True))
            self.chk_auto_pick.blockSignals(True)
            self.chk_auto_pick.setChecked(self.auto_pick_class)
            self.chk_auto_pick.blockSignals(False)
        # 预测模型路径与置信度（只恢复文本，不自动加载模型）
        if hasattr(self, 'predict_model_edit'):
            self.predict_model_edit.setText(str(s.get("predict_model") or ""))
        if hasattr(self, 'predict_conf'):
            try:
                conf = float(s.get("predict_conf", DEFAULT_CONF))
            except (TypeError, ValueError):
                conf = DEFAULT_CONF
            self.predict_conf.setValue(min(0.99, max(0.01, conf)))
        if not s:
            return
        ds = (s.get("dataset_dir") or "").strip()
        cf = (s.get("classes_file") or "").strip()
        if ds:
            self.dataset_dir_edit.setText(ds)
        if cf and Path(cf).exists():
            try:
                names = self._read_classes(cf)
                self._apply_classes(names, cf)
            except Exception as exc:
                print(f"[segmentation] 恢复类别文件失败: {exc}")
        if ds and Path(ds).is_dir():
            QTimer.singleShot(400, self._restore_dataset)

    def _restore_dataset(self):
        last = get_section("segmentation").get("last_image")
        try:
            if not self.load_dataset(select_first=False):
                return
        except Exception as exc:
            print(f"[segmentation] 恢复数据集失败: {exc}")
            return
        if not last:
            if self.image_list_data:
                self.image_list.selectRow(0)
                self.load_image_data(0)
            return
        for i, data in enumerate(self.image_list_data):
            if data['path'] == last:
                self.image_list.selectRow(i)
                try:
                    self.load_image_data(i)
                except Exception as exc:
                    print(f"[segmentation] 恢复上次图片失败: {exc}")
                break

    def save_settings(self):
        try:
            set_section("segmentation", {
                "dataset_dir": self.dataset_dir_edit.text(),
                "classes_file": self.classes_file_edit.text(),
                "crosshair": self.crosshair_on,
                "auto_pick": self.auto_pick_class,
                "predict_model": self.predict_model_edit.text().strip(),
                "predict_conf": round(float(self.predict_conf.value()), 2),
                "last_image": self.current_image_path or "",
            })
        except Exception as exc:
            print(f"[settings] 保存分割标注配置失败: {exc}")

    # =====================================================================
    # 类别文件 / 数据集扫描
    # =====================================================================

    @staticmethod
    def _read_classes(file_path):
        file_path = Path(file_path)
        if file_path.suffix.lower() in ('.yaml', '.yml'):
            import yaml
            try:
                data = yaml.safe_load(file_path.read_text(encoding='utf-8-sig'))
            except yaml.YAMLError as exc:
                raise ValueError(f"类别 YAML 无法解析: {exc}") from exc
            names = data.get('names') if isinstance(data, dict) else None
            if isinstance(names, dict):
                try:
                    indexed = {int(k): str(v) for k, v in names.items()}
                except (TypeError, ValueError) as exc:
                    raise ValueError("names 的键必须是从 0 开始的连续整数") from exc
                if len(indexed) != len(names) or sorted(indexed) != list(range(len(indexed))):
                    raise ValueError("names 的键必须是从 0 开始的连续整数")
                names = [indexed[k] for k in range(len(indexed))]
            elif isinstance(names, list):
                names = [str(n) for n in names]
            else:
                raise ValueError("类别 YAML 必须包含 names 列表或字典")
        else:
            names = [line.strip() for line in file_path.read_text(encoding='utf-8-sig').splitlines()
                     if line.strip()]
        names = [name.strip() for name in names]
        if not names or any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError("类别表不能为空，类别名必须非空且不能重复")
        return names

    def _apply_classes(self, names, file_path):
        self.classes = list(names)
        self._loaded_classes_file = str(file_path)
        self.classes_file_edit.setText(str(file_path))
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        self.class_combo.addItems(self.classes)
        self.class_combo.blockSignals(False)
        self.status_label.setText(f"已加载 {len(self.classes)} 个类别")

    def _ensure_class(self, name):
        name = str(name or '').strip()
        if not name:
            return 0 if self.classes else -1
        if name in self.classes:
            return self.classes.index(name)
        self.classes.append(name)
        self.class_combo.blockSignals(True)
        self.class_combo.addItem(name)
        self.class_combo.blockSignals(False)
        return len(self.classes) - 1

    def select_classes_file(self):
        fname, _ = self._file_dialog(
            self.parent, "选择类别文件", ".", "配置文件 (*.txt *.yaml *.yml)")
        if fname:
            return self.load_classes(fname)
        return False

    def load_classes(self, file_path):
        try:
            names = self._read_classes(file_path)
        except Exception as exc:
            QMessageBox.critical(self.parent, "错误", f"加载类别失败: {exc}")
            self.classes_file_edit.setText(self._loaded_classes_file)
            return False
        if not self.check_unsaved_changes():
            self.classes_file_edit.setText(self._loaded_classes_file)
            return False
        self._apply_classes(names, file_path)
        self._cand_sig = None
        self.refresh_candidates()
        return True

    def select_dataset_dir(self):
        dir_path = self._dataset_dialog(self.parent, "选择数据集目录")
        if not dir_path:
            return False
        if not self.check_unsaved_changes():
            return False
        original_text = self.dataset_dir_edit.text()
        self.dataset_dir_edit.setText(dir_path)
        # 与标注页一致：目录下有 data.yaml 时顺带读取类别名
        try:
            cands = sorted(list(Path(dir_path).rglob("*.yaml")) + list(Path(dir_path).rglob("*.yml")))
        except OSError:
            cands = []
        for yf in cands:
            try:
                names = self._read_classes(yf)
            except (OSError, ValueError):
                continue
            self._apply_classes(names, yf)
            break
        if not self.load_dataset(check_unsaved=False):
            self.dataset_dir_edit.setText(original_text)
            return False
        return True

    @staticmethod
    def _label_path_for(img_path):
        """定位同名 Labelme JSON：同目录 -> images/labels 兄弟目录。找不到返回 None。"""
        cand = img_path.with_suffix('.json')
        if cand.is_file():
            return cand
        parts = img_path.parts
        if 'images' in parts:
            idx = len(parts) - 1 - parts[::-1].index('images')
            cand = Path(*parts[:idx], 'labels', *parts[idx + 1:]).with_suffix('.json')
            if cand.is_file():
                return cand
        return None

    def check_unsaved_changes(self):
        if self.is_modified:
            reply = QMessageBox.question(
                self.parent, "未保存的更改",
                "当前图片有未保存的分割标注，是否保存？\n(选择'否'将丢弃更改，'取消'将留在当前图片)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel)
            if reply == QMessageBox.StandardButton.Yes:
                return self.save_annotation()
            if reply == QMessageBox.StandardButton.No:
                return True
            return False
        return True

    def load_dataset(self, select_first=True, *, check_unsaved=True):
        dataset_dir = self.dataset_dir_edit.text()
        path = Path(dataset_dir)
        if not dataset_dir or not path.is_dir():
            QMessageBox.warning(self.parent, "无法加载", "请选择有效的数据集目录")
            self.dataset_dir_edit.setText(self._loaded_dataset_dir)
            return False
        if check_unsaved and not self.check_unsaved_changes():
            self.dataset_dir_edit.setText(self._loaded_dataset_dir)
            return False

        try:
            img_files = sorted(p for p in path.rglob("*")
                               if p.is_file() and p.suffix.lower() in IMG_EXTS)
        except OSError as exc:
            QMessageBox.warning(self.parent, "无法加载", f"无法扫描数据集: {exc}")
            self.dataset_dir_edit.setText(self._loaded_dataset_dir)
            return False

        image_list_data = []
        dataset_counts = {}
        for img_path in img_files:
            label_path = self._label_path_for(img_path)
            annot_count = 0
            has_annot = False
            label_types = set()
            label_error = None
            if label_path is not None:
                try:
                    polygons = read_labelme_polygons(label_path)
                    annot_count = len(polygons)
                    has_annot = annot_count > 0
                    for poly in polygons:
                        nm = poly['label']
                        label_types.add(nm)
                        dataset_counts[nm] = dataset_counts.get(nm, 0) + 1
                except SegmentationFormatError as exc:
                    label_error = str(exc)
            image_list_data.append({
                'path': str(img_path),
                'name': img_path.name,
                'has_annotation': has_annot,
                'annot_count': annot_count,
                'label_types': sorted(label_types),
                'label_path': str(label_path) if label_path else None,
                'label_error': label_error,
            })

        self.image_list_data = image_list_data
        self._loaded_dataset_dir = dataset_dir
        self.update_image_list_ui()
        self.last_selected_row = -1
        self.current_image_path = None
        self.polygons = []
        self.is_modified = False
        self._label_load_error = None
        self._undo.clear()
        self._saved_polygons = []
        self._drag_undo_state = None
        self.current_cv_img = None
        self.btn_save_annot.setEnabled(False)
        self.qt_pixmap = None
        self._scaled_pix = None
        self._scaled_key = None
        self._scaled_src = None
        self.crosshair_screen = None
        self.selected_poly = -1
        self.selected_vertex = None
        self.drag_kind = None
        self.drawing = False
        self.draft_points = []
        self.mouse_img_pos = None
        if hasattr(self, 'btn_draw_poly'):
            self.btn_draw_poly.setChecked(False)
        self._refresh_draw_buttons()
        self.dataset_class_counts = dataset_counts
        self.image_class_counts = {}
        self._cand_sig = None
        self.refresh_candidates()
        self.image_label.update()
        self.image_label.setFocus()
        self._update_dataset_status()
        self._update_img_count()
        self.save_settings()

        if select_first and self.image_list_data:
            self.image_list.selectRow(0)
            self.load_image_data(0)
        return True

    def update_image_list_ui(self):
        """填充图像列表（ResizeToContents 列逐格重算列宽很慢，先切 Interactive）。"""
        tbl = self.image_list
        tbl.setUpdatesEnabled(False)
        tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        try:
            tbl.setRowCount(len(self.image_list_data))
            for i, data in enumerate(self.image_list_data):
                name_item = QTableWidgetItem(data['name'])
                types = "、".join(data['label_types']) if data['label_types'] else "无"
                name_item.setToolTip(f"{data['name']}\n标注类别：{types}")
                tbl.setItem(i, 0, name_item)
                status_text = "无效" if data.get('label_error') else ("是" if data['has_annotation'] else "否")
                item_status = QTableWidgetItem(status_text)
                if data.get('label_error'):
                    item_status.setToolTip(data['label_error'])
                item_status.setForeground(
                    QColor(theme.OK if data['has_annotation'] else theme.TEXT_MUTE))
                item_status.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                tbl.setItem(i, 1, item_status)
                count_item = QTableWidgetItem(str(data['annot_count']))
                count_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                tbl.setItem(i, 2, count_item)
            tbl.resizeColumnsToContents()
        finally:
            tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
            tbl.setUpdatesEnabled(True)
        self._update_img_count()

    def _update_dataset_status(self):
        total = len(self.image_list_data)
        found = sum(1 for d in self.image_list_data if d['has_annotation'])
        if total and found == 0:
            self.status_label.setText(f"Labelme JSON 模式：{total} 张图均未找到 .json 标注")
        else:
            self.status_label.setText(f"Labelme JSON 模式：共 {total} 张图，{found} 张有标注")

    def _sync_list_row(self):
        """把当前图片的图形数量 / 类别 / 已标注状态写回列表对应行。"""
        row = self.last_selected_row
        if not (0 <= row < len(self.image_list_data)):
            return
        data = self.image_list_data[row]
        data['annot_count'] = len(self.polygons)
        data['has_annotation'] = len(self.polygons) > 0
        data['label_types'] = sorted({p['label'] for p in self.polygons})
        name_item = self.image_list.item(row, 0)
        if name_item is not None:
            types = "、".join(data['label_types']) if data['label_types'] else "无"
            name_item.setToolTip(f"{data['name']}\n标注类别：{types}")
        item_status = QTableWidgetItem("是" if data['has_annotation'] else "否")
        item_status.setForeground(QColor(theme.OK if data['has_annotation'] else theme.TEXT_MUTE))
        item_status.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_list.setItem(row, 1, item_status)
        count_item = QTableWidgetItem(str(len(self.polygons)))
        count_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_list.setItem(row, 2, count_item)

    # =====================================================================
    # 候选类别
    # =====================================================================

    def _count_polygons_by_label(self):
        counts = {}
        for poly in self.polygons:
            label = str(poly.get('label', '')).strip() or '未命名'
            counts[label] = counts.get(label, 0) + 1
        return counts

    @staticmethod
    def _clear_grid(grid):
        while grid.count():
            item = grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _make_chip(self, name, count, kind, active, number=None):
        text = name if len(name) <= 8 else name[:8] + '…'
        show_count = len(name) <= 6
        btn = QPushButton(f"{text} ×{count}" if show_count else text)
        tip = f"{name}\n" + ("本图已标" if kind == 'image' else "数据集共") + f" {count} 个多边形"
        if number:
            tip += f"\n快捷键：数字键 {number}"
        tip += "\n点击即设为「目标类别」"
        btn.setToolTip(tip)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFixedHeight(23)
        btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        btn.setStyleSheet(_chip_qss(kind, active))
        btn.clicked.connect(lambda _checked=False, nm=name: self.set_active_class(nm))
        return btn

    def refresh_candidates(self):
        if not hasattr(self, 'cand_img_grid'):
            return
        self.image_class_counts = self._count_polygons_by_label()
        img_items = sorted(self.image_class_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
        data_items = [(n, c) for n, c in
                      sorted(self.dataset_class_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                      if n not in self.image_class_counts][:3]
        active = self.class_combo.currentText().strip()

        sig = (tuple(img_items), tuple(data_items), active)
        if sig == self._cand_sig:
            return
        self._cand_sig = sig

        self._clear_grid(self.cand_img_grid)
        self._clear_grid(self.cand_data_grid)
        self._key_candidates = [n for n, _ in (img_items or data_items)]

        for i, (name, n) in enumerate(img_items):
            self.cand_img_grid.addWidget(
                self._make_chip(name, n, 'image', name == active, i + 1), i // 2, i % 2)
        for i, (name, n) in enumerate(data_items):
            number = (i + 1) if not img_items else None
            self.cand_data_grid.addWidget(
                self._make_chip(name, n, 'common', name == active, number), i // 2, i % 2)

        if img_items:
            self.cand_img_label.setText(f"本图已标（数字键 1~{len(img_items)} 直选）")
        else:
            self.cand_img_label.setText("本图已标：还没有（画完会自动出现在这里）")
        if data_items:
            tail = "（数字键直选）" if not img_items else ""
            self.cand_data_label.setText(f"数据集常用{tail}")
        else:
            self.cand_data_label.setText("数据集常用：先加载数据集")

    def set_active_class(self, name, note=None):
        name = str(name or '').strip()
        if not name:
            return
        idx = self._ensure_class(name)
        if idx >= 0:
            self.class_combo.blockSignals(True)
            self.class_combo.setCurrentIndex(idx)
            self.class_combo.setEditText(name)
            self.class_combo.blockSignals(False)
        if note:
            self.status_label.setText(note)
        self._cand_sig = None
        self.refresh_candidates()
        self.image_label.setFocus()

    def pick_candidate(self, i):
        cands = self._key_candidates
        if not cands:
            self.status_label.setText("当前没有候选类别（先加载数据集或先标一个多边形）")
            return
        if i >= len(cands):
            self.status_label.setText(f"只列出了 {len(cands)} 个候选类别")
            return
        name = cands[i]
        src = "本图已标" if name in self.image_class_counts else "数据集常用"
        self.set_active_class(name, note=f"已选类别：{name}　（{src}候选 {i + 1}）")

    def adopt_selected_label(self):
        idx = self.selected_poly
        if not (0 <= idx < len(self.polygons)):
            self.status_label.setText("R：先在图上点选一个多边形，再按 R 沿用它的类别")
            return
        label = self.polygons[idx].get('label', '')
        self.set_active_class(label, note=f"已沿用选中多边形的类别：{label}（按 W 继续绘制）")

    def on_auto_pick_toggled(self, checked):
        self.auto_pick_class = bool(checked)
        try:
            set_section("segmentation", {"auto_pick": self.auto_pick_class})
        except Exception:
            pass

    def _auto_pick_for_image(self):
        if not self.auto_pick_class or not self.image_class_counts:
            return None
        top, n = max(sorted(self.image_class_counts.items()), key=lambda kv: kv[1])
        if top == self.class_combo.currentText().strip():
            return None
        self.set_active_class(top)
        return top, n

    # =====================================================================
    # 图像切换与载入
    # =====================================================================

    def on_image_list_clicked(self, row, column):
        if row == self.last_selected_row:
            return
        if not self.check_unsaved_changes():
            if self.last_selected_row != -1:
                self.image_list.selectRow(self.last_selected_row)
            else:
                self.image_list.clearSelection()
            return
        self.load_image_data(row)

    def load_image_data(self, row):
        if not (0 <= row < len(self.image_list_data)):
            return False
        data = self.image_list_data[row]
        image = imread_unicode(data['path'])
        if image is None:
            QMessageBox.warning(self.parent, "错误", "无法读取图像")
            if self.last_selected_row >= 0:
                self.image_list.selectRow(self.last_selected_row)
            return False

        self.last_selected_row = row
        self.current_image_path = data['path']
        self.current_cv_img = image
        self.qt_pixmap = cv_img_to_qt(self.current_cv_img)
        self.img_height, self.img_width = self.current_cv_img.shape[:2]
        if getattr(self, 'image_frame', None) is not None and self.img_height > 0:
            self.image_frame.set_ratio(self.img_width / self.img_height)

        # 重置编辑状态
        self.polygons = []
        self.selected_poly = -1
        self.selected_vertex = None
        self.drag_kind = None
        self.drag_start_img = None
        self.drag_start_points = None
        self.is_modified = False
        self._label_load_error = None
        self.draft_points = []
        self.mouse_img_pos = None
        self.drawing = False
        if hasattr(self, 'btn_draw_poly'):
            self.btn_draw_poly.setChecked(False)
        self.image_label.setCursor(Qt.CursorShape.ArrowCursor)
        self._refresh_draw_buttons()

        if data.get('label_path'):
            try:
                polygons = read_labelme_polygons(data['label_path'])
            except SegmentationFormatError as exc:
                self.polygons = []
                self._label_load_error = str(exc)
                QMessageBox.warning(
                    self.parent, "标注无法编辑",
                    f"{exc}\n为保护原文件，已禁止保存。请修正标注后重新加载。")
            else:
                self.polygons = polygons
                for poly in polygons:
                    self._ensure_class(poly['label'])

        self._undo.clear()                        # 撤销历史仅属于当前图片
        self._saved_polygons = copy.deepcopy(self.polygons)
        self._drag_undo_state = None
        self.refresh_candidates()
        self.btn_save_annot.setEnabled(not self._label_load_error)
        picked = self._auto_pick_for_image()
        note = f"正在标注: {data['name']}"
        if self._label_load_error:
            note = f"标注无效，已禁止保存：{self._label_load_error}"
        if picked:
            note += f"　·　已预选「{picked[0]}」(本图 {picked[1]} 个多边形)"
        self.status_label.setText(note)

        self.reset_view_fit()
        self._update_img_count()
        self.image_label.setFocus()
        self.save_settings()
        return True

    def go_prev_image(self):
        self.switch_image_by_offset(-1)

    def go_next_image(self):
        self.switch_image_by_offset(1)

    def switch_image_by_offset(self, offset):
        if not self.image_list_data:
            return
        if self.last_selected_row < 0:
            target = 0
        else:
            target = self.last_selected_row + offset
            if target < 0 or target >= len(self.image_list_data):
                self.status_label.setText("已是第一张" if offset < 0 else "已是最后一张")
                return
        if not self.check_unsaved_changes():
            return
        if not self.load_image_data(target):
            return
        self.image_list.selectRow(target)
        item = self.image_list.item(target, 0)
        if item:
            self.image_list.scrollToItem(item)

    def _update_img_count(self):
        if not hasattr(self, 'img_count_label'):
            return
        total = len(self.image_list_data)
        row = getattr(self, 'last_selected_row', -1)
        cur = row + 1 if 0 <= row < total else 0
        self.btn_prev_image.setEnabled(row > 0)
        self.btn_next_image.setEnabled(total > 0 and row < total - 1)
        self._update_zoom_controls()
        if total:
            self.img_count_label.setText(
                f'<span style="color:{theme.ACCENT};font-weight:600">{cur}</span>'
                f'<span style="color:{theme.TEXT_SUB}"> / {total}</span>')
        else:
            self.img_count_label.setText(
                f'<span style="color:{theme.TEXT_MUTE}">0 / 0</span>')

    # =====================================================================
    # 视图变换（与标注页一致：适应窗口 / 1:1 / 滚轮 / 平移）
    # =====================================================================

    def reset_view_fit(self):
        self.auto_fit = True
        self._actual_pixels = False
        if self.qt_pixmap is None:
            return
        label_w = self.image_label.width()
        label_h = self.image_label.height()
        if label_w == 0 or label_h == 0:
            return
        avail_w = max(1, label_w - 4)
        avail_h = max(1, label_h - 4)
        self.scale_factor = max(1e-6, min(avail_w / self.img_width, avail_h / self.img_height))
        new_w = self.img_width * self.scale_factor
        new_h = self.img_height * self.scale_factor
        self.offset = QPointF((label_w - new_w) / 2, (label_h - new_h) / 2)
        self._align_device_origin(self.image_label.devicePixelRatioF())
        self._update_zoom_controls()
        self.image_label.update()

    def show_actual_pixels(self):
        if self.qt_pixmap is None:
            return
        self.auto_fit = False
        self._actual_pixels = True
        dpr = self.image_label.devicePixelRatioF()
        self._zoom_at(1 / dpr, self.image_label.rect().center())
        self._align_device_origin(dpr)
        self._update_zoom_controls()
        self.image_label.update()

    def _zoom_at(self, scale, anchor):
        self.offset = anchor - (anchor - self.offset) * (scale / self.scale_factor)
        self.scale_factor = scale

    def _align_device_origin(self, dpr):
        self.offset = QPointF(round(self.offset.x() * dpr) / dpr,
                              round(self.offset.y() * dpr) / dpr)

    def _update_zoom_controls(self):
        if not hasattr(self, 'zoom_label'):
            return
        available = self.qt_pixmap is not None
        self.btn_draw_poly.setEnabled(available and not self._label_load_error)
        self.btn_reset_view.setEnabled(available)
        self.btn_actual_pixels.setEnabled(available)
        self.btn_reset_view.setChecked(available and self.auto_fit)
        self.btn_actual_pixels.setChecked(available and self._actual_pixels)
        if available:
            percent = 100 * self.scale_factor * self.image_label.devicePixelRatioF()
            text = f"{percent:.1f}%" if percent < 10 else f"{percent:.0f}%"
        else:
            text = "—"
        if self.zoom_label.text() != text:
            self.zoom_label.setText(text)

    def _sync_view_dpr(self, dpr):
        if dpr == self._view_dpr:
            return
        self._view_dpr = dpr
        if self._actual_pixels:
            self._zoom_at(1 / dpr, self.image_label.rect().center())
        if self._actual_pixels or self.auto_fit:
            self._align_device_origin(dpr)
        self._update_zoom_controls()

    def refit_view_if_auto(self):
        """仍处于自适应状态时，按当前控件尺寸重新适配（切回本页时调用）。"""
        if self.auto_fit and self.qt_pixmap is not None:
            self.reset_view_fit()

    def on_label_resize(self, event):
        QLabel.resizeEvent(self.image_label, event)
        if self.auto_fit or self.qt_pixmap is None:
            self.refit_view_if_auto()
            return
        old = event.oldSize()
        if old.width() > 0 and old.height() > 0:
            dx = (self.image_label.width() - old.width()) / 2
            dy = (self.image_label.height() - old.height()) / 2
            if dx or dy:
                self.offset += QPointF(dx, dy)
                if self._actual_pixels:
                    self._align_device_origin(self.image_label.devicePixelRatioF())
                self.image_label.update()

    def on_label_show(self, event):
        QLabel.showEvent(self.image_label, event)
        QTimer.singleShot(0, self.refit_view_if_auto)

    def on_wheel_event(self, event):
        if self.qt_pixmap is None:
            return
        angle = event.angleDelta().y()
        if angle == 0:
            return
        self.auto_fit = False
        self._actual_pixels = False
        zoom_rate = 1.1 ** (angle / 120)
        scale = max(0.01, min(self.scale_factor * zoom_rate, 50.0))
        self._zoom_at(scale, event.position())
        self._update_zoom_controls()
        self.image_label.update()

    def img_to_screen(self, x, y):
        return (x * self.scale_factor + self.offset.x(),
                y * self.scale_factor + self.offset.y())

    def screen_to_img_float(self, sx, sy):
        return ((sx - self.offset.x()) / self.scale_factor,
                (sy - self.offset.y()) / self.scale_factor)

    def _clamped_img_pos(self, screen_pos):
        ix, iy = self.screen_to_img_float(screen_pos.x(), screen_pos.y())
        return (max(0.0, min(ix, float(self.img_width))),
                max(0.0, min(iy, float(self.img_height))))

    # =====================================================================
    # 命中检测
    # =====================================================================

    def _tol_img(self):
        return HIT_TOL_PX / max(self.scale_factor, 1e-9)

    def hit_test_vertex(self, sx, sy):
        """屏幕坐标命中的顶点 -> (poly_idx, vertex_idx) 或 None（优先选中多边形 / 最近）。"""
        tol = self._tol_img()
        ix, iy = self.screen_to_img_float(sx, sy)
        best = None
        best_dist = tol
        order = list(range(len(self.polygons)))
        if 0 <= self.selected_poly < len(self.polygons):
            # 选中多边形优先判定，方便继续微调它的顶点
            order.remove(self.selected_poly)
            order.append(self.selected_poly)
        for pi in order:
            points = self.polygons[pi]['points']
            for vi, (px, py) in enumerate(points):
                dist = math.hypot(ix - px, iy - py)
                if dist <= best_dist:
                    best_dist = dist
                    best = (pi, vi)
        return best

    def hit_test_edge(self, sx, sy):
        """屏幕坐标命中的最近边 -> (poly_idx, insert_idx, dist) 或 None。"""
        tol = self._tol_img()
        ix, iy = self.screen_to_img_float(sx, sy)
        best = None
        best_dist = tol
        for pi, poly in enumerate(self.polygons):
            points = poly['points']
            n = len(points)
            for i in range(n):
                x1, y1 = points[i]
                x2, y2 = points[(i + 1) % n]
                dist = point_segment_distance(ix, iy, x1, y1, x2, y2)
                if dist <= best_dist:
                    best_dist = dist
                    best = (pi, i + 1, dist)
        return best

    def hit_test_polygon(self, sx, sy):
        """屏幕坐标命中的多边形索引（后画的在上层；边线容差内也算命中）。"""
        ix, iy = self.screen_to_img_float(sx, sy)
        tol = self._tol_img()
        for pi in range(len(self.polygons) - 1, -1, -1):
            points = self.polygons[pi]['points']
            if point_in_polygon(ix, iy, points):
                return pi
            n = len(points)
            for i in range(n):
                x1, y1 = points[i]
                x2, y2 = points[(i + 1) % n]
                if point_segment_distance(ix, iy, x1, y1, x2, y2) <= tol:
                    return pi
        return -1

    def _draft_close_hit(self, sx, sy):
        """绘制中：屏幕坐标是否落在首点闭合提示圈内（需已有点且 >=3 个顶点）。"""
        if len(self.draft_points) < 3:
            return False
        fx, fy = self.img_to_screen(*self.draft_points[0])
        return math.hypot(sx - fx, sy - fy) <= HIT_TOL_PX + 2

    # =====================================================================
    # 绘制 / 编辑操作
    # =====================================================================

    def current_label(self):
        return self.class_combo.currentText().strip()

    def _refresh_draw_buttons(self):
        drawing = bool(getattr(self, 'drawing', False))
        has_draft = drawing and len(self.draft_points) > 0
        if hasattr(self, 'btn_undo_point'):
            self.btn_undo_point.setEnabled(has_draft)
        if hasattr(self, 'btn_close_poly'):
            self.btn_close_poly.setEnabled(drawing and len(self.draft_points) >= 3)
        if hasattr(self, 'btn_delete_poly'):
            self.btn_delete_poly.setEnabled(self.selected_vertex is not None
                                            or 0 <= self.selected_poly < len(self.polygons))
        if hasattr(self, 'btn_clear_all'):
            self.btn_clear_all.setEnabled(bool(self.polygons))

    def enable_draw_poly(self, checked):
        if checked and (self.qt_pixmap is None or self._label_load_error):
            if hasattr(self, 'btn_draw_poly'):
                self.btn_draw_poly.setChecked(False)
            self.drawing = False
            return
        self.drawing = bool(checked)
        self.selected_vertex = None
        self.draft_points = []
        self.mouse_img_pos = None
        if self.drawing:
            self.selected_poly = -1
            self.image_label.setFocus()
            self.image_label.setCursor(Qt.CursorShape.CrossCursor)
            self.status_label.setText(
                "绘制模式 · 左键逐点添加；右键 / 双击 / 回车 / 点击首点 闭合；Backspace 撤销上一点；Esc 取消草稿")
        else:
            if hasattr(self, 'btn_draw_poly'):
                self.btn_draw_poly.setChecked(False)
            self.image_label.setCursor(Qt.CursorShape.ArrowCursor)
            self.status_label.setText(STATUS_BROWSE)
        self._refresh_draw_buttons()
        self.image_label.update()

    def undo_last_point(self):
        if not self.drawing or not self.draft_points:
            return
        self.draft_points.pop()
        self._refresh_draw_buttons()
        if self.draft_points:
            self.status_label.setText(f"已撤销上一点，剩余 {len(self.draft_points)} 个顶点")
        else:
            self.status_label.setText("草稿已清空 · 左键点击开始落点")
        self.image_label.update()

    def finish_draft_polygon(self):
        if not self.drawing:
            return False
        return self.close_polygon()

    def close_polygon(self):
        """把草稿闭合成多边形；成功返回 True。"""
        if not self.drawing:
            return False
        points = _clean_polygon_points(self.draft_points)
        if len(points) < 3:
            self.status_label.setText("至少需要 3 个不重合的顶点才能闭合多边形")
            return False
        if polygon_area(points) <= 1e-6:
            self.status_label.setText("多边形面积必须大于 0，无法闭合")
            return False
        label = self.current_label()
        if not label:
            QMessageBox.warning(self.parent, "缺少类别", "请先在「目标类别」中选择或输入类别名")
            return False
        self._ensure_class(label)
        self._push_undo()                          # 撤销点：新增多边形之前
        self.polygons.append({
            'label': label,
            'points': points,
            'group_id': None,
            'shape_flags': {},
        })
        self.selected_poly = len(self.polygons) - 1
        self.selected_vertex = None
        self.draft_points = []
        self.is_modified = True
        self.refresh_candidates()
        self._sync_list_row()
        self._refresh_draw_buttons()
        self.status_label.setText(
            f"已添加多边形「{label}」（共 {len(self.polygons)} 个）· 继续左键逐点绘制下一只，W 退出绘制")
        self.image_label.update()
        return True

    def delete_selected(self):
        if self.selected_vertex is not None:
            pi, vi = self.selected_vertex
            if 0 <= pi < len(self.polygons):
                points = self.polygons[pi]['points']
                if len(points) > 3:
                    self._push_undo()              # 撤销点：删除顶点之前
                    del points[vi]
                    self.selected_vertex = None
                    self.is_modified = True
                    self._refresh_draw_buttons()
                    self.image_label.update()
                    self.status_label.setText(f"已删除顶点，剩余 {len(points)} 个顶点")
                    return
                # 只剩 3 个顶点时删点会破坏多边形 -> 改为删除整个多边形
                self.selected_poly = pi
                self.selected_vertex = None
                return self.delete_selected()
        if 0 <= self.selected_poly < len(self.polygons):
            idx = self.selected_poly
            label = self.polygons[idx].get('label', '')
            self._push_undo()                      # 撤销点：删除整个多边形之前
            del self.polygons[idx]
            self.selected_poly = min(idx, len(self.polygons) - 1) if self.polygons else -1
            self.selected_vertex = None
            self.drag_kind = None
            self.is_modified = True
            self.refresh_candidates()
            self._sync_list_row()
            self._refresh_draw_buttons()
            self.image_label.update()
            self.status_label.setText(f"已删除多边形「{label}」，剩余 {len(self.polygons)} 个")
            return
        self.status_label.setText("先点选一个顶点或多边形，再按 Delete 删除")

    def clear_all_polygons(self):
        if not self.polygons:
            return
        if QMessageBox.question(self.parent, "确认", "确定清空当前图片所有分割多边形？") \
                == QMessageBox.StandardButton.Yes:
            self._push_undo()                      # 撤销点：清空之前
            self.polygons = []
            self.selected_poly = -1
            self.selected_vertex = None
            self.drag_kind = None
            self.is_modified = True
            self.refresh_candidates()
            self._sync_list_row()
            self._refresh_draw_buttons()
            self.image_label.update()

    def _change_polygon_label(self, index, new_label):
        new_label = str(new_label or '').strip()
        if not (0 <= index < len(self.polygons)) or not new_label:
            return False
        poly = self.polygons[index]
        if poly.get('label') == new_label:
            return False
        self._ensure_class(new_label)
        self._push_undo()                          # 撤销点：改类别之前
        poly['label'] = new_label
        self.is_modified = True
        self.refresh_candidates()
        self._sync_list_row()
        self.image_label.update()
        self.status_label.setText(f"已把多边形 #{index + 1} 的类别改为：{new_label}")
        return True

    def toggle_crosshair(self, checked):
        self.crosshair_on = bool(checked)
        if not self.crosshair_on:
            self.crosshair_screen = None
        self.image_label.update()
        set_section("segmentation", {"crosshair": self.crosshair_on})

    # =====================================================================
    # 鼠标 / 键盘事件
    # =====================================================================

    def on_mouse_press(self, event):
        if self.qt_pixmap is None:
            return
        self.image_label.setFocus()
        button = event.button()
        pos = event.position()

        # 右键：绘制中 = 闭合多边形；编辑模式 = 拖动画布（与标注页一致）
        if button == Qt.MouseButton.RightButton:
            if self.drawing:
                if self.draft_points:
                    self.close_polygon()
                return
            self.panning = True
            self.auto_fit = False
            self.last_mouse_pos = pos
            self.image_label.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if button == Qt.MouseButton.MiddleButton:
            self.panning = True
            self.auto_fit = False
            self.last_mouse_pos = pos
            self.image_label.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if button != Qt.MouseButton.LeftButton:
            return

        if self.drawing:
            # 点到首点附近（已 >=3 点）直接闭合
            if self._draft_close_hit(pos.x(), pos.y()):
                self.close_polygon()
                return
            ix, iy = self._clamped_img_pos(pos)
            self.draft_points.append([ix, iy])
            self.mouse_img_pos = (ix, iy)
            self._refresh_draw_buttons()
            self.status_label.setText(
                f"绘制中：{len(self.draft_points)} 个顶点 · 继续点击；右键 / 双击 / 回车 / 点击首点闭合；"
                f"Backspace 撤销；Esc 取消")
            self.image_label.update()
            return

        # ---- 编辑模式 ----
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if ctrl:
            edge = self.hit_test_edge(pos.x(), pos.y())
            if edge is not None:
                pi, insert_idx, _dist = edge
                points = self.polygons[pi]['points']
                ix, iy = self._clamped_img_pos(pos)
                x1, y1 = points[insert_idx - 1]
                x2, y2 = points[insert_idx % len(points)]
                qx, qy, _t = project_on_segment(ix, iy, x1, y1, x2, y2)
                self._push_undo()                  # 撤销点：插入顶点之前
                points.insert(insert_idx, [qx, qy])
                self.selected_poly = pi
                self.selected_vertex = (pi, insert_idx)
                self.is_modified = True
                self._refresh_draw_buttons()
                self.image_label.update()
                self.status_label.setText(f"已在边上插入顶点（共 {len(points)} 个顶点）")
                return

        vertex = self.hit_test_vertex(pos.x(), pos.y())
        if vertex is not None:
            pi, vi = vertex
            self.selected_poly = pi
            self.selected_vertex = (pi, vi)
            self.drag_kind = 'vertex'
            self.drag_start_img = self.screen_to_img_float(pos.x(), pos.y())
            self.drag_start_points = copy.deepcopy(self.polygons[pi]['points'])
            self._drag_undo_state = copy.deepcopy(self.polygons)
            self._refresh_draw_buttons()
            self.image_label.update()
            return

        poly_idx = self.hit_test_polygon(pos.x(), pos.y())
        if poly_idx >= 0:
            self.selected_poly = poly_idx
            self.selected_vertex = None
            self.drag_kind = 'polygon'
            self.drag_start_img = self.screen_to_img_float(pos.x(), pos.y())
            self.drag_start_points = copy.deepcopy(self.polygons[poly_idx]['points'])
            self._drag_undo_state = copy.deepcopy(self.polygons)
            self._refresh_draw_buttons()
            self.image_label.update()
            return

        # 点击空白处：取消选中并进入平移
        had_selection = self.selected_poly != -1 or self.selected_vertex is not None
        self.selected_poly = -1
        self.selected_vertex = None
        self._refresh_draw_buttons()
        if had_selection:
            self.image_label.update()
        self.panning = True
        self.last_mouse_pos = pos
        self.image_label.setCursor(Qt.CursorShape.ClosedHandCursor)

    def on_mouse_double_click(self, event):
        if self.qt_pixmap is None:
            return
        if self.drawing:
            # 双击的最后一次 press 可能已追加一个重合点；close_polygon 会清理连续重复点
            self.close_polygon()
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        idx = self.hit_test_polygon(event.position().x(), event.position().y())
        if idx < 0:
            self.status_label.setText("双击要落在多边形上才能改类别")
            return
        self.selected_poly = idx
        self.selected_vertex = None
        self.image_label.update()
        cur = self.polygons[idx].get('label', '')
        choices = list(self.classes)
        if cur and cur not in choices:
            choices.insert(0, cur)
        if not choices:
            choices = [cur] if cur else []
        if not choices:
            self.status_label.setText("还没有类别，无法改类别")
            return
        name, ok = QInputDialog.getItem(
            self.parent, f"多边形 #{idx + 1} 的类别", "改为：",
            choices, choices.index(cur) if cur in choices else 0, True)
        if ok and name:
            self._change_polygon_label(idx, name)
        event.accept()

    def on_mouse_move(self, event):
        if self.qt_pixmap is None:
            return
        pos = event.position()
        self.crosshair_screen = pos

        # 十字辅助线跟随鼠标
        need_repaint = self.crosshair_on

        if self.panning:
            delta = pos - self.last_mouse_pos
            self.offset += delta
            self.last_mouse_pos = pos
            if not delta.isNull():
                self.auto_fit = False
                if self._actual_pixels:
                    self._align_device_origin(self.image_label.devicePixelRatioF())
                self._update_zoom_controls()
            self.image_label.update()
            return

        if self.drawing:
            self.mouse_img_pos = self._clamped_img_pos(pos)
            self.image_label.update()
            return

        # 拖动顶点
        if self.drag_kind == 'vertex' and self.selected_vertex is not None:
            pi, vi = self.selected_vertex
            if 0 <= pi < len(self.polygons) and vi < len(self.polygons[pi]['points']):
                ix, iy = self._clamped_img_pos(pos)
                self.polygons[pi]['points'][vi] = [ix, iy]
                self.image_label.update()
            return

        # 拖动整块多边形
        if self.drag_kind == 'polygon' and 0 <= self.selected_poly < len(self.polygons):
            if self.drag_start_img is not None and self.drag_start_points:
                ix, iy = self.screen_to_img_float(pos.x(), pos.y())
                dx = ix - self.drag_start_img[0]
                dy = iy - self.drag_start_img[1]
                src = self.drag_start_points
                min_x = min(p[0] for p in src)
                max_x = max(p[0] for p in src)
                min_y = min(p[1] for p in src)
                max_y = max(p[1] for p in src)
                # 把整体位移限制在图像范围内
                dx = max(-min_x, min(dx, self.img_width - max_x))
                dy = max(-min_y, min(dy, self.img_height - max_y))
                self.polygons[self.selected_poly]['points'] = [
                    [p[0] + dx, p[1] + dy] for p in src
                ]
                self.image_label.update()
            return

        if self.drag_kind is None:
            # 悬停光标反馈
            if self.hit_test_vertex(pos.x(), pos.y()) is not None:
                self.image_label.setCursor(Qt.CursorShape.PointingHandCursor)
            elif self.hit_test_polygon(pos.x(), pos.y()) >= 0:
                self.image_label.setCursor(Qt.CursorShape.SizeAllCursor)
            else:
                self.image_label.setCursor(Qt.CursorShape.ArrowCursor)

        if need_repaint:
            self.image_label.update()

    def on_mouse_release(self, event):
        if self.qt_pixmap is None:
            return
        if self.panning:
            self.panning = False
            self.image_label.setCursor(Qt.CursorShape.ArrowCursor)
            self._update_hover_cursor(event.position())
            return
        if self.drag_kind is not None:
            pi = self.selected_poly
            changed = False
            if self.drag_start_points is not None and 0 <= pi < len(self.polygons):
                changed = not self._points_equal(self.drag_start_points,
                                                 self.polygons[pi]['points'])
            if changed:
                if self._drag_undo_state is not None:
                    self._push_undo(self._drag_undo_state)
                self.is_modified = True
                self._refresh_draw_buttons()
            self.drag_kind = None
            self.drag_start_img = None
            self.drag_start_points = None
            self._drag_undo_state = None
            self.image_label.update()
            self._update_hover_cursor(event.position())

    @staticmethod
    def _points_equal(a, b, eps=1e-6):
        if len(a) != len(b):
            return False
        return all(abs(p[0] - q[0]) <= eps and abs(p[1] - q[1]) <= eps
                   for p, q in zip(a, b))

    def _update_hover_cursor(self, pos):
        if self.drawing:
            self.image_label.setCursor(Qt.CursorShape.CrossCursor)
        elif self.hit_test_vertex(pos.x(), pos.y()) is not None:
            self.image_label.setCursor(Qt.CursorShape.PointingHandCursor)
        elif self.hit_test_polygon(pos.x(), pos.y()) >= 0:
            self.image_label.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            self.image_label.setCursor(Qt.CursorShape.ArrowCursor)

    def on_mouse_leave(self, event):
        if self.crosshair_screen is not None:
            self.crosshair_screen = None
            self.image_label.update()

    def on_key_press(self, event):
        key = event.key()
        mods = event.modifiers()
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        alt = bool(mods & Qt.KeyboardModifier.AltModifier)

        # Ctrl+S 保存（同时有页面级 QShortcut 兜底）
        if ctrl and key == Qt.Key.Key_S:
            self.save_annotation()
            event.accept()
            return

        # Ctrl+Z 撤销上一次分割标注动作
        if ctrl and key == Qt.Key.Key_Z:
            self.undo()
            event.accept()
            return

        text = event.text()
        if text and text.isdigit() and text != '0' and not ctrl and not alt:
            self.pick_candidate(int(text) - 1)
            event.accept()
            return
        if key == Qt.Key.Key_R and not ctrl and not alt:
            self.adopt_selected_label()
            event.accept()
            return
        if key == Qt.Key.Key_A or key == Qt.Key.Key_Left:
            self.go_prev_image()
            event.accept()
            return
        if key == Qt.Key.Key_D or key == Qt.Key.Key_Right:
            self.go_next_image()
            event.accept()
            return
        if key == Qt.Key.Key_W and not ctrl and not alt:
            target = not self.btn_draw_poly.isChecked()
            self.btn_draw_poly.setChecked(target)
            self.enable_draw_poly(target)
            event.accept()
            return
        if key == Qt.Key.Key_C and not ctrl and not alt:
            self.btn_crosshair.setChecked(not self.btn_crosshair.isChecked())
            event.accept()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self.drawing:
                self.finish_draft_polygon()
            event.accept()
            return
        if key == Qt.Key.Key_Backspace:
            if self.drawing:
                self.undo_last_point()
            event.accept()
            return
        if key == Qt.Key.Key_Delete:
            self.delete_selected()
            event.accept()
            return
        if key == Qt.Key.Key_Escape:
            if self.drawing:
                if self.draft_points:
                    self.draft_points = []
                    self.mouse_img_pos = None
                    self._refresh_draw_buttons()
                    self.status_label.setText("已取消当前草稿 · 左键重新落点，W 退出绘制")
                    self.image_label.update()
                else:
                    self.btn_draw_poly.setChecked(False)
                    self.enable_draw_poly(False)
            elif self.selected_vertex is not None:
                self.selected_vertex = None
                self._refresh_draw_buttons()
                self.image_label.update()
            elif self.selected_poly != -1:
                self.selected_poly = -1
                self._refresh_draw_buttons()
                self.image_label.update()
            event.accept()
            return
        QLabel.keyPressEvent(self.image_label, event)

    # =====================================================================
    # 渲染
    # =====================================================================

    def _fit_pixmap(self, dpr):
        w = max(1, round(self.img_width * self.scale_factor * dpr))
        h = max(1, round(self.img_height * self.scale_factor * dpr))
        if w * h > FIT_CACHE_MAX_PIXELS:
            return None
        key = (w, h, dpr)
        if (self._scaled_pix is None or self._scaled_key != key
                or self._scaled_src is not self.qt_pixmap):
            self._scaled_pix = self.qt_pixmap.scaled(
                w, h,
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            if self._scaled_pix.isNull():
                self._scaled_pix = None
                return None
            self._scaled_pix.setDevicePixelRatio(dpr)
            self._scaled_key = key
            self._scaled_src = self.qt_pixmap
        return self._scaled_pix

    def _draw_label_text(self, painter, x, baseline, text, col, fm):
        """类别名：纯类别色文字（无描边、无底色），与「数据集标注」页保持一致。

        不加描边/阴影：深色 halo 描边在高倍率下会让字芯发糊、看着像黑字，
        与标注页 ``LABEL_STYLE='plain'`` 的清晰度和配色统一。
        """
        if not text:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        path = QPainterPath()
        path.addText(QPointF(x, baseline), painter.font(), text)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(col)
        painter.drawPath(path)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

    def _screen_points(self, points):
        return [QPointF(*self.img_to_screen(x, y)) for x, y in points]

    def on_paint_event(self, event):
        painter = QPainter(self.image_label)
        try:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.fillRect(self.image_label.rect(), QColor(theme.CANVAS))

            if self.qt_pixmap is None:
                painter.setPen(QColor(theme.CANVAS_TEXT))
                painter.drawText(self.image_label.rect(), Qt.AlignmentFlag.AlignCenter,
                                 "请加载数据集")
                return

            dpr = self.image_label.devicePixelRatioF()
            self._sync_view_dpr(dpr)
            target_rect = QRectF(
                self.offset.x(), self.offset.y(),
                self.img_width * self.scale_factor,
                self.img_height * self.scale_factor,
            )
            fit_pixmap = self._fit_pixmap(dpr) if self.auto_fit else None
            if fit_pixmap is None:
                draw_visible_pixmap(painter, self.qt_pixmap, target_rect,
                                    QRectF(self.image_label.rect()))
            else:
                painter.drawPixmap(self.offset, fit_pixmap)

            # ---- 已有多边形 ----
            font = painter.font()
            font.setPointSize(10)
            font.setBold(True)
            painter.setFont(font)
            fm = painter.fontMetrics()

            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            for i, poly in enumerate(self.polygons):
                points = poly['points']
                if len(points) < 3:
                    continue
                col = QColor(class_color(poly.get('label', '')))
                is_selected = (i == self.selected_poly)
                fill = QColor(col)
                fill.setAlpha(75 if is_selected else 42)
                pen = QPen(col, 3 if is_selected else 2)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.setPen(pen)
                painter.setBrush(fill)
                screen_pts = self._screen_points(points)
                painter.drawPolygon(QPolygonF(screen_pts))

                # 标签放在最高顶点上方（位置与偏移沿用标注页：左对齐顶点 x、基线上移 3px）
                anchor = min(points, key=lambda p: (p[1], p[0]))
                ax, ay = self.img_to_screen(anchor[0], anchor[1])
                baseline = ay - 3
                if baseline - fm.ascent() < 0:
                    baseline = ay + fm.ascent() + 2
                self._draw_label_text(painter, int(ax), int(baseline),
                                      poly.get('label', ''), col, fm)

                # 选中多边形：绘制所有顶点手柄
                if is_selected:
                    half = HANDLE_PX // 2
                    for vi, (px, py) in enumerate(points):
                        hx, hy = self.img_to_screen(px, py)
                        if self.selected_vertex == (i, vi):
                            painter.setPen(QPen(QColor(0, 229, 255), 2))
                            painter.setBrush(QColor(255, 255, 255))
                            r = half + 3
                            painter.drawEllipse(QPointF(hx, hy), r, r)
                        else:
                            painter.setPen(QPen(QColor(20, 24, 32), 1))
                            painter.setBrush(QColor(255, 255, 255))
                            painter.drawRect(int(round(hx - half)), int(round(hy - half)),
                                             HANDLE_PX, HANDLE_PX)

            # ---- 正在绘制的草稿多边形 ----
            if self.drawing and self.draft_points:
                col = QColor(class_color(self.current_label() or '?'))
                pen = QPen(col, 2)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                draft_screen = self._screen_points(self.draft_points)
                if len(draft_screen) >= 2:
                    painter.drawPolyline(QPolygonF(draft_screen))
                if len(draft_screen) >= 2 and self.mouse_img_pos is not None:
                    mx, my = self.img_to_screen(*self.mouse_img_pos)
                    mouse_pt = QPointF(mx, my)
                    dash = QPen(col, 1.5, Qt.PenStyle.DashLine)
                    painter.setPen(dash)
                    painter.drawLine(draft_screen[-1], mouse_pt)
                    if len(draft_screen) >= 2:
                        closer = QColor(col)
                        closer.setAlpha(160)
                        dash_close = QPen(closer, 1.2, Qt.PenStyle.DotLine)
                        painter.setPen(dash_close)
                        painter.drawLine(mouse_pt, draft_screen[0])

                # 顶点圆点 + 首点闭合提示
                painter.setPen(QPen(QColor(20, 24, 32), 1))
                painter.setBrush(QColor(255, 255, 255))
                for pt in draft_screen:
                    painter.drawEllipse(pt, 3.2, 3.2)
                if len(draft_screen) >= 3:
                    near = (self.mouse_img_pos is not None
                            and math.hypot(self.mouse_img_pos[0] - self.draft_points[0][0],
                                           self.mouse_img_pos[1] - self.draft_points[0][1])
                            <= self._tol_img() + 2 / max(self.scale_factor, 1e-9))
                    first = draft_screen[0]
                    if near:
                        painter.setPen(QPen(QColor(255, 255, 255), 2))
                        painter.setBrush(col)
                        painter.drawEllipse(first, 7, 7)
                    else:
                        painter.setPen(QPen(col, 2))
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        painter.drawEllipse(first, 6, 6)

            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

            # ---- 十字辅助线 ----
            if self.crosshair_on and self.crosshair_screen is not None:
                self._paint_crosshair(painter, target_rect)
        finally:
            painter.end()

    def _paint_crosshair(self, painter, img_rect):
        pt = self.crosshair_screen
        if pt is None:
            return
        visible = img_rect.intersected(QRectF(self.image_label.rect()))
        if visible.isEmpty() or not visible.contains(pt):
            return
        sp = pt.toPoint()
        x, y = sp.x() + 0.5, sp.y() + 0.5
        painter.save()
        pen = QPen(QColor(0, 229, 255, 190), 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawLine(QPointF(visible.left(), y), QPointF(visible.right(), y))
        painter.drawLine(QPointF(x, visible.top()), QPointF(x, visible.bottom()))
        painter.restore()

    # =====================================================================
    # 撤销（Ctrl+Z）
    # =====================================================================

    def _push_undo(self, snapshot=None):
        """在动作发生前调用：把当前多边形列表压入撤销栈（最多 60 步）。"""
        self._undo.push(copy.deepcopy(self.polygons) if snapshot is None else snapshot)

    def undo(self):
        """Ctrl+Z：撤销上一次分割标注动作，恢复动作前的多边形与修改状态。"""
        snapshot = self._undo.pop()
        if snapshot is None:
            self.status_label.setText("没有可撤销的操作")
            return False
        self.polygons = copy.deepcopy(snapshot)
        self.selected_poly = -1
        self.selected_vertex = None
        self.drag_kind = None
        self.drag_start_img = None
        self.drag_start_points = None
        self._drag_undo_state = None
        # 与磁盘最近一次读入/保存的内容比较，撤销回已保存状态时不再误报未保存
        self.is_modified = (self.polygons != self._saved_polygons)
        self.refresh_candidates()
        self._sync_list_row()
        self._refresh_draw_buttons()
        self.image_label.update()
        self.status_label.setText(f"已撤销上一步操作（Ctrl+Z，剩余 {len(self._undo)} 步）")
        return True

    # =====================================================================
    # 模型预测（加载模型 -> 预测 -> 写入 Labelme JSON）
    # =====================================================================

    def load_predict_model(self):
        """点击「加载模型」：加载 .pt（同一路径复用模型）并立即预测当前图片。"""
        if self._label_load_error:
            QMessageBox.warning(self.parent, "无法预测",
                                "原标注未能完整加载，为保护文件已禁止预测写入。")
            return False
        if self.qt_pixmap is None or not self.current_image_path:
            QMessageBox.warning(self.parent, "无法预测", "请先加载数据集并打开一张图片")
            return False
        path = self.predict_model_edit.text().strip()
        if not path or not Path(path).is_file():
            start = path or self.dataset_dir_edit.text().strip() or "."
            fname, _ = self._file_dialog(self.parent, "选择预测模型", start, "YOLO 模型 (*.pt)")
            if not fname:
                return False
            path = fname
            self.predict_model_edit.setText(path)
        try:
            if self.predict_model is None or self.predict_model_path != path:
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    self.predict_model = load_model(path)
                    self.predict_model_path = path
                finally:
                    QApplication.restoreOverrideCursor()
            return self.run_prediction()
        except PredictionError as exc:
            QMessageBox.warning(self.parent, "模型预测失败", str(exc))
            self.status_label.setText(f"模型预测失败：{exc}")
            return False

    def run_prediction(self):
        """对当前图片推理一次：预测多边形并入当前标注并写入 Labelme JSON。"""
        if self.predict_model is None:
            self.status_label.setText("请先点「加载模型」")
            return False
        if self._label_load_error:
            QMessageBox.warning(self.parent, "无法预测",
                                "原标注未能完整加载，为保护文件已禁止预测写入。")
            return False
        if self.qt_pixmap is None or not self.current_image_path:
            return False
        conf = float(self.predict_conf.value()) if hasattr(self, 'predict_conf') else DEFAULT_CONF
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            predictions = predict_polygons(self.predict_model, self.current_cv_img, conf=conf)
        except PredictionError as exc:
            QMessageBox.warning(self.parent, "模型预测失败", str(exc))
            self.status_label.setText(f"模型预测失败：{exc}")
            return False
        finally:
            QApplication.restoreOverrideCursor()

        added = self.apply_predictions(predictions)
        if not added:
            self.status_label.setText(
                f"模型预测：没有新增多边形（与已有图形重叠，或置信度阈值 {conf:.2f} 过高）")
            return True
        if self.save_annotation():
            row = self.last_selected_row
            saved_name = Path(self.current_image_path).with_suffix('.json').name
            if 0 <= row < len(self.image_list_data) and self.image_list_data[row].get('label_path'):
                saved_name = Path(self.image_list_data[row]['label_path']).name
            self.status_label.setText(
                f"模型预测：新增 {added} 个多边形，已写入 {saved_name}（Ctrl+Z 可撤销）")
        return True

    @staticmethod
    def _points_bbox(points):
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        return min(xs), min(ys), max(xs), max(ys)

    @classmethod
    def _bbox_iou_from_points(cls, points_a, points_b):
        ax1, ay1, ax2, ay2 = cls._points_bbox(points_a)
        bx1, by1, bx2, by2 = cls._points_bbox(points_b)
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def apply_predictions(self, predictions):
        """把预测多边形并入当前列表，返回新增数量。

        同类别且外接框 IoU≥0.85 的视为重复并跳过；Ctrl+Z 可整体撤回。
        """
        candidates = []
        combined = list(self.polygons)
        for pred in predictions or []:
            label = str(pred.get('label') or '').strip()
            if not label:
                continue
            raw_points = pred.get('points') or []
            points = []
            for pt in raw_points:
                try:
                    x = max(0.0, min(float(pt[0]), float(self.img_width)))
                    y = max(0.0, min(float(pt[1]), float(self.img_height)))
                except (TypeError, ValueError, IndexError):
                    continue
                points.append([x, y])
            points = _clean_polygon_points(points)
            if len(points) < 3 or polygon_area(points) <= 1e-6:
                continue
            duplicate = any(
                str(poly.get('label', '')).strip() == label
                and self._bbox_iou_from_points(points, poly.get('points', [])) >= 0.85
                for poly in combined if len(poly.get('points', [])) >= 3)
            if duplicate:
                continue
            combined.append({'label': label, 'points': points})
            candidates.append({'label': label, 'points': points})
        if not candidates:
            return 0
        self._push_undo()
        for candidate in candidates:
            self._ensure_class(candidate['label'])
            self.polygons.append({
                'label': candidate['label'],
                'points': candidate['points'],
                'group_id': None,
                'shape_flags': {},
            })
        self.is_modified = True
        self.refresh_candidates()
        self._sync_list_row()
        self._refresh_draw_buttons()
        self.image_label.update()
        return len(candidates)

    # =====================================================================
    # 保存
    # =====================================================================

    def _resolve_save_path(self):
        img_path = Path(self.current_image_path)
        row = self.last_selected_row
        if 0 <= row < len(self.image_list_data) and self.image_list_data[row].get('label_path'):
            return Path(self.image_list_data[row]['label_path'])
        # 默认与 labelme 一致：图片同目录同名 .json
        return img_path.with_suffix('.json')

    def save_annotation(self):
        """保存为 Labelme JSON；成功返回 True，失败保留当前编辑状态。"""
        if not self.current_image_path:
            return False
        if self._label_load_error:
            QMessageBox.warning(self.parent, "无法保存",
                                "原标注未能完整加载，为保护文件已禁止覆盖保存。")
            return False
        if self.qt_pixmap is None:
            return False
        save_path = self._resolve_save_path()
        try:
            write_labelme_json(save_path, self.polygons, self.current_image_path,
                               self.img_width, self.img_height)
        except Exception as exc:
            QMessageBox.critical(self.parent, "错误", f"保存失败: {exc}")
            return False

        self.is_modified = False
        self._saved_polygons = copy.deepcopy(self.polygons)  # 撤销时据此判断是否与磁盘一致
        self.status_label.setText(f"已保存: {save_path.name}")
        row = self.last_selected_row
        if 0 <= row < len(self.image_list_data):
            self.image_list_data[row]['label_path'] = str(save_path)
            self.image_list_data[row]['label_error'] = None
            self._sync_list_row()
        return True

    # 供 GUI.py 切页时调用
    def refit_view(self):
        self.refit_view_if_auto()
