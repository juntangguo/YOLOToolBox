# -*- coding: utf-8 -*-
"""旋转框标注模块 RotatedModule（X-AnyLabeling 旋转框 JSON）
================================================================
独立标签页「旋转框标注」：在「数据集标注」的快捷键与操作习惯基础上，
支持带角度的旋转框（OBB）：

- 快捷键保持与标注页一致：W 绘制、A / D 翻页、1～9 选候选类别、R 沿用
  选中框类别、Delete 删除、双击改类别、Ctrl+S 保存、Esc 取消/取消选中、
  滚轮缩放 / 右键平移 / 适应窗口 / 1:1 / 十字线；
- 新增旋转快捷键（选中旋转框后，小角度 1°、大角度 5°）：
      Z  逆时针旋转 5°（大幅度）    X  逆时针旋转 1°（小幅度）
      C  顺时针旋转 1°（小幅度）    V  顺时针旋转 5°（大幅度）
  说明：C 在本页既是旋转键也是原「十字线」键——**选中了框时顺时针旋转 1°**，
  未选中任何框时保持原习惯开关十字线；H 始终可开关十字线；
- 编辑：左键拖动框移动、拖动 8 个手柄在旋转后的局部坐标系缩放、
  Delete 删除、双击改类别；
- 撤销：Ctrl+Z 或「撤销」按钮回到上一次动作之前（绘制 / 移动 / 缩放 /
  旋转 / 删除 / 清空 / 改类别，最多 60 步）；
- 保存格式：X-AnyLabeling 旋转框 JSON（与图片同目录同名 .json）
      shapes[].shape_type = "rotation"，shapes[].label 为类别名，
      shapes[].points 为 4 个角点的像素坐标 [[x, y], ...]（顺时针顺序）；
  只读写 rotation 图形，遇到 polygon / rectangle 等其它类型或损坏 JSON
  会报错并禁止覆盖原文件。
"""
import copy
import json
import math
import os
import tempfile
from pathlib import Path

from PyQt6.QtCore import Qt, QPointF, QRectF, QTimer
from PyQt6.QtGui import (QColor, QPainter, QPen, QPainterPath, QPolygonF,
                         QShortcut, QKeySequence)
from PyQt6.QtWidgets import (QGroupBox, QFormLayout, QLineEdit, QPushButton, QVBoxLayout,
                             QHBoxLayout, QGridLayout, QComboBox, QTableWidget,
                             QTableWidgetItem, QHeaderView, QAbstractItemView, QLabel,
                             QMessageBox, QWidget, QFileDialog, QSizePolicy, QCompleter,
                             QCheckBox, QInputDialog, QScrollArea, QFrame)

from .utils import (cv_img_to_qt, imread_unicode, set_variant, draw_visible_pixmap,
                    AspectRatioFrame, DEFAULT_IMAGE_RATIO)
from . import theme
from .settings import get_section, set_section
from .dataset import class_color, LabelFormatError, read_class_names
from .history import UndoHistory


# ===========================================================================
# 纯函数：旋转框几何与 X-AnyLabeling 旋转框 JSON 读写（无 GUI 依赖，便于单元测试）
# ===========================================================================

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
LEFT_COL_W = 350
STATUS_BROWSE = "浏览模式"
FIT_CACHE_MAX_PIXELS = 8_000_000
HANDLE_SIZE = 8           # 选中框 8 个缩放手柄的屏幕像素尺寸
ROTATE_SMALL = 1.0        # 小幅旋转（度）：X 逆时针 / C 顺时针
ROTATE_LARGE = 5.0        # 大幅旋转（度）：Z 逆时针 / V 顺时针
XANYLABELING_VERSION = "2.4.0"


def normalize_angle(angle):
    """角度归一到 (-180, 180]。"""
    a = (float(angle) + 180.0) % 360.0 - 180.0
    if a <= -180.0:
        a += 360.0
    return a


def rotated_corners(cx, cy, w, h, angle):
    """旋转框 -> 4 个角点（像素坐标，顺时针顺序）。

    局部坐标 (x 右, y 下)：p0=左上、p1=右上、p2=右下、p3=左下。
    ``angle`` 为角度制，正角度在屏幕坐标（y 向下）下表现为顺时针旋转。
    """
    rad = math.radians(float(angle))
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    hw, hh = float(w) / 2.0, float(h) / 2.0
    corners = []
    for lx, ly in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)):
        corners.append([float(cx) + lx * cos_a - ly * sin_a,
                        float(cy) + lx * sin_a + ly * cos_a])
    return corners


def box_from_corners(points):
    """4 个顺序角点 -> {'cx','cy','w','h','angle'}。

    约定 p0→p1 为宽方向、p1→p2 为高方向；外部文件角点从别的角起始时
    仍得到同一个矩形覆盖区域（宽高/角度表示可能相差 90°，但角点一致）。
    """
    if not isinstance(points, (list, tuple)) or len(points) != 4:
        raise ValueError("旋转框必须有 4 个角点")
    try:
        pts = [(float(p[0]), float(p[1])) for p in points]
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("旋转框角点必须为数值") from exc
    if not all(math.isfinite(v) for pt in pts for v in pt):
        raise ValueError("旋转框角点必须为有限数值")
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pts
    w = math.hypot(x1 - x0, y1 - y0)
    h = math.hypot(x2 - x1, y2 - y1)
    if w <= 1e-9 or h <= 1e-9:
        raise ValueError("旋转框宽高必须大于 0")
    cx = (x0 + x1 + x2 + x3) / 4.0
    cy = (y0 + y1 + y2 + y3) / 4.0
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
    return {'cx': cx, 'cy': cy, 'w': w, 'h': h, 'angle': normalize_angle(angle)}


def box_corners(box):
    """旋转框字典 -> 4 个角点。"""
    return rotated_corners(box['cx'], box['cy'], box['w'], box['h'], box['angle'])


def _polygon_area(points):
    total = 0.0
    n = len(points)
    if n < 3:
        return 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def point_in_box(px, py, box, tol=0.0):
    """判断点是否在旋转框内（tol 为图像坐标容差）。"""
    rad = math.radians(float(box['angle']))
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    dx, dy = float(px) - float(box['cx']), float(py) - float(box['cy'])
    local_x = dx * cos_a + dy * sin_a
    local_y = -dx * sin_a + dy * cos_a
    return (abs(local_x) <= float(box['w']) / 2.0 + tol
            and abs(local_y) <= float(box['h']) / 2.0 + tol)


def handle_local_points(w, h):
    """8 个缩放手柄在框局部坐标系里的位置（tl/tr/bl/br 为四角，t/b/l/r 为边中点）。"""
    hw, hh = float(w) / 2.0, float(h) / 2.0
    return {
        'tl': (-hw, -hh), 'tr': (hw, -hh), 'bl': (-hw, hh), 'br': (hw, hh),
        't': (0.0, -hh), 'b': (0.0, hh), 'l': (-hw, 0.0), 'r': (hw, 0.0),
    }


def local_to_world(box, lx, ly):
    """框局部坐标 -> 图像坐标。"""
    rad = math.radians(float(box['angle']))
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    return (float(box['cx']) + lx * cos_a - ly * sin_a,
            float(box['cy']) + lx * sin_a + ly * cos_a)


def constrain_rotated_box(box, img_width, img_height, min_size=2.0):
    """把旋转框限制在图像内部。

    旋转后轴对齐外接半宽高可能超出图片：先按比例缩小宽高（保角度），
    再把中心夹到能容纳整个框的位置；正常尺寸的框只表现为边界夹紧。
    """
    W, H = float(img_width), float(img_height)
    w = max(float(min_size), float(box['w']))
    h = max(float(min_size), float(box['h']))
    angle = normalize_angle(box['angle'])
    rad = math.radians(angle)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    ex = abs(cos_a) * w / 2.0 + abs(sin_a) * h / 2.0
    ey = abs(sin_a) * w / 2.0 + abs(cos_a) * h / 2.0
    scale = 1.0
    if ex > 0:
        scale = min(scale, (W / 2.0) / ex)
    if ey > 0:
        scale = min(scale, (H / 2.0) / ey)
    if scale < 1.0:
        w = max(float(min_size), w * scale)
        h = max(float(min_size), h * scale)
        ex = abs(cos_a) * w / 2.0 + abs(sin_a) * h / 2.0
        ey = abs(sin_a) * w / 2.0 + abs(cos_a) * h / 2.0
    cx, cy = float(box['cx']), float(box['cy'])
    cx = max(ex, min(cx, W - ex)) if ex * 2.0 <= W else W / 2.0
    cy = max(ey, min(cy, H - ey)) if ey * 2.0 <= H else H / 2.0
    return {'cx': cx, 'cy': cy, 'w': w, 'h': h, 'angle': angle}


def resize_rotated_box(start_box, handle, ix, iy, img_width, img_height, min_size=2.0):
    """拖动手柄调整旋转框。

    在框的局部坐标系（u 沿宽方向、v 沿高方向）里改对应边，再把新的
    局部中心换算回图像坐标，所以旋转后的框拖拽方向仍然跟着框走。
    """
    rad = math.radians(float(start_box['angle']))
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    cx, cy = float(start_box['cx']), float(start_box['cy'])
    # 鼠标相对中心在局部坐标系的投影
    px = (ix - cx) * cos_a + (iy - cy) * sin_a
    py = -(ix - cx) * sin_a + (iy - cy) * cos_a
    hw, hh = float(start_box['w']) / 2.0, float(start_box['h']) / 2.0
    left, right = -hw, hw
    top, bottom = -hh, hh
    if handle in ('l', 'tl', 'bl'):
        left = min(px, right - min_size)
    if handle in ('r', 'tr', 'br'):
        right = max(px, left + min_size)
    if handle in ('t', 'tl', 'tr'):
        top = min(py, bottom - min_size)
    if handle in ('b', 'bl', 'br'):
        bottom = max(py, top + min_size)
    nw, nh = right - left, bottom - top
    local_cx, local_cy = (left + right) / 2.0, (top + bottom) / 2.0
    ncx = cx + local_cx * cos_a - local_cy * sin_a
    ncy = cy + local_cx * sin_a + local_cy * cos_a
    return constrain_rotated_box(
        {'cx': ncx, 'cy': ncy, 'w': nw, 'h': nh, 'angle': start_box['angle']},
        img_width, img_height, min_size)


def _shape_meta(shape):
    """保留 X-AnyLabeling 图形上与本工具无关的附加字段，避免保存时丢失。"""
    flags = shape.get('flags')
    attributes = shape.get('attributes')
    description = shape.get('description')
    return {
        'group_id': shape.get('group_id'),
        'description': description if isinstance(description, str) else '',
        'difficult': bool(shape.get('difficult', False)),
        'shape_flags': dict(flags) if isinstance(flags, dict) else {},
        'attributes': dict(attributes) if isinstance(attributes, dict) else {},
        'score': shape.get('score'),
    }


def read_obb_annotations(json_path):
    """读取 X-AnyLabeling 旋转框 JSON -> 旋转框字典列表。

    只接受 ``shapes`` 中 ``shape_type == "rotation"`` 的图形：
    ``label`` 为类别名、``points`` 必须恰好是 4 个数值角点且面积大于 0。
    遇到其他 shape_type、损坏 JSON 或非法角点时抛出 ``LabelFormatError``，
    调用方不得用不完整结果覆盖原文件。
    """
    json_path = Path(json_path)
    try:
        with open(json_path, 'r', encoding='utf-8-sig') as stream:
            data = json.load(stream)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LabelFormatError(f"X-AnyLabeling JSON 无法解析: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get('shapes'), list):
        raise LabelFormatError("X-AnyLabeling JSON 缺少 shapes 列表")

    rows = []
    for index, shape in enumerate(data['shapes'], 1):
        if not isinstance(shape, dict):
            raise LabelFormatError(f"第 {index} 个图形格式无效")
        label = str(shape.get('label') or '').strip()
        if not label:
            raise LabelFormatError(f"第 {index} 个图形缺少 label")
        shape_type = str(shape.get('shape_type') or '').strip().lower()
        if shape_type != 'rotation':
            raise LabelFormatError(
                f"第 {index} 个图形是 {shape_type or '未填写 shape_type'}，"
                f"旋转框标注只支持 shape_type=rotation（旋转框）")
        raw_points = shape.get('points')
        if not isinstance(raw_points, (list, tuple)) or len(raw_points) != 4:
            count = len(raw_points) if isinstance(raw_points, (list, tuple)) else 0
            raise LabelFormatError(
                f"第 {index} 个旋转框必须恰好有 4 个角点，当前 {count} 个")
        points = []
        for pt in raw_points:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                raise LabelFormatError(f"第 {index} 个旋转框角点格式无效")
            try:
                x, y = float(pt[0]), float(pt[1])
            except (TypeError, ValueError) as exc:
                raise LabelFormatError(f"第 {index} 个旋转框角点必须为数值") from exc
            if not (math.isfinite(x) and math.isfinite(y)):
                raise LabelFormatError(f"第 {index} 个旋转框角点必须为有限数值")
            points.append([x, y])
        if _polygon_area(points) <= 1e-6:
            raise LabelFormatError(f"第 {index} 个旋转框面积必须大于 0")
        try:
            geom = box_from_corners(points)
            rebuilt = rotated_corners(geom['cx'], geom['cy'], geom['w'], geom['h'], geom['angle'])
        except ValueError as exc:
            raise LabelFormatError(f"第 {index} 个旋转框角点无效: {exc}") from exc
        # 4 个角点必须构成矩形（相邻边垂直、对边等长），否则不能当旋转框编辑
        scale = max(1.0, abs(geom['w']), abs(geom['h']))
        if any(math.hypot(a[0] - b[0], a[1] - b[1]) > max(1e-3, 1e-6 * scale)
               for a, b in zip(points, rebuilt)):
            raise LabelFormatError(f"第 {index} 个旋转框的 4 个角点不能构成矩形")
        rows.append({'label': label, 'corners': points, **_shape_meta(shape)})
    return rows


def read_obb_objects(json_path, img_w, img_h, class_names=None):
    """读取 X-AnyLabeling 旋转框 JSON -> 像素坐标旋转框列表。"""
    if img_w <= 0 or img_h <= 0:
        raise LabelFormatError("图片宽高必须大于 0")
    W, H = float(img_w), float(img_h)
    boxes = []
    name = Path(json_path).name
    for index, row in enumerate(read_obb_annotations(json_path), 1):
        label = row['label']
        points = [[max(0.0, min(x, W)), max(0.0, min(y, H))] for x, y in row['corners']]
        if _polygon_area(points) <= 1e-6:
            raise LabelFormatError(f"{name} 第 {index} 个旋转框夹回图内后面积必须大于 0")
        try:
            geom = box_from_corners(points)
        except ValueError as exc:
            raise LabelFormatError(f"{name} 第 {index} 个旋转框: {exc}") from exc
        if class_names and label in class_names:
            cid = class_names.index(label)
        else:
            cid = -1
        boxes.append({'class_id': cid, 'class_name': label, **geom,
                      'group_id': row['group_id'], 'description': row['description'],
                      'difficult': row['difficult'], 'shape_flags': row['shape_flags'],
                      'attributes': row['attributes'], 'score': row['score']})
    return boxes


def build_obb_payload(boxes, img_path, save_path, width, height):
    """把旋转框列表组织成 X-AnyLabeling 旋转框 JSON 字典（保存前完整校验）。"""
    W, H = float(width), float(height)
    if not (math.isfinite(W) and math.isfinite(H)) or W <= 0 or H <= 0:
        raise ValueError("图片宽高必须是大于 0 的有限数值")

    shapes = []
    for index, box in enumerate(boxes, 1):
        label = str(box.get('class_name', '')).strip()
        if not label:
            raise ValueError(f"第 {index} 个旋转框缺少类别名")
        try:
            cx, cy, w, h, angle = (float(box[k]) for k in ('cx', 'cy', 'w', 'h', 'angle'))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"第 {index} 个旋转框参数无效") from exc
        if not all(math.isfinite(v) for v in (cx, cy, w, h, angle)):
            raise ValueError(f"第 {index} 个旋转框参数必须为有限数值")
        if w <= 0 or h <= 0:
            raise ValueError(f"第 {index} 个旋转框宽高必须大于 0")
        corners = rotated_corners(cx, cy, w, h, angle)
        points = []
        for x, y in corners:
            x = max(0.0, min(float(x), W))
            y = max(0.0, min(float(y), H))
            points.append([round(x, 4), round(y, 4)])
        if _polygon_area(points) <= 1e-6:
            raise ValueError(f"第 {index} 个旋转框面积必须大于 0")
        try:
            box_from_corners(points)
        except ValueError as exc:
            raise ValueError(f"第 {index} 个旋转框角点无效: {exc}") from exc
        direction = math.atan2(points[1][1] - points[0][1],
                               points[1][0] - points[0][0]) % (2.0 * math.pi)
        flags = box.get('shape_flags')
        if not isinstance(flags, dict):
            flags = box.get('flags')
        attributes = box.get('attributes')
        description = box.get('description')
        shapes.append({
            'label': label,
            'score': box.get('score'),
            'points': points,
            'group_id': box.get('group_id'),
            'description': description if isinstance(description, str) else '',
            'difficult': bool(box.get('difficult', False)),
            'shape_type': 'rotation',
            'flags': dict(flags) if isinstance(flags, dict) else {},
            'attributes': dict(attributes) if isinstance(attributes, dict) else {},
            'direction': round(direction, 6),
        })

    img_path = Path(img_path)
    save_path = Path(save_path)
    try:
        image_path = Path(os.path.relpath(img_path, save_path.parent)).as_posix()
    except ValueError:
        image_path = img_path.name
    return {
        'version': XANYLABELING_VERSION,
        'flags': {},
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


def write_obb_json(save_path, boxes, img_path, width, height):
    """写出 X-AnyLabeling 旋转框 JSON（UTF-8、中文 label 不转义、原子替换）。"""
    payload = build_obb_payload(boxes, img_path, save_path, width, height)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + '\n'
    _atomic_write_text(save_path, text)


def _chip_qss(kind, active):
    """候选类别小按钮样式（与数据集标注页一致）。"""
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
# 旋转框标注界面
# ===========================================================================

class RotatedModule:
    def __init__(self, parent):
        self.parent = parent

        # ---- 数据 ----
        self.boxes = []                 # [{'class_id','class_name','cx','cy','w','h','angle'}]
        self.current_image_path = None
        self.image_list_data = []
        self.classes = []
        self._loaded_dataset_dir = ""
        self._loaded_classes_file = ""
        self._label_load_error = None

        # ---- 当前图像 ----
        self.current_cv_img = None
        self.qt_pixmap = None
        self.img_width = 0
        self.img_height = 0
        self.is_modified = False
        self.last_selected_row = -1

        # ---- 编辑状态 ----
        self.selected_box_index = -1
        self.resize_handle = None       # 正在拖拽的手柄名 tl/tr/.../r
        self.moving_box = False
        self.drag_start_img = None
        self.drag_start_box = None
        self.handle_size = HANDLE_SIZE

        # ---- 绘制状态（按住左键拖出初始矩形，之后可旋转）----
        self.drawing = False
        self.draw_start_img = None
        self.current_box = None

        # ---- 撤销（Ctrl+Z）----
        self._undo = UndoHistory()
        self._saved_boxes = []          # 最近一次读入/保存到磁盘的框（判断未保存）
        self._drag_undo_state = None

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

    # =====================================================================
    # 界面构建
    # =====================================================================

    def init_ui(self, tab_rotated):
        layout = tab_rotated.layout()
        if layout is None:
            layout = QHBoxLayout(tab_rotated)
        layout.setContentsMargins(0, 0, 0, 0)

        # ---------------- 左侧控制面板 ----------------
        controls_layout = QVBoxLayout()
        controls_layout.setSpacing(10)
        controls_layout.setContentsMargins(0, 0, 4, 0)

        # 1. 数据集配置
        dataset_group = QGroupBox("数据集配置")
        dataset_form = QFormLayout()
        self.dataset_dir_edit = QLineEdit()
        self.dataset_dir_edit.setPlaceholderText("选择旋转框数据集目录")
        btn_dataset = QPushButton("浏览")
        btn_dataset.clicked.connect(self.select_dataset_dir)
        dataset_layout = QHBoxLayout()
        dataset_layout.addWidget(self.dataset_dir_edit)
        dataset_layout.addWidget(btn_dataset)

        self.classes_file_edit = QLineEdit()
        self.classes_file_edit.setPlaceholderText("类别文件(.txt/.yaml)")
        btn_classes = QPushButton("浏览")
        btn_classes.clicked.connect(self.select_classes_file)
        classes_layout = QHBoxLayout()
        classes_layout.addWidget(self.classes_file_edit)
        classes_layout.addWidget(btn_classes)

        format_hint = QLabel("保存为同名 .json（X-AnyLabeling 旋转框 rotation）")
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

        self.cand_img_label = QLabel("本图已框：还没有")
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
            "勾选后：打开一张已有旋转框标注的图片时，目标类别自动切成该图框数最多的那一类。")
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

        # 4. 旋转框工具
        tools_group = QGroupBox("旋转框工具")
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
        self.class_combo.setToolTip("当前目标类别：新画的旋转框使用它（可直接输入新类名）")
        tools_layout.addWidget(QLabel("目标类别:"))
        tools_layout.addWidget(self.class_combo)

        self.btn_draw_box = QPushButton("绘制旋转框")
        self.btn_draw_box.setCheckable(True)
        self.btn_draw_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_draw_box.setToolTip(
            "进入/退出绘制模式，快捷键：W\n"
            "进入后按住左键拖出矩形框（初始角度 0°），松开即选中该框，\n"
            "随后可用 Z / X / C / V 旋转（Z 逆时针 5°、X 逆时针 1°、\n"
            "C 顺时针 1°、V 顺时针 5°）。")
        self.btn_draw_box.clicked.connect(self.enable_draw_box)

        self.btn_crosshair = QPushButton("十字线")
        self.btn_crosshair.setCheckable(True)
        self.btn_crosshair.setChecked(True)
        self.btn_crosshair.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_crosshair.setToolTip(
            "贯穿整幅图像的十字辅助线（对齐虫体边缘）。快捷键：H；\n"
            "未选中旋转框时按 C 也可开关（选中框时 C 为顺时针旋转 1°）。")
        self.btn_crosshair.toggled.connect(self.toggle_crosshair)

        tool_row1 = QHBoxLayout()
        tool_row1.setSpacing(6)
        tool_row1.addWidget(self.btn_draw_box, 1)
        tool_row1.addWidget(self.btn_crosshair)
        tools_layout.addLayout(tool_row1)

        self.btn_delete_box = QPushButton("删除")
        self.btn_delete_box.setToolTip("删除选中的旋转框（Delete）")
        self.btn_delete_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(self.btn_delete_box, "danger")
        self.btn_delete_box.clicked.connect(self.delete_selected_box)

        self.btn_clear_all = QPushButton("清空")
        self.btn_clear_all.setToolTip("清空当前图片的所有旋转框")
        self.btn_clear_all.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(self.btn_clear_all, "danger")
        self.btn_clear_all.clicked.connect(self.clear_all_boxes)

        self.btn_undo = QPushButton("撤销")
        self.btn_undo.setToolTip("撤销上一次旋转框标注动作（Ctrl+Z）")
        self.btn_undo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(self.btn_undo, "ghost")
        self.btn_undo.clicked.connect(self.undo)

        tool_row2 = QHBoxLayout()
        tool_row2.setSpacing(6)
        tool_row2.addWidget(self.btn_delete_box)
        tool_row2.addWidget(self.btn_clear_all)
        tool_row2.addWidget(self.btn_undo)
        tools_layout.addLayout(tool_row2)

        self.btn_save_annot = QPushButton("保存标注")
        self.btn_save_annot.setObjectName("rotated_save")
        self.btn_save_annot.setToolTip("保存当前图片的旋转框标注为同名 .json（Ctrl+S）")
        self.btn_save_annot.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(self.btn_save_annot, "primary")
        self.btn_save_annot.setEnabled(False)
        self.btn_save_annot.clicked.connect(self.save_annotation)
        tools_layout.addWidget(self.btn_save_annot)

        # 旋转快捷键注释（界面上明确标出 Z/X/C/V 与 C 的双重语义）
        rotate_hint = QLabel(
            "旋转快捷键（先点选旋转框，小幅度 1°、大幅度 5°）：\n"
            "Z 逆时针 5°（大幅） · X 逆时针 1°（小幅）\n"
            "C 顺时针 1°（小幅） · V 顺时针 5°（大幅）\n"
            "未选中框时 C 仍为十字线开关（H 始终可开关十字线）")
        rotate_hint.setWordWrap(True)
        rotate_hint.setStyleSheet(f"color: {theme.TEXT_MUTE}; font-size: {theme.FS_MICRO}px;")
        tools_layout.addWidget(rotate_hint)
        tools_group.setLayout(tools_layout)

        controls_layout.addWidget(dataset_group)
        controls_layout.addWidget(img_list_group)
        controls_layout.addWidget(cand_group)
        controls_layout.addWidget(tools_group)

        left_widget = QWidget()
        left_widget.setObjectName("rotated_left_widget")
        left_widget.setLayout(controls_layout)
        left_scroll = QScrollArea()
        left_scroll.setObjectName("rotated_left_scroll")
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setFixedWidth(LEFT_COL_W)
        left_scroll.setWidget(left_widget)
        layout.addWidget(left_scroll)

        # ---------------- 右侧图像区 ----------------
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(5, 5, 5, 5)
        right_layout.setSpacing(6)
        right_layout.addWidget(self._build_view_toolbar())

        self.image_label = QLabel("请加载数据集")
        self.image_label.setObjectName("rotated_image_label")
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

        self.image_frame = AspectRatioFrame(self.image_label, ratio=DEFAULT_IMAGE_RATIO)
        right_layout.addWidget(self.image_frame, 1)

        status_layout = QHBoxLayout()
        status_layout.setContentsMargins(0, 0, 0, 0)
        self.status_label = QLabel("就绪")
        self.status_label.setObjectName("rotated_status_label")
        self.status_label.setProperty("role", "status")
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.status_label.setToolTip(
            "W 绘制旋转框；点选后拖动移动、拖 8 个手柄缩放、双击改类别、Delete 删除；\n"
            "旋转：Z 逆时针 5°，X 逆时针 1°，C 顺时针 1°，V 顺时针 5°；\n"
            "C 未选中框时为十字线（H 始终可开关）；A / D 翻页；1～9 候选类别；R 沿用类别；\n"
            "Ctrl+Z 撤销；Ctrl+S 保存；滚轮缩放；右键拖动平移。")
        status_layout.addWidget(self.status_label, 1)
        right_layout.addLayout(status_layout)
        layout.addWidget(right_widget, 1)

        # 页面级快捷键：Ctrl+S 保存、Ctrl+Z 撤销（仅焦点在本页时生效）
        self._save_shortcut = QShortcut(QKeySequence("Ctrl+S"), tab_rotated)
        self._save_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._save_shortcut.activated.connect(self.save_annotation)
        self._undo_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self.image_label)
        self._undo_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self._undo_shortcut.activated.connect(self.undo)

        self._update_img_count()
        self._restore_settings()
        self.refresh_candidates()

    def _build_view_toolbar(self):
        toolbar = QWidget()
        toolbar.setObjectName("rotated_view_toolbar")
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
        s = get_section("rotated")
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
        if not s:
            return
        ds = (s.get("dataset_dir") or "").strip()
        cf = (s.get("classes_file") or "").strip()
        if ds:
            self.dataset_dir_edit.setText(ds)
        if cf and Path(cf).exists():
            try:
                names = read_class_names(cf)
                self._apply_classes(names, cf)
            except Exception as exc:
                print(f"[rotated] 恢复类别文件失败: {exc}")
        if ds and Path(ds).is_dir():
            QTimer.singleShot(400, self._restore_dataset)

    def _restore_dataset(self):
        last = get_section("rotated").get("last_image")
        try:
            if not self.load_dataset(select_first=False):
                return
        except Exception as exc:
            print(f"[rotated] 恢复数据集失败: {exc}")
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
                    print(f"[rotated] 恢复上次图片失败: {exc}")
                break

    def save_settings(self):
        try:
            set_section("rotated", {
                "dataset_dir": self.dataset_dir_edit.text(),
                "classes_file": self.classes_file_edit.text(),
                "crosshair": self.crosshair_on,
                "auto_pick": self.auto_pick_class,
                "last_image": self.current_image_path or "",
            })
        except Exception as exc:
            print(f"[settings] 保存旋转框标注配置失败: {exc}")

    # =====================================================================
    # 类别文件 / 数据集扫描
    # =====================================================================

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
        """确保类别名存在于 self.classes 与下拉框中，返回索引（不存在则追加）。"""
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
        fname, _ = QFileDialog.getOpenFileName(
            self.parent, "选择类别文件", ".", "配置文件 (*.txt *.yaml *.yml)")
        if fname:
            return self.load_classes(fname)
        return False

    def load_classes(self, file_path):
        try:
            names = read_class_names(file_path)
        except Exception as exc:
            QMessageBox.critical(self.parent, "错误", f"加载类别失败: {exc}")
            self.classes_file_edit.setText(self._loaded_classes_file)
            return False
        if not self.check_unsaved_changes():
            self.classes_file_edit.setText(self._loaded_classes_file)
            return False
        old_file = self._loaded_classes_file
        self._apply_classes(names, file_path)
        if self.image_list_data:
            self.dataset_dir_edit.setText(self._loaded_dataset_dir)
            if not self.load_dataset(check_unsaved=False):
                self.classes_file_edit.setText(old_file)
                return False
        return True

    def select_dataset_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self.parent, "选择数据集目录")
        if not dir_path or not self.check_unsaved_changes():
            return False
        old_text = self.dataset_dir_edit.text()
        self.dataset_dir_edit.setText(dir_path)
        # 与其它标注页一致：目录下有 yaml 时顺带读取类别名
        try:
            yaml_files = sorted(list(Path(dir_path).rglob("*.yaml"))
                                + list(Path(dir_path).rglob("*.yml")))
        except OSError:
            yaml_files = []
        for yf in yaml_files:
            try:
                names = read_class_names(yf)
            except (OSError, ValueError):
                continue
            self._apply_classes(names, yf)
            break
        if not self.load_dataset(check_unsaved=False):
            self.dataset_dir_edit.setText(old_text)
            return False
        return True

    @staticmethod
    def _label_path_for(img_path):
        """定位旋转框 JSON：同目录同名 -> images/labels 兄弟目录。找不到返回 None。"""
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
                "当前图片有未保存的旋转框标注，是否保存？\n(选择'否'将丢弃更改，'取消'将留在当前图片)",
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
        discovered_classes = []
        for img_path in img_files:
            label_path = self._label_path_for(img_path)
            annot_count = 0
            has_annot = False
            label_types = set()
            label_error = None
            if label_path is not None:
                try:
                    rows = read_obb_annotations(label_path)
                    annot_count = len(rows)
                    has_annot = annot_count > 0
                    for row in rows:
                        nm = row['label']
                        label_types.add(nm)
                        dataset_counts[nm] = dataset_counts.get(nm, 0) + 1
                        if nm not in self.classes and nm not in discovered_classes:
                            discovered_classes.append(nm)
                except LabelFormatError as exc:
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

        for nm in discovered_classes:
            self._ensure_class(nm)
        self.image_list_data = image_list_data
        self._loaded_dataset_dir = dataset_dir
        self.update_image_list_ui()
        self.last_selected_row = -1
        self.current_image_path = None
        self.boxes = []
        self.is_modified = False
        self._label_load_error = None
        self._undo.clear()
        self._saved_boxes = []
        self._drag_undo_state = None
        self.current_cv_img = None
        self.btn_save_annot.setEnabled(False)
        self.qt_pixmap = None
        self._scaled_pix = None
        self._scaled_key = None
        self._scaled_src = None
        self.crosshair_screen = None
        self.selected_box_index = -1
        self.resize_handle = None
        self.moving_box = False
        self.drawing = False
        self.draw_start_img = None
        self.current_box = None
        if hasattr(self, 'btn_draw_box'):
            self.btn_draw_box.setChecked(False)
        self.dataset_class_counts = dataset_counts
        self.image_class_counts = {}
        self._cand_sig = None
        self.refresh_candidates()
        self.image_label.update()
        self.image_label.setFocus()
        self._update_dataset_status()
        self._update_img_count()
        self._update_zoom_controls()
        self.save_settings()

        if select_first and self.image_list_data:
            self.image_list.selectRow(0)
            self.load_image_data(0)
        return True

    def update_image_list_ui(self):
        """填充图像列表（同其它标注页：先切 Interactive，填完一次性算列宽）。"""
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
                status_text = "无效" if data.get('label_error') else (
                    "是" if data['has_annotation'] else "否")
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
            self.status_label.setText(f"旋转框 JSON 模式：{total} 张图均未找到 .json 旋转框标注")
        else:
            self.status_label.setText(f"旋转框 JSON 模式：共 {total} 张图，{found} 张有标注")

    def _sync_current_row(self):
        """把当前图片的旋转框数量 / 已标注状态 / 类别写回列表行。"""
        row = self.last_selected_row
        if not (0 <= row < len(self.image_list_data)):
            return
        data = self.image_list_data[row]
        data['annot_count'] = len(self.boxes)
        data['has_annotation'] = len(self.boxes) > 0
        data['label_types'] = sorted({str(b.get('class_name', '')) for b in self.boxes
                                      if b.get('class_name')})
        name_item = self.image_list.item(row, 0)
        if name_item is not None:
            types = "、".join(data['label_types']) if data['label_types'] else "无"
            name_item.setToolTip(f"{data['name']}\n标注类别：{types}")
        item_status = QTableWidgetItem("是" if data['has_annotation'] else "否")
        item_status.setForeground(QColor(theme.OK if data['has_annotation'] else theme.TEXT_MUTE))
        item_status.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_list.setItem(row, 1, item_status)
        count_item = QTableWidgetItem(str(len(self.boxes)))
        count_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_list.setItem(row, 2, count_item)

    # =====================================================================
    # 候选类别
    # =====================================================================

    def _count_boxes_by_class(self):
        counts = {}
        for box in self.boxes:
            name = str(box.get('class_name', '')).strip() or '未命名'
            counts[name] = counts.get(name, 0) + 1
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
        tip = f"{name}\n" + ("本图已框" if kind == 'image' else "数据集共") + f" {count} 个框"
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
        self.image_class_counts = self._count_boxes_by_class()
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
            self.cand_img_label.setText(f"本图已框（数字键 1~{len(img_items)} 直选）")
        else:
            self.cand_img_label.setText("本图已框：还没有（画完会自动出现在这里）")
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
            self.status_label.setText("当前没有候选类别（先加载数据集或先画一个旋转框）")
            return
        if i >= len(cands):
            self.status_label.setText(f"只列出了 {len(cands)} 个候选类别")
            return
        name = cands[i]
        src = "本图已框" if name in self.image_class_counts else "数据集常用"
        self.set_active_class(name, note=f"已选类别：{name}　（{src}候选 {i + 1}）")

    def adopt_selected_class(self):
        """R 键：把选中旋转框的类别设为「目标类别」。"""
        idx = self.selected_box_index
        if not (0 <= idx < len(self.boxes)):
            self.status_label.setText("R：先在图上点选一个旋转框，再按 R 沿用它的类别")
            return
        name = self.boxes[idx].get('class_name', '')
        self.set_active_class(name, note=f"已沿用选中旋转框的类别：{name}（按 W 继续画）")

    def on_auto_pick_toggled(self, checked):
        self.auto_pick_class = bool(checked)
        try:
            set_section("rotated", {"auto_pick": self.auto_pick_class})
        except Exception:
            pass

    def _auto_pick_class_for_image(self):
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
        self.boxes = []
        self.selected_box_index = -1
        self.resize_handle = None
        self.moving_box = False
        self.drag_start_img = None
        self.drag_start_box = None
        self.drawing = False
        self.draw_start_img = None
        self.current_box = None
        if hasattr(self, 'btn_draw_box'):
            self.btn_draw_box.setChecked(False)
        self.image_label.setCursor(Qt.CursorShape.ArrowCursor)
        self.is_modified = False
        self._label_load_error = None
        self._drag_undo_state = None
        self._undo.clear()
        self._saved_boxes = []

        if data.get('label_path'):
            try:
                boxes = read_obb_objects(data['label_path'], self.img_width, self.img_height,
                                         self.classes if self.classes else None)
            except LabelFormatError as exc:
                self.boxes = []
                self._label_load_error = str(exc)
                QMessageBox.warning(
                    self.parent, "标注无法编辑",
                    f"{exc}\n为保护原文件，已禁止保存。请修正标注后重新加载。")
            else:
                self.boxes = boxes

        self._saved_boxes = copy.deepcopy(self.boxes)
        self.refresh_candidates()
        self.btn_save_annot.setEnabled(not self._label_load_error)
        picked = self._auto_pick_class_for_image()
        note = f"正在标注: {data['name']}"
        if self._label_load_error:
            note = f"标注无效，已禁止保存：{self._label_load_error}"
        if picked:
            note += f"　·　已预选「{picked[0]}」(本图 {picked[1]} 个框)"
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
    # 视图变换（与其它标注页一致）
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
        if hasattr(self, 'btn_draw_box'):
            self.btn_draw_box.setEnabled(available and not self._label_load_error)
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
        if self.auto_fit and self.qt_pixmap is not None:
            self.reset_view_fit()

    def refit_view(self):
        self.refit_view_if_auto()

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

    def hit_test_box(self, sx, sy):
        """屏幕坐标命中的旋转框索引（容差内优先选面积更小的框）。"""
        ix, iy = self.screen_to_img_float(sx, sy)
        tol = 4.0 / max(self.scale_factor, 1e-9)
        best = -1
        best_area = None
        for i, box in enumerate(self.boxes):
            if point_in_box(ix, iy, box, tol):
                area = float(box['w']) * float(box['h'])
                if best == -1 or area < best_area:
                    best = i
                    best_area = area
        return best

    def hit_test_handle(self, sx, sy):
        """屏幕坐标命中的缩放手柄名，未命中返回 None。"""
        if not (0 <= self.selected_box_index < len(self.boxes)):
            return None
        box = self.boxes[self.selected_box_index]
        half = self.handle_size / 2.0
        for name, (lx, ly) in handle_local_points(box['w'], box['h']).items():
            wx, wy = local_to_world(box, lx, ly)
            hx, hy = self.img_to_screen(wx, wy)
            if abs(sx - hx) <= half and abs(sy - hy) <= half:
                return name
        return None

    # =====================================================================
    # 编辑动作：绘制 / 移动 / 缩放 / 旋转 / 删除 / 撤销
    # =====================================================================

    def enable_draw_box(self, checked):
        if checked and (self.qt_pixmap is None or self._label_load_error):
            if hasattr(self, 'btn_draw_box'):
                self.btn_draw_box.setChecked(False)
            self.drawing = False
            return
        self.drawing = bool(checked)
        self.draw_start_img = None
        self.current_box = None
        if self.drawing:
            self.selected_box_index = -1
            self.image_label.setFocus()
            self.image_label.setCursor(Qt.CursorShape.CrossCursor)
            self.status_label.setText(
                "绘制模式 · 按住左键拖动画旋转框（初始角度 0°）；松开后可 Z/X/C/V 旋转，W 退出")
        else:
            if hasattr(self, 'btn_draw_box'):
                self.btn_draw_box.setChecked(False)
            self.image_label.setCursor(Qt.CursorShape.ArrowCursor)
            self.status_label.setText(STATUS_BROWSE)
        self.image_label.update()

    def _box_from_drag(self, start, current):
        """拖动起止点 -> 旋转框（初始角度 0°）；宽高不足 2px 返回 None。"""
        x1, x2 = sorted((float(start[0]), float(current[0])))
        y1, y2 = sorted((float(start[1]), float(current[1])))
        if x2 - x1 <= 2 or y2 - y1 <= 2:
            return None
        return constrain_rotated_box(
            {'cx': (x1 + x2) / 2.0, 'cy': (y1 + y2) / 2.0,
             'w': x2 - x1, 'h': y2 - y1, 'angle': 0.0},
            self.img_width, self.img_height)

    def rotate_selected(self, delta_deg):
        """旋转选中的旋转框。

        Z = -5°（逆时针大幅旋转）、X = -1°（逆时针小幅度微调）、
        C = +1°（顺时针小幅度微调）、V = +5°（顺时针大幅旋转）。
        旋转后做图像边界约束（必要时等比缩小并夹住中心）。
        """
        idx = self.selected_box_index
        if not (0 <= idx < len(self.boxes)):
            self.status_label.setText(
                "先点选一个旋转框，再按 Z/X/C/V 旋转（未选中时 C 仍是十字线开关）")
            return False
        box = self.boxes[idx]
        new_box = constrain_rotated_box(
            {'cx': box['cx'], 'cy': box['cy'], 'w': box['w'], 'h': box['h'],
             'angle': normalize_angle(float(box['angle']) + float(delta_deg))},
            self.img_width, self.img_height)
        self._push_undo()               # 撤销点：旋转之前
        box.update(new_box)
        self.is_modified = True
        self.image_label.update()
        self.status_label.setText(
            f"已旋转「{box.get('class_name', '')}」→ {box['angle']:.1f}°"
            f"（Z 逆时针 5° · X 逆时针 1° · C 顺时针 1° · V 顺时针 5° · Ctrl+Z 撤销）")
        return True

    def _push_undo(self, snapshot=None):
        """在动作发生前调用：把旋转框列表快照压入撤销栈（最多 60 步）。"""
        self._undo.push(copy.deepcopy(self.boxes) if snapshot is None else snapshot)

    def undo(self):
        """Ctrl+Z：撤销上一次旋转框标注动作。"""
        snapshot = self._undo.pop()
        if snapshot is None:
            self.status_label.setText("没有可撤销的操作")
            return False
        self.boxes = copy.deepcopy(snapshot)
        self.selected_box_index = -1
        self.resize_handle = None
        self.moving_box = False
        self.drag_start_box = None
        self.drag_start_img = None
        self._drag_undo_state = None
        self.is_modified = (self.boxes != self._saved_boxes)
        self.refresh_candidates()
        self._sync_current_row()
        self.image_label.update()
        self.status_label.setText(f"已撤销上一步操作（Ctrl+Z，剩余 {len(self._undo)} 步）")
        return True

    def delete_selected_box(self):
        idx = self.selected_box_index
        if not (0 <= idx < len(self.boxes)):
            self.status_label.setText("先点选一个旋转框，再按 Delete 删除")
            return
        self._push_undo()               # 撤销点：删除之前
        del self.boxes[idx]
        self.selected_box_index = min(idx, len(self.boxes) - 1) if self.boxes else -1
        self.is_modified = True
        self.refresh_candidates()
        self._sync_current_row()
        self.image_label.update()
        self.status_label.setText(f"已删除旋转框，剩余 {len(self.boxes)} 个（Ctrl+Z 可撤销）")

    def clear_all_boxes(self):
        if not self.boxes:
            return
        if QMessageBox.question(self.parent, "确认", "确定清空当前图片所有旋转框？") \
                == QMessageBox.StandardButton.Yes:
            self._push_undo()           # 撤销点：清空之前
            self.boxes = []
            self.selected_box_index = -1
            self.is_modified = True
            self.refresh_candidates()
            self._sync_current_row()
            self.image_label.update()

    def _class_id_of(self, box):
        name = str(box.get('class_name', '')).strip()
        if name in self.classes:
            return self.classes.index(name)
        try:
            cid = int(box.get('class_id', -1))
        except (TypeError, ValueError):
            cid = -1
        return cid if cid >= 0 else 0

    def _change_box_class(self, index, new_name):
        new_name = str(new_name or '').strip()
        if not (0 <= index < len(self.boxes)) or not new_name:
            return False
        box = self.boxes[index]
        if box.get('class_name') == new_name:
            return False
        self._ensure_class(new_name)
        self._push_undo()               # 撤销点：改类别之前
        box['class_name'] = new_name
        box['class_id'] = self._class_id_of(box)
        self.is_modified = True
        self.refresh_candidates()
        self._sync_current_row()
        self.image_label.update()
        self.status_label.setText(f"已把第 {index + 1} 个旋转框的类别改为：{new_name}")
        return True

    def toggle_crosshair(self, checked):
        self.crosshair_on = bool(checked)
        if not self.crosshair_on:
            self.crosshair_screen = None
        self.image_label.update()
        set_section("rotated", {"crosshair": self.crosshair_on})

    # =====================================================================
    # 鼠标 / 键盘事件
    # =====================================================================

    def on_mouse_press(self, event):
        if self.qt_pixmap is None:
            return
        self.image_label.setFocus()
        button = event.button()
        pos = event.position()

        # 右键 / 中键拖动平移
        if button in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self.panning = True
            self.auto_fit = False
            self.last_mouse_pos = pos
            self.image_label.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if button != Qt.MouseButton.LeftButton:
            return

        if self.drawing:
            ix, iy = self._clamped_img_pos(pos)
            self.draw_start_img = (ix, iy)
            self.current_box = {'cx': ix, 'cy': iy, 'w': 0.0, 'h': 0.0, 'angle': 0.0}
            self.image_label.update()
            return

        # ---- 编辑模式：手柄缩放 -> 框内移动 -> 空白取消选中并平移 ----
        handle = self.hit_test_handle(pos.x(), pos.y())
        if handle:
            self.resize_handle = handle
            self.drag_start_img = self.screen_to_img_float(pos.x(), pos.y())
            self.drag_start_box = dict(self.boxes[self.selected_box_index])
            self._drag_undo_state = copy.deepcopy(self.boxes)
            return
        idx = self.hit_test_box(pos.x(), pos.y())
        if idx >= 0:
            self.selected_box_index = idx
            self.moving_box = True
            self.drag_start_img = self.screen_to_img_float(pos.x(), pos.y())
            self.drag_start_box = dict(self.boxes[idx])
            self._drag_undo_state = copy.deepcopy(self.boxes)
            self.image_label.update()
            return
        if self.selected_box_index != -1:
            self.selected_box_index = -1
            self.image_label.update()
        self.panning = True
        self.last_mouse_pos = pos
        self.image_label.setCursor(Qt.CursorShape.ClosedHandCursor)

    def on_mouse_double_click(self, event):
        if self.qt_pixmap is None or self.drawing:
            return
        idx = self.hit_test_box(event.position().x(), event.position().y())
        if idx < 0:
            self.status_label.setText("双击要落在旋转框上才能改类别")
            return
        self.selected_box_index = idx
        self.image_label.update()
        cur = self.boxes[idx].get('class_name', '')
        choices = list(self.classes)
        if cur and cur not in choices:
            choices.insert(0, cur)
        if not choices:
            self.status_label.setText("还没有类别，无法改类别")
            return
        name, ok = QInputDialog.getItem(
            self.parent, f"旋转框 #{idx + 1} 的类别", "改为：",
            choices, choices.index(cur) if cur in choices else 0, True)
        if ok and name:
            self._change_box_class(idx, name)
        event.accept()

    def on_mouse_move(self, event):
        if self.qt_pixmap is None:
            return
        pos = event.position()
        self.crosshair_screen = pos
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

        # 绘制：拖出初始轴对齐矩形（角度 0°）
        if self.drawing and self.draw_start_img is not None:
            ix, iy = self._clamped_img_pos(pos)
            sx, sy = self.draw_start_img
            x1, x2 = sorted((sx, ix))
            y1, y2 = sorted((sy, iy))
            self.current_box = {'cx': (x1 + x2) / 2.0, 'cy': (y1 + y2) / 2.0,
                                'w': x2 - x1, 'h': y2 - y1, 'angle': 0.0}
            self.image_label.update()
            return

        # 拖动整框移动
        if self.moving_box and 0 <= self.selected_box_index < len(self.boxes):
            ix, iy = self.screen_to_img_float(pos.x(), pos.y())
            sb = self.drag_start_box
            new_box = constrain_rotated_box(
                {'cx': sb['cx'] + (ix - self.drag_start_img[0]),
                 'cy': sb['cy'] + (iy - self.drag_start_img[1]),
                 'w': sb['w'], 'h': sb['h'], 'angle': sb['angle']},
                self.img_width, self.img_height)
            self.boxes[self.selected_box_index].update(new_box)
            self.image_label.update()
            return

        # 拖动 8 个手柄缩放（在框的局部坐标系里改边）
        if self.resize_handle and 0 <= self.selected_box_index < len(self.boxes):
            ix, iy = self.screen_to_img_float(pos.x(), pos.y())
            new_box = resize_rotated_box(self.drag_start_box, self.resize_handle,
                                         ix, iy, self.img_width, self.img_height)
            self.boxes[self.selected_box_index].update(new_box)
            self.image_label.update()
            return

        if not self.drawing and not self.moving_box and not self.resize_handle:
            # 悬停光标反馈
            handle = self.hit_test_handle(pos.x(), pos.y())
            if handle:
                cursor_map = {
                    'tl': Qt.CursorShape.SizeFDiagCursor, 'br': Qt.CursorShape.SizeFDiagCursor,
                    'tr': Qt.CursorShape.SizeBDiagCursor, 'bl': Qt.CursorShape.SizeBDiagCursor,
                    't': Qt.CursorShape.SizeVerCursor, 'b': Qt.CursorShape.SizeVerCursor,
                    'l': Qt.CursorShape.SizeHorCursor, 'r': Qt.CursorShape.SizeHorCursor,
                }
                self.image_label.setCursor(cursor_map[handle])
            elif self.hit_test_box(pos.x(), pos.y()) >= 0:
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
            self.image_label.setCursor(
                Qt.CursorShape.CrossCursor if self.drawing else Qt.CursorShape.ArrowCursor)
            return

        # 完成绘制：添加旋转框并自动选中，方便立刻 Z/X/C/V 旋转
        if self.drawing and self.draw_start_img is not None:
            ix, iy = self._clamped_img_pos(event.position())
            box = self._box_from_drag(self.draw_start_img, (ix, iy))
            self.draw_start_img = None
            self.current_box = None
            if box is None:
                self.status_label.setText("框太小已忽略（宽高需大于 2 像素）")
                self.image_label.update()
                return
            label = self.class_combo.currentText().strip()
            if not label:
                QMessageBox.warning(self.parent, "提示", "请先选择类别")
                self.image_label.update()
                return
            cid = self._ensure_class(label)
            self._push_undo()           # 撤销点：新增旋转框之前
            self.boxes.append({'class_id': cid, 'class_name': label, **box})
            self.is_modified = True
            self.selected_box_index = len(self.boxes) - 1
            # 画完一个框退出绘制模式并保持选中：可直接按 Z/X/C/V 旋转
            self.btn_draw_box.setChecked(False)
            self.enable_draw_box(False)
            self.refresh_candidates()
            self._sync_current_row()
            self.image_label.update()
            self.status_label.setText(
                f"已添加旋转框「{label}」（共 {len(self.boxes)} 个）· "
                f"Z/X/C/V 旋转，W 继续画下一个")
            return

        # 移动 / 缩放结束：确实改变了才记一步撤销
        if self.moving_box or self.resize_handle:
            changed = False
            if 0 <= self.selected_box_index < len(self.boxes) and self.drag_start_box:
                box = self.boxes[self.selected_box_index]
                sb = self.drag_start_box
                changed = any(abs(float(box[k]) - float(sb[k])) > 1e-6
                              for k in ('cx', 'cy', 'w', 'h', 'angle'))
            if changed:
                if self._drag_undo_state is not None:
                    self._push_undo(self._drag_undo_state)
                self.is_modified = True
            self._drag_undo_state = None
            self.moving_box = False
            self.resize_handle = None
            self.drag_start_box = None
            self.drag_start_img = None
            self.image_label.update()
            return

    def on_mouse_leave(self, event):
        if self.crosshair_screen is not None:
            self.crosshair_screen = None
            self.image_label.update()

    def on_key_press(self, event):
        key = event.key()
        mods = event.modifiers()
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        alt = bool(mods & Qt.KeyboardModifier.AltModifier)

        # Ctrl+S 保存 / Ctrl+Z 撤销
        if ctrl and key == Qt.Key.Key_S:
            self.save_annotation()
            event.accept()
            return
        if ctrl and key == Qt.Key.Key_Z:
            self.undo()
            event.accept()
            return

        text = event.text()
        if text and text.isdigit() and text != '0' and not ctrl and not alt:
            self.pick_candidate(int(text) - 1)
            event.accept()
            return
        if ctrl or alt:
            QLabel.keyPressEvent(self.image_label, event)
            return
        if key == Qt.Key.Key_R:
            self.adopt_selected_class()
            event.accept()
            return
        if key in (Qt.Key.Key_A, Qt.Key.Key_Left):
            self.go_prev_image()
            event.accept()
            return
        if key in (Qt.Key.Key_D, Qt.Key.Key_Right):
            self.go_next_image()
            event.accept()
            return
        if key == Qt.Key.Key_W:
            target = not self.btn_draw_box.isChecked()
            self.btn_draw_box.setChecked(target)
            self.enable_draw_box(target)
            event.accept()
            return
        # ---- 旋转快捷键 Z / X / C / V（绘制过程中不响应，先完成框再旋转）----
        if key in (Qt.Key.Key_Z, Qt.Key.Key_X, Qt.Key.Key_C, Qt.Key.Key_V):
            if self.drawing:
                event.accept()
                return
            if key == Qt.Key.Key_Z:
                self.rotate_selected(-ROTATE_LARGE)     # 逆时针 5°（大幅）
            elif key == Qt.Key.Key_X:
                self.rotate_selected(-ROTATE_SMALL)     # 逆时针 1°（小幅）
            elif key == Qt.Key.Key_C:
                # C 的双重语义：选中框时顺时针旋转 1°；未选中框时保持「十字线」开关
                if 0 <= self.selected_box_index < len(self.boxes):
                    self.rotate_selected(ROTATE_SMALL)
                else:
                    self.btn_crosshair.setChecked(not self.btn_crosshair.isChecked())
            else:  # V
                self.rotate_selected(ROTATE_LARGE)      # 顺时针 5°（大幅）
            event.accept()
            return
        if key == Qt.Key.Key_H:
            # 十字线开关（不与 C 的旋转语义冲突）
            self.btn_crosshair.setChecked(not self.btn_crosshair.isChecked())
            event.accept()
            return
        if key == Qt.Key.Key_Delete:
            self.delete_selected_box()
            event.accept()
            return
        if key == Qt.Key.Key_Escape:
            if self.drawing:
                self.btn_draw_box.setChecked(False)
                self.enable_draw_box(False)
            elif self.selected_box_index != -1:
                self.selected_box_index = -1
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

    def _draw_label(self, painter, x, baseline, text, col, fm):
        """类别名：纯类别色文字（无描边、无底色），与其它标注页保持一致。"""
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

            font = painter.font()
            font.setPointSize(10)
            font.setBold(True)
            painter.setFont(font)
            fm = painter.fontMetrics()

            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            for i, box in enumerate(self.boxes):
                corners = box_corners(box)
                screen_pts = [QPointF(*self.img_to_screen(x, y)) for x, y in corners]
                col = QColor(class_color(box.get('class_name', '')))
                is_selected = (i == self.selected_box_index)

                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(col, 2 if is_selected else 1))
                painter.drawPolygon(QPolygonF(screen_pts))

                # 朝向指示：从中心指向 p0-p1 边中点（区分旋转 180° 后的同一矩形）
                cx_s, cy_s = self.img_to_screen(box['cx'], box['cy'])
                top_mid = ((corners[0][0] + corners[1][0]) / 2.0,
                           (corners[0][1] + corners[1][1]) / 2.0)
                mx_s, my_s = self.img_to_screen(*top_mid)
                tick = QColor(col)
                tick.setAlpha(190)
                painter.setPen(QPen(tick, 1))
                painter.drawLine(QPointF(cx_s, cy_s), QPointF(mx_s, my_s))

                # 类别名放在最高角点上方（位置/字体与标注页一致）
                anchor = min(corners, key=lambda p: (p[1], p[0]))
                ax, ay = self.img_to_screen(anchor[0], anchor[1])
                baseline = ay - 3
                if baseline - fm.ascent() < 0:
                    baseline = ay + fm.ascent() + 2
                self._draw_label(painter, int(ax), int(baseline),
                                 box.get('class_name', ''), col, fm)

                # 选中框：8 个缩放手柄
                if is_selected:
                    half = self.handle_size // 2
                    painter.setPen(QPen(QColor(20, 24, 32), 1))
                    painter.setBrush(QColor(0, 229, 255))
                    for lx, ly in handle_local_points(box['w'], box['h']).values():
                        wx, wy = local_to_world(box, lx, ly)
                        hx, hy = self.img_to_screen(wx, wy)
                        painter.drawRect(int(round(hx - half)), int(round(hy - half)),
                                         self.handle_size, self.handle_size)

            # 正在拖出的新框预览（虚线，初始角度 0°）
            if self.drawing and self.current_box is not None \
                    and self.current_box['w'] > 0 and self.current_box['h'] > 0:
                col = QColor(class_color(self.class_combo.currentText().strip() or '?'))
                pen = QPen(col, 2, Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                corners = box_corners(self.current_box)
                screen_pts = [QPointF(*self.img_to_screen(x, y)) for x, y in corners]
                painter.drawPolygon(QPolygonF(screen_pts))

            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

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
    # 保存（X-AnyLabeling 旋转框 JSON）
    # =====================================================================

    def _resolve_save_path(self):
        img_path = Path(self.current_image_path)
        row = self.last_selected_row
        if 0 <= row < len(self.image_list_data) and self.image_list_data[row].get('label_path'):
            return Path(self.image_list_data[row]['label_path'])
        parts = img_path.parts
        if 'images' in parts:
            idx = len(parts) - 1 - parts[::-1].index('images')
            return Path(*parts[:idx], 'labels', *parts[idx + 1:]).with_suffix('.json')
        return img_path.with_suffix('.json')

    def save_annotation(self):
        """保存旋转框为 X-AnyLabeling 旋转框 JSON；成功返回 True，失败保留当前编辑状态。"""
        if not self.current_image_path:
            return False
        if self._label_load_error:
            QMessageBox.warning(self.parent, "无法保存",
                                "原标注未能完整加载，为保护文件已禁止覆盖保存。")
            return False
        save_path = self._resolve_save_path()
        try:
            write_obb_json(save_path, self.boxes, self.current_image_path,
                           self.img_width, self.img_height)
        except Exception as exc:
            QMessageBox.critical(self.parent, "错误", f"保存失败: {exc}")
            return False
        self.is_modified = False
        self._saved_boxes = copy.deepcopy(self.boxes)   # 撤销时据此判断是否与磁盘一致
        self.status_label.setText(f"已保存: {save_path.name}")
        row = self.last_selected_row
        if 0 <= row < len(self.image_list_data):
            self.image_list_data[row]['label_path'] = str(save_path)
            self.image_list_data[row]['label_error'] = None
            self._sync_current_row()
        return True
