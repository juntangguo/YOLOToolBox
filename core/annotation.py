import copy
import cv2
import numpy as np
import xml.etree.ElementTree as ET
import os
import tempfile
import math
from pathlib import Path
from PyQt6.QtWidgets import (QGroupBox, QFormLayout, QLineEdit, QPushButton, QVBoxLayout,
                             QHBoxLayout, QGridLayout, QComboBox, QTableWidget, QTableWidgetItem,
                             QHeaderView, QAbstractItemView, QLabel, QMessageBox, QWidget,
                             QFileDialog, QSizePolicy, QCompleter, QCheckBox, QInputDialog,
                             QScrollArea, QFrame, QApplication, QDoubleSpinBox)
from PyQt6.QtCore import Qt, QPointF, QRectF, QTimer
from PyQt6.QtGui import (QColor, QImage, QPixmap, QCursor, QPainter, QPen,
                         QPainterPath, QShortcut, QKeySequence)
from .utils import (cv_img_to_qt, imread_unicode, set_variant, draw_visible_pixmap,
                    AspectRatioFrame, DEFAULT_IMAGE_RATIO)
from . import theme
from .settings import get_section, set_section
from .dataset import (read_txt_objects, read_txt_annotations, read_xml_objects,
                      LabelFormatError, class_color)
from .history import UndoHistory
from .predict import DEFAULT_CONF, PredictionError, load_model, predict_boxes


# 浏览模式的状态栏提示（工具按钮与 Esc 取消绘制后共用）
STATUS_BROWSE = "浏览模式"

LEFT_COL_W = 350
FIT_CACHE_MAX_PIXELS = 8_000_000

# 类别名标签的画法（都是「类别本色」，区别只在怎么保证看得清）：
#   'plain' 纯文字，无描边（默认）—— 最干净；浅色照片/亮色类别上对比度会弱一些
#   'halo'  纯文字 + 类别色压暗的描边 —— 更清楚，但字看起来偏重
#   'pill'  半透明浅色圆角底 + 类别色文字 —— 最清楚，但文字后面有一层底
LABEL_STYLE = 'plain'


def _chip_qss(kind, active):
    """候选类别「小药丸」按钮的样式（浅色主题；active = 当前目标类别）

    用两列布局（见 refresh_candidates），单个药丸约 140px，12px 字号下
    6 个汉字 + 「×框数」放得下；再长的类名走 tooltip。
    """
    base = (f"QPushButton{{border-radius:11px;padding:1px 8px;"
            f"font-size:{theme.FS_SMALL}px;font-weight:normal;}}")
    if active:
        # 当前目标类别：实心主色，一眼看到现在画的是哪一类
        return (f"QPushButton{{background-color:{theme.ACCENT};color:{theme.TEXT_ON_ACCENT};"
                f"border:1px solid {theme.ACCENT};border-radius:11px;padding:1px 8px;"
                f"font-size:{theme.FS_SMALL}px;font-weight:600;}}")
    if kind == 'image':
        # 本图已框：主色描边，比「数据集常用」醒目
        return (f"QPushButton{{background-color:{theme.SURFACE};color:{theme.ACCENT};"
                f"border:1px solid {theme.ACCENT};border-radius:11px;padding:1px 8px;"
                f"font-size:{theme.FS_SMALL}px;font-weight:normal;}}"
                f"QPushButton:hover{{background-color:{theme.ACCENT_SOFT};}}")
    # 数据集常用：低调灰边，不跟本图候选抢注意力
    return (f"QPushButton{{background-color:{theme.SURFACE};color:{theme.TEXT_SUB};"
            f"border:1px solid {theme.BORDER_STRONG};border-radius:11px;padding:1px 8px;"
            f"font-size:{theme.FS_SMALL}px;font-weight:normal;}}"
            f"QPushButton:hover{{background-color:{theme.SURFACE_ALT};color:{theme.ACCENT};"
            f"border-color:{theme.ACCENT};}}")


def _atomic_write_text(path, text):
    """同目录写临时文件后替换，写入失败时保留原标注。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=f'.{path.name}.', suffix='.tmp', delete=False) as stream:
            temporary_path = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)



class AnnotationModule:
    def __init__(self, parent):
        self.parent = parent
        
        # --- 核心状态 ---
        self.drawing = False
        self.boxes = []
        self.current_image_path = None
        self.image_list_data = []
        self.classes = []
        self._loaded_dataset_dir = ""
        self._loaded_classes_file = ""
        self._label_load_error = None

        # --- 模型预测小模块 / 撤销（Ctrl+Z）---
        self.predict_model = None          # 已加载的 YOLO 模型（同一路径复用）
        self.predict_model_path = ""
        self._undo = UndoHistory()         # 动作前快照栈
        self._saved_boxes = []             # 最近一次读入/保存到磁盘的框（判断未保存）
        self._drag_undo_state = None       # 拖动开始前的框快照（松手有变化才入栈）

        # --- 标注格式开关 ---
        # 'xml' = VOC XML（像素坐标，name 写类别名）
        # 'txt' = YOLO TXT（归一化坐标，每行 class_id cx cy w h）
        self.annot_format = 'xml'
        
        # --- 优化1：缓存与未保存检测 ---
        self.current_cv_img = None  # OpenCV 原图缓存
        self.qt_pixmap = None       # Qt Pixmap 缓存 (用于绘图)
        self.is_modified = False    # 是否有未保存的修改
        self.last_selected_row = -1 # 用于取消切换时回滚
        
        # --- 优化3：缩放与平移参数 ---
        self.scale_factor = 1.0     # 当前缩放倍率
        self.offset = QPointF()    # 逻辑像素；物理像素对齐时可能为小数
        self.last_mouse_pos = QPointF()
        self.panning = False        # 是否正在平移
        self._actual_pixels = False
        self._view_dpr = None

        # 视图自适应：True 时控件尺寸一变（拖窗口 / 切到本 Tab 首次拿到真实尺寸）
        # 就重新按框大小适配；一旦用户手动缩放或平移就置 False，不再自动改视角。
        # 之前只在 load_image_data 里适配一次，而 Tab 在后台时 label 一直是默认
        # 640x480，切过来就会「图很小、框很大」。
        self.auto_fit = True

        # 绘图过程中的临时变量
        self.start_point = None     # 绘图起点 (图像坐标)
        self.current_box = None     # 正在绘制的框

        # --- 新增：框编辑状态（选中 / 移动 / 缩放） ---
        self.selected_box_index = -1  # 当前选中的框索引，-1 表示未选中
        self.resize_handle = None     # 正在拖拽的调整手柄 (tl/tr/bl/br/t/b/l/r)
        self.moving_box = False       # 是否正在移动选中的框
        self.drag_start_img = None    # 拖拽开始时的鼠标图像坐标 (float)
        self.drag_start_box = None    # 拖拽开始时的框快照
        self.handle_size = 8          # 调整手柄尺寸 (屏幕像素)

        # --- 十字辅助线（labelImg 风格，贯穿整幅图像的横竖辅助线） ---
        self.crosshair_on = True        # 是否显示十字辅助线
        self.crosshair_screen = None    # 当前鼠标屏幕坐标 (QPointF)，None = 不在图上
        # 预缩放位图缓存：鼠标每次移动都要重绘，避免每帧重采样 5472×3648 原图
        self._scaled_pix = None         # 缓存的缩放后 QPixmap
        self._scaled_key = None         # 缓存键 (缩放后宽, 高)
        self._scaled_src = None         # 缓存对应的原始 QPixmap 对象

        # --- 候选类别（快速选类，省去反复翻下拉框） ---
        self.image_class_counts = {}    # 本图各类别的框数 {类别名: 数量}
        self.dataset_class_counts = {}  # 全数据集各类别的实例数 {类别名: 数量}
        self._key_candidates = []       # 数字键 1~9 对应的类别名（本图候选优先）
        self._cand_sig = None           # 候选区「内容签名」，相同就不重建按钮（避免闪烁）
        self.auto_pick_class = True     # 打开图片时自动预选本图高频类别

    def init_ui(self, tab_annotate):
        layout = tab_annotate.layout()
        if not layout:
            layout = QHBoxLayout(tab_annotate)

        # --- 左侧控制面板 ---
        controls_layout = QVBoxLayout()
        controls_layout.setSpacing(10)
        controls_layout.setContentsMargins(0, 0, 4, 0)

        # 1. 数据集配置
        dataset_group = QGroupBox("数据集配置")
        dataset_form = QFormLayout()
        self.dataset_dir_edit = QLineEdit()
        self.dataset_dir_edit.setPlaceholderText("选择数据集目录")
        btn_dataset = QPushButton("浏览")
        btn_dataset.clicked.connect(self.select_dataset_dir)
        dataset_layout = QHBoxLayout()
        dataset_layout.addWidget(self.dataset_dir_edit)
        dataset_layout.addWidget(btn_dataset)

        self.classes_file_edit = QLineEdit()
        self.classes_file_edit.setPlaceholderText("选择类别文件(.txt/.yaml)")
        btn_classes = QPushButton("浏览")
        btn_classes.clicked.connect(self.select_classes_file)
        classes_layout = QHBoxLayout()
        classes_layout.addWidget(self.classes_file_edit)
        classes_layout.addWidget(btn_classes)

        self.btn_load_dataset = QPushButton("加载数据集")
        set_variant(self.btn_load_dataset, "primary")
        self.btn_load_dataset.clicked.connect(lambda _checked=False: self.load_dataset())

        # 标注格式开关：切换后按该格式重新扫描数据集，保存也写成对应格式
        self.format_combo = QComboBox()
        self.format_combo.addItems(["VOC XML", "YOLO TXT"])
        self.format_combo.setToolTip(
            "切换标注格式：\n"
            "· VOC XML —— name 写类别名，bndbox 用像素坐标\n"
            "· YOLO TXT —— 每行 class_id cx cy w h，归一化到 0~1\n"
            "切换后会按新格式重新扫描数据集；保存时写成对应格式的文件。"
        )
        self.format_combo.currentIndexChanged.connect(self.on_annot_format_changed)

        self.format_hint = QLabel("保存为同名 .xml")
        self.format_hint.setStyleSheet(f"color: {theme.TEXT_MUTE}; font-size: {theme.FS_MICRO}px;")

        dataset_form.addRow("数据集目录:", dataset_layout)
        dataset_form.addRow("类别文件:", classes_layout)
        dataset_form.addRow("标注格式:", self.format_combo)
        dataset_form.addRow("", self.format_hint)
        dataset_form.addRow(self.btn_load_dataset)
        dataset_group.setLayout(dataset_form)

        # 2. 图像列表
        img_list_group = QGroupBox("图像列表")
        img_list_layout = QVBoxLayout()
        self.image_list = QTableWidget()
        self.image_list.setColumnCount(3)
        self.image_list.setHorizontalHeaderLabels(["文件名", "已标注", "数量"])
        # 文件名列占满剩余宽度（显示全名），「已标注 / 数量」两列缩到内容宽度
        self.image_list.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.image_list.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.image_list.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.image_list.verticalHeader().setVisible(False)
        self.image_list.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.image_list.cellClicked.connect(self.on_image_list_clicked) # 修改事件绑定
        # 允许压到较矮：左栏新增了「候选类别」区，两个表格要能一起让出空间
        self.image_list.setMinimumHeight(70)
        img_list_layout.addWidget(self.image_list)
        img_list_group.setLayout(img_list_layout)

        # 2.5 候选类别：本图已框的类别 + 数据集里最常出现的类别，点一下/按数字键就选好
        #     （测报灯数据一张图常是同一种虫子重复出现，这样省掉反复翻类别下拉的时间）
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
            "勾选后：打开一张已有标注的图片时，「目标类别」自动切成该图里框数最多的那一类，\n"
            "按 W 拖框就能直接画，不用先选类别（可在「候选类别」里一键改）。\n"
            "关掉则完全手动：点候选按钮 / 数字键 1~9 / 下拉框选类别。"
        )
        self.chk_auto_pick.setChecked(self.auto_pick_class)
        # 不抢焦点：否则点完复选框后图像区的 W / A / D 快捷键会失效
        self.chk_auto_pick.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.chk_auto_pick.toggled.connect(self.on_auto_pick_toggled)

        # 标签行 + 右侧「自动预选」开关（省一行高度）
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

        # 2.8 模型预测小模块：加载模型 -> 预测当前图 -> 写入标签文件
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
        self.predict_conf.setToolTip("只保留置信度不低于该阈值的预测框")
        predict_row.addWidget(self.predict_conf, 1)

        self.btn_load_model = QPushButton("加载模型")
        self.btn_load_model.setToolTip(
            "选择并加载 YOLO 模型（.pt），加载后立即预测当前图片：\n"
            "· 预测框显示在图像上，并写入对应的标签文件（VOC XML / YOLO TXT）；\n"
            "· 同一模型再次点击会复用已加载模型，不会重复加载；\n"
            "· 与已有框同类别且高度重叠（IoU≥0.85）的结果会自动跳过。")
        self.btn_load_model.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(self.btn_load_model, "primary")
        self.btn_load_model.clicked.connect(self.load_predict_model)
        predict_row.addWidget(self.btn_load_model)
        predict_layout.addLayout(predict_row)
        predict_group.setLayout(predict_layout)

        # 3. 标注工具
        annotate_tools_group = QGroupBox("标注工具")
        annotate_tools_layout = QVBoxLayout()

        self.class_combo = QComboBox()
        self.class_combo.setEditable(True)
        self.class_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.class_combo.setMinimumContentsLength(8)
        self.class_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.class_combo.lineEdit().setPlaceholderText("输入虫名快速定位…")
        self.class_combo.lineEdit().setClearButtonEnabled(True)
        # 即时过滤补全：子串匹配 + 大小写不敏感 + 输入即弹出候选
        completer = QCompleter(self.class_combo.model(), self.class_combo)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.class_combo.setCompleter(completer)
        annotate_tools_layout.addWidget(QLabel("目标类别:"))
        annotate_tools_layout.addWidget(self.class_combo)

        tools_btn_layout = QHBoxLayout()
        tools_btn_layout.setSpacing(6)
        self.btn_draw_box = QPushButton("绘制框")
        self.btn_draw_box.setObjectName("annotation_draw")
        self.btn_draw_box.setToolTip("进入/退出绘制模式，快捷键：W\nA / D 切换上一张、下一张")
        self.btn_draw_box.setCheckable(True)   # 开关型：用默认带边框样式，选中态才明显
        self.btn_draw_box.clicked.connect(self.enable_draw_box)
        self.btn_delete_box = QPushButton("删除框")
        self.btn_delete_box.setToolTip("删除选中框（Delete）")
        set_variant(self.btn_delete_box, "danger")
        self.btn_delete_box.clicked.connect(self.delete_selected_box)
        self.btn_clear_all = QPushButton("清空框")
        self.btn_clear_all.setToolTip("清空当前图片的所有框")
        set_variant(self.btn_clear_all, "danger")
        self.btn_clear_all.clicked.connect(self.clear_all_boxes)
        tools_btn_layout.addWidget(self.btn_delete_box)
        tools_btn_layout.addWidget(self.btn_clear_all)
        annotate_tools_layout.addLayout(tools_btn_layout)

        self.btn_save_annot = QPushButton("保存标注")
        self.btn_save_annot.setObjectName("annotation_save")
        self.btn_save_annot.setToolTip("保存当前图片的标注（Ctrl+S）")
        set_variant(self.btn_save_annot, "primary")   # 标注过程中最高频的主操作
        self.btn_save_annot.setEnabled(False)
        self.btn_save_annot.clicked.connect(self.save_annotation)
        # 绑定快捷键
        self.btn_save_annot.setShortcut("Ctrl+S")
        
        # 十字辅助线开关（labelImg 风格，贯穿整幅图像，便于精准贴边）
        self.btn_crosshair = QPushButton("十字线")
        set_variant(self.btn_crosshair, "ghost")
        self.btn_crosshair.setCheckable(True)
        self.btn_crosshair.setChecked(True)
        self.btn_crosshair.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_crosshair.setToolTip(
            "开启后鼠标在图像上移动时显示贯穿整幅图像的十字辅助线（labelImg 风格），\n"
            "方便把框边精准对齐虫体边缘。快捷键：C"
        )
        self.btn_undo = QPushButton("撤销")
        self.btn_undo.setToolTip("撤销上一次标注动作，回到操作前状态（Ctrl+Z）")
        self.btn_undo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        set_variant(self.btn_undo, "ghost")
        self.btn_undo.clicked.connect(self.undo)
        tools_btn_layout.addWidget(self.btn_undo)

        self.btn_crosshair.toggled.connect(self.toggle_crosshair)
        tools_btn_layout.addWidget(self.btn_crosshair)

        annotate_tools_group.setLayout(annotate_tools_layout)

        # （原「4. 标注信息」表格已移除：左栏空间让给候选类别，改类别改为双击图上的框）
        controls_layout.addWidget(dataset_group)
        controls_layout.addWidget(img_list_group)
        controls_layout.addWidget(cand_group)
        controls_layout.addWidget(predict_group)
        controls_layout.addWidget(annotate_tools_group)

        # 左侧容器
        left_widget = self.parent.findChild(QWidget, "annotate_left_widget")
        if not left_widget:
            left_widget = QWidget()
            left_widget.setObjectName("annotate_left_widget")
            left_widget.setLayout(controls_layout)
            left_scroll = QScrollArea()
            left_scroll.setObjectName("annotate_left_scroll")
            left_scroll.setFrameShape(QFrame.Shape.NoFrame)
            left_scroll.setWidgetResizable(True)
            left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            left_scroll.setFixedWidth(LEFT_COL_W)
            left_scroll.setWidget(left_widget)
            layout.addWidget(left_scroll)
        else:
             # 如果重复初始化，清空旧布局重建
            left_layout = left_widget.layout()
            while left_layout.count() > 0:
                item = left_layout.takeAt(0)
                if item.widget(): item.widget().deleteLater()
            left_layout.addWidget(dataset_group)
            left_layout.addWidget(img_list_group)
            left_layout.addWidget(cand_group)
            left_layout.addWidget(predict_group)
            left_layout.addWidget(annotate_tools_group)

        # --- 右侧标注区域 ---
        annotate_layout = self.parent.findChild(QVBoxLayout, "annotate_display_layout")
        if not annotate_layout:
            annotate_layout = QVBoxLayout()
            annotate_layout.setObjectName("annotate_display_layout")

            # 图像显示 Label（画布保持深色视口：框线/十字线在它上面才够清楚）
            self.annotate_image_label = QLabel("请加载数据集")
            self.annotate_image_label.setObjectName("annotate_image_label")
            self.annotate_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.annotate_image_label.setStyleSheet(
                f"background-color: {theme.CANVAS};"
                f" border: 1px solid {theme.CANVAS_BORDER}; border-radius: {theme.R_CTRL}px;")
            
            # 开启鼠标追踪
            self.annotate_image_label.setMouseTracking(True)
            # 允许获取键盘焦点（支持 W 绘制 / A、D 翻页 / Delete 删除等快捷键）
            self.annotate_image_label.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            
            # 绑定事件 (使用 Monkey Patching 方式覆盖 Label 的事件)
            self.annotate_image_label.mousePressEvent = self.on_mouse_press
            self.annotate_image_label.mouseDoubleClickEvent = self.on_mouse_double_click
            self.annotate_image_label.mouseMoveEvent = self.on_mouse_move
            self.annotate_image_label.mouseReleaseEvent = self.on_mouse_release
            self.annotate_image_label.leaveEvent = self.on_mouse_leave
            self.annotate_image_label.wheelEvent = self.on_wheel_event
            self.annotate_image_label.keyPressEvent = self.on_key_press
            # 需要在 Label 上重绘时触发 (例如 Resize)
            self.annotate_image_label.paintEvent = self.on_paint_event 
            # 尺寸变化 / 首次显示时跟随自适应（切 Tab 后 label 才拿到真实尺寸）
            self.annotate_image_label.resizeEvent = self.on_label_resize
            self.annotate_image_label.showEvent = self.on_label_show

            # 设置图像标签的尺寸策略
            self.annotate_image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            # 用「比例框」包一层：框本身锁成图片的宽高比，图片正好铺满，
            # 不会再在两侧留出画布底色的空条（以前看起来就是黑边）。
            # 比例在载入图片时按 img_width/img_height 更新，默认 5472:3648。
            self.image_frame = AspectRatioFrame(self.annotate_image_label,
                                                ratio=DEFAULT_IMAGE_RATIO)
            annotate_layout.addWidget(self.image_frame, 1)

            # 状态栏（浅色药丸：主色字 + 极淡底，不抢图像区的注意力）
            status_layout = QHBoxLayout()
            status_layout.setObjectName("annotation_status_row")
            self.status_label = QLabel("就绪")
            self.status_label.setObjectName("annotate_status_label")
            self.status_label.setProperty("role", "status")
            self.status_label.setWordWrap(True)
            self.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self.status_label.setToolTip("W 绘制框，A / D 翻页，1～9 选择候选类别，R 沿用选中框类别。\n"
                                         "Ctrl+Z 撤销上一步，Ctrl+S 保存；滚轮缩放，右键拖动，双击框修改类别。")
            status_layout.addWidget(self.status_label, 1)
            status_layout.setContentsMargins(0, 0, 0, 0)  # 移除布局边距
            
            # 将状态栏添加到布局并设置靠下对齐
            annotate_layout.addLayout(status_layout)
            annotate_layout.setAlignment(status_layout, Qt.AlignmentFlag.AlignBottom)
            
            # 右侧显示区容器。
            annotate_layout.setContentsMargins(5, 5, 5, 5)
            annotate_widget = QWidget()
            annotate_widget.setObjectName("annotate_widget")
            annotate_widget.setLayout(annotate_layout)
            layout.addWidget(annotate_widget)
        else:
            # 查找并重置现有组件
            # 如果annotate_layout是嵌套在annotate_widget中的情况
            for i in range(layout.count()):
                item = layout.itemAt(i)
                if isinstance(item.widget(), QWidget) and item.widget().objectName() == "annotate_widget":
                    annotate_widget = item.widget()
                    inner_annotate_layout = annotate_widget.layout()
                    # 图像 label 现在包在 AspectRatioFrame 里，不再是 annotate_widget 的
                    # 直接子项 —— 按 objectName 递归找，比遍历直接子项可靠。
                    img = annotate_widget.findChild(QLabel, "annotate_image_label")
                    if img is not None:
                        self.annotate_image_label = img
                    frame = annotate_widget.findChild(AspectRatioFrame)
                    if frame is not None:
                        self.image_frame = frame
                    st = annotate_widget.findChild(QLabel, "annotate_status_label")
                    if st is not None:
                        self.status_label = st
                    break
            
            # 重新应用事件绑定
            if hasattr(self, 'annotate_image_label'):
                self.annotate_image_label.setMouseTracking(True)
                self.annotate_image_label.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                self.annotate_image_label.mousePressEvent = self.on_mouse_press
                self.annotate_image_label.mouseDoubleClickEvent = self.on_mouse_double_click
                self.annotate_image_label.mouseMoveEvent = self.on_mouse_move
                self.annotate_image_label.mouseReleaseEvent = self.on_mouse_release
                self.annotate_image_label.leaveEvent = self.on_mouse_leave
                self.annotate_image_label.wheelEvent = self.on_wheel_event
                self.annotate_image_label.keyPressEvent = self.on_key_press
                self.annotate_image_label.paintEvent = self.on_paint_event
                self.annotate_image_label.resizeEvent = self.on_label_resize
                self.annotate_image_label.showEvent = self.on_label_show

        previous_toolbar = self.parent.findChild(QWidget, "annotation_view_toolbar")
        if previous_toolbar is not None:
            annotate_layout.removeWidget(previous_toolbar)
            previous_toolbar.hide()
            previous_toolbar.deleteLater()
        annotate_layout.insertWidget(0, self._build_view_toolbar())
        status_layout = self.parent.findChild(QHBoxLayout, "annotation_status_row")
        for button in (self.btn_draw_box, self.btn_save_annot):
            previous_button = self.parent.findChild(QPushButton, button.objectName())
            if previous_button is not None:
                status_layout.removeWidget(previous_button)
                previous_button.hide()
                previous_button.deleteLater()
            status_layout.addWidget(button)
        self._update_img_count()

        # Ctrl+Z 撤销：绑定在图像区上（只有焦点在画布时才触发，不抢下拉框文本编辑的撤销）
        if not hasattr(self, '_undo_shortcut'):
            self._undo_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self.annotate_image_label)
            self._undo_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            self._undo_shortcut.activated.connect(self.undo)

        # 恢复上次的数据集目录 / 类别文件（延迟扫描，避免阻塞窗口首帧）
        self._restore_settings()
        # 首帧就把候选区的提示文案摆对（还没加载数据集时）
        self.refresh_candidates()

    def _build_view_toolbar(self):
        toolbar = QWidget()
        toolbar.setObjectName("annotation_view_toolbar")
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

        for button in (self.btn_prev_image, self.btn_next_image, self.btn_reset_view, self.btn_actual_pixels):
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

    # ================= 参数持久化 =================

    def _restore_settings(self):
        """从本地配置恢复上次的数据集目录、类别文件与标注格式"""
        s = get_section("annotation")

        # 标注格式（即使没有其它设置也要先把提示文案刷对）
        if (s.get("annot_format") or "xml").lower() == 'txt':
            self.annot_format = 'txt'
            self.format_combo.blockSignals(True)
            self.format_combo.setCurrentIndex(1)
            self.format_combo.blockSignals(False)
        self._update_format_hint()

        # 十字辅助线开关（默认开启）
        if hasattr(self, 'btn_crosshair'):
            self.crosshair_on = bool(s.get("crosshair", True))
            self.btn_crosshair.blockSignals(True)
            self.btn_crosshair.setChecked(self.crosshair_on)
            self.btn_crosshair.blockSignals(False)

        # 打开图片时是否预选本图高频类别（默认开）
        if hasattr(self, 'chk_auto_pick'):
            self.auto_pick_class = bool(s.get("auto_pick", True))
            self.chk_auto_pick.blockSignals(True)
            self.chk_auto_pick.setChecked(self.auto_pick_class)
            self.chk_auto_pick.blockSignals(False)

        # 预测模型路径与置信度（只恢复文本，不自动加载模型，避免拖慢启动）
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
            self.load_classes(cf)

        # 延迟到事件循环启动后再扫描数据集目录，避免拖慢启动
        if ds and Path(ds).is_dir():
            QTimer.singleShot(400, self._restore_dataset)

    def _restore_dataset(self):
        """启动后自动重载上次的数据集，并定位到上次编辑的那张图"""
        # 必须先取值：load_dataset() 会把 current_image_path 归零并回写配置
        last = get_section("annotation").get("last_image")
        try:
            if not self.load_dataset(select_first=False):
                return
        except Exception as e:
            print(f"[settings] 恢复数据集失败: {e}")
            return

        if not last:
            # 没有上次编辑记录时，也自动显示第一张（否则导入后图片区空白）
            if self.image_list_data:
                self.image_list.selectRow(0)
                self.load_image_data(0)
            return
        for i, data in enumerate(self.image_list_data):
            if data['path'] == last:
                self.image_list.selectRow(i)
                try:
                    self.load_image_data(i)
                except Exception as e:
                    print(f"[settings] 恢复上次图片失败: {e}")
                break

    def save_settings(self):
        """记住数据集目录 / 类别文件 / 标注格式 / 十字辅助线 / 上次编辑的图片"""
        try:
            set_section("annotation", {
                "dataset_dir": self.dataset_dir_edit.text(),
                "classes_file": self.classes_file_edit.text(),
                "annot_format": self.annot_format,
                "crosshair": self.crosshair_on,
                "auto_pick": self.auto_pick_class,
                "predict_model": self.predict_model_edit.text().strip(),
                "predict_conf": round(float(self.predict_conf.value()), 2),
                "last_image": self.current_image_path or "",
            })
        except Exception as e:
            print(f"[settings] 保存标注配置失败: {e}")

    # ================= 标注格式切换（XML / TXT） =================

    def _update_format_hint(self):
        """同步格式提示文案"""
        if not hasattr(self, 'format_hint'):
            return
        if self.annot_format == 'txt':
            self.format_hint.setText("保存为同名 .txt（需先加载类别文件）")
        else:
            self.format_hint.setText("保存为同名 .xml")

    def on_annot_format_changed(self, index):
        """切换 VOC XML / YOLO TXT 标注格式

        切换后按新格式重新扫描数据集：列表的「已标注 / 数量 / 种类」
        都会换成新格式的统计结果，保存也写成新格式的文件。
        """
        fmt = 'txt' if index == 1 else 'xml'
        if fmt == self.annot_format:
            return

        # 先处理当前格式下的未保存改动（选「是」会按旧格式保存）
        if not self.check_unsaved_changes():
            # 用户取消 -> 下拉框回滚到原格式
            self.format_combo.blockSignals(True)
            self.format_combo.setCurrentIndex(0 if self.annot_format == 'xml' else 1)
            self.format_combo.blockSignals(False)
            return

        previous_format = self.annot_format
        self.annot_format = fmt
        if self.dataset_dir_edit.text() or self._loaded_dataset_dir:
            if not self.dataset_dir_edit.text():
                self.dataset_dir_edit.setText(self._loaded_dataset_dir)
            if not self.load_dataset(check_unsaved=False):
                self.annot_format = previous_format
                self.format_combo.blockSignals(True)
                self.format_combo.setCurrentIndex(0 if previous_format == 'xml' else 1)
                self.format_combo.blockSignals(False)
                return
        else:
            name = "YOLO TXT" if fmt == 'txt' else "VOC XML"
            self.status_label.setText(f"已切换到 {name} 模式")
        self._update_format_hint()
        set_section("annotation", {"annot_format": fmt})

    # ================= 辅助逻辑 =================


    def select_dataset_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self.parent, "选择数据集目录")
        if not dir_path or not self.check_unsaved_changes():
            return False
        # 确认离开后才替换路径或类别表，保存始终使用旧类别映射。
        original = self._config_snapshot()
        self.dataset_dir_edit.setText(dir_path)
        dataset_path = Path(dir_path)
        try:
            yaml_files = sorted(list(dataset_path.rglob("*.yaml")) + list(dataset_path.rglob("*.yml")))
        except OSError as exc:
            self._restore_config_snapshot(original)
            QMessageBox.warning(self.parent, "无法加载", f"无法扫描数据集: {exc}")
            return False
        for yf in yaml_files:
            try:
                names = self._read_classes(yf)
            except (OSError, ValueError):
                continue
            self._apply_classes(names, str(yf))
            break
        if not self.load_dataset(check_unsaved=False):
            self._restore_config_snapshot(original)
            return False
        return True

    def select_classes_file(self):
        fname, _ = QFileDialog.getOpenFileName(self.parent, "选择类别文件", ".", "配置文件 (*.txt *.yaml *.yml)")
        if fname:
            return self.load_classes(fname)
        return False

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
        self.classes = names
        self._loaded_classes_file = str(file_path)
        self.classes_file_edit.setText(str(file_path))
        self.class_combo.clear()
        self.class_combo.addItems(self.classes)
        self.status_label.setText(f"已加载 {len(self.classes)} 个类别")

    def _config_snapshot(self):
        return (self.dataset_dir_edit.text(), self.classes[:], self._loaded_classes_file,
                self.classes_file_edit.text(), self.class_combo.currentIndex(), self.status_label.text())

    def _restore_config_snapshot(self, snapshot):
        dataset_dir, classes, loaded_file, file_text, index, status = snapshot
        self.dataset_dir_edit.setText(dataset_dir)
        self.classes = classes
        self._loaded_classes_file = loaded_file
        self.classes_file_edit.setText(file_text)
        self.class_combo.clear()
        self.class_combo.addItems(classes)
        self.class_combo.setCurrentIndex(index)
        self.status_label.setText(status)
        self._cand_sig = None
        self.refresh_candidates()

    def load_classes(self, file_path):
        try:
            names = self._read_classes(file_path)
        except Exception as e:
            QMessageBox.critical(self.parent, "错误", f"加载类别失败: {e}")
            self.classes_file_edit.setText(self._loaded_classes_file)
            return False
        if not self.check_unsaved_changes():
            self.classes_file_edit.setText(self._loaded_classes_file)
            return False
        original = self._config_snapshot()
        self._apply_classes(names, file_path)
        # 已经确认离开，内部重载不能再次提示；保存时使用的是更换前的类别表。
        if self.image_list_data:
            self.dataset_dir_edit.setText(self._loaded_dataset_dir)
            if not self.load_dataset(check_unsaved=False):
                self._restore_config_snapshot(original)
                return False
        return True

    def _resolve_class_name(self, raw):
        """归一化类别名：若为纯数字且类别表已加载且索引合法，自动回译为 self.classes[idx] 对应的中文名；
        否则返回原字符串。空字符串原样返回。"""
        s = (raw or '').strip()
        if s.isdigit() and self.classes and int(s) < len(self.classes):
            return self.classes[int(s)]
        return s

    def _ensure_class(self, name):
        """确保类别名存在于 self.classes 与类别下拉框中，返回其索引（不存在则自动追加）"""
        name = str(name).strip()
        if not name:
            return 0 if self.classes else -1
        if name in self.classes:
            return self.classes.index(name)
        self.classes.append(name)
        self.class_combo.blockSignals(True)
        self.class_combo.addItem(name)
        self.class_combo.blockSignals(False)
        return len(self.classes) - 1

    # ================= 候选类别（快速选类） =================

    def _count_boxes_by_class(self):
        """本图各类别的框数 {类别名: 数量}"""
        c = {}
        for b in self.boxes:
            name = str(b.get('class_name', '')).strip() or '未命名'
            c[name] = c.get(name, 0) + 1
        return c

    @staticmethod
    def _clear_grid(grid):
        """清空 QGridLayout 里的控件（重建候选按钮用）"""
        while grid.count():
            item = grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

    @staticmethod
    def _chip_text(name, cap):
        """按钮文字：过长类别名做省略（完整名字在 tooltip 里）"""
        return name if len(name) <= cap else name[:cap] + '…'

    def _make_chip(self, name, count, kind, active, number=None):
        """候选类别小按钮：点击 = 把该类别设为当前「目标类别」

        两列布局下每个药丸约 140px，6 个汉字 + 「×框数」放得下；
        更长的类名（如 DOTA 的长英文名）只显示名字，数量放 tooltip。
        """
        show_count = len(name) <= 6
        text = self._chip_text(name, 8)
        btn = QPushButton(f"{text} ×{count}" if show_count else text)
        tip = f"{name}\n" + ("本图已框" if kind == 'image' else "数据集共") + f" {count} 个框"
        if number:
            tip += f"\n快捷键：数字键 {number}"
        tip += "\n点击即设为「目标类别」"
        btn.setToolTip(tip)
        # 不抢焦点：点完按钮，图像区的 W / A / D / Delete 等快捷键仍然可用
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFixedHeight(23)
        btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        btn.setStyleSheet(_chip_qss(kind, active))
        btn.clicked.connect(lambda _=False, nm=name: self.set_active_class(nm))
        return btn

    def refresh_candidates(self):
        """重建候选类别区：本图已框（按框数降序）在前，数据集常用在后。

        按钮顺序同时就是数字键 1~9 的直选顺序 —— 同一只虫子反复出现时，
        按一下数字键就切好类别，不必再翻下拉框。
        """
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
            return                      # 内容没变，不重建（避免鼠标拖动框时按钮闪）
        self._cand_sig = sig

        self._clear_grid(self.cand_img_grid)
        self._clear_grid(self.cand_data_grid)
        # 数字键优先给「本图已框」；本图还没框时给「数据集常用」
        self._key_candidates = [n for n, _ in (img_items or data_items)]

        for i, (name, n) in enumerate(img_items):
            # 本图候选 2 列：给类名留够宽度（3 列时中文名会被硬截断，认不出来）
            self.cand_img_grid.addWidget(
                self._make_chip(name, n, 'image', name == active, i + 1), i // 2, i % 2)

        for i, (name, n) in enumerate(data_items):
            # 与「本图已框」同为 2 列，保证药丸宽度一致（宽度不够中文名会被截断）
            number = (i + 1) if not img_items else None
            self.cand_data_grid.addWidget(
                self._make_chip(name, n, 'common', name == active, number), i // 2, i % 2)

        if img_items:
            self.cand_img_label.setText(f"本图已框（数字键 1~{len(img_items)} 直选）")
        else:
            self.cand_img_label.setText("本图已框：还没有（画完会自动出现在这里）")
        if data_items:
            tail = f"（数字键直选）" if not img_items else ""
            self.cand_data_label.setText(f"数据集常用{tail}")
        else:
            self.cand_data_label.setText("数据集常用：先加载数据集")

    def set_active_class(self, name, note=None):
        """切换当前「目标类别」（候选按钮 / 数字键 / 沿用选中框 都走这里）"""
        name = str(name or '').strip()
        if not name:
            return
        if self.annot_format == 'txt' and name not in self.classes:
            # “类#7”只是未知 ID 的显示名，不能追加后把原 ID 7 重映射成 0。
            self.status_label.setText("请先加载包含该类别 ID 的类别文件")
            return
        idx = self._ensure_class(name)      # 不在类别表里就自动补进去
        if idx >= 0:
            self.class_combo.blockSignals(True)
            self.class_combo.setCurrentIndex(idx)
            self.class_combo.blockSignals(False)
        if note:
            self.status_label.setText(note)
        self._cand_sig = None               # 强制重建以刷新高亮
        self.refresh_candidates()
        self.annotate_image_label.setFocus()   # 焦点留在图像区，不影响快捷键

    def pick_candidate(self, i):
        """数字键 1~9：直选候选类别（本图已框优先）"""
        cands = self._key_candidates
        if not cands:
            self.status_label.setText("当前没有候选类别（先加载数据集或先画一个框）")
            return
        if i >= len(cands):
            self.status_label.setText(f"只列出了 {len(cands)} 个候选类别")
            return
        name = cands[i]
        src = "本图已框" if name in self.image_class_counts else "数据集常用"
        self.set_active_class(name, note=f"已选类别：{name}　（{src}候选 {i + 1}）")

    def adopt_selected_class(self):
        """R 键：把当前选中框的类别设为「目标类别」，继续画同种虫子不用再选"""
        idx = self.selected_box_index
        if idx < 0 or idx >= len(self.boxes):
            self.status_label.setText("R：先在图上点选一个框，再按 R 沿用它的类别")
            return
        name = self.boxes[idx].get('class_name', '')
        self.set_active_class(name, note=f"已沿用选中框的类别：{name}（按 W 继续画同类）")

    def on_auto_pick_toggled(self, checked):
        """「打开图片时预选本图高频类别」开关"""
        self.auto_pick_class = bool(checked)
        try:
            set_section("annotation", {"auto_pick": self.auto_pick_class})
        except Exception:
            pass

    def _auto_pick_class_for_image(self):
        """打开图片后，把目标类别预选成本图框数最多的那个类别。

        测报灯数据一张图常是同一种虫子重复出现，预选后「W + 拖框」可直接开画。
        返回 (类别名, 框数) 或 None。
        """
        if not self.auto_pick_class or not self.image_class_counts:
            return None
        top, n = max(sorted(self.image_class_counts.items()), key=lambda kv: kv[1])
        if top == self.class_combo.currentText().strip():
            return None
        self.set_active_class(top)
        return top, n

    @staticmethod
    def _label_path_for(img_path, fmt):
        """按指定格式定位已有标注文件：同目录同名 -> images/labels 兄弟目录。

        找不到返回 None（不回退到另一种格式，否则「格式开关」就没有意义了）。
        """
        suffix = '.xml' if fmt == 'xml' else '.txt'
        cand = img_path.with_suffix(suffix)
        if cand.is_file():
            return cand
        parts = img_path.parts
        if 'images' in parts:
            idx = len(parts) - 1 - parts[::-1].index('images')
            cand = Path(*parts[:idx], 'labels', *parts[idx + 1:]).with_suffix(suffix)
            if cand.is_file():
                return cand
        return None

    def _count_txt_labels(self, txt_path):
        """与预览共用检测 TXT 校验；无效文件不计入有效标注。"""
        names = set()
        counter = {}
        count = 0
        for cid, _cx, _cy, _bw, _bh in read_txt_annotations(txt_path):
            count += 1
            nm = self.classes[cid] if 0 <= cid < len(self.classes) else f"类#{cid}"
            names.add(nm)
            counter[nm] = counter.get(nm, 0) + 1
        return count, names, counter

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

        img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        try:
            img_files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in img_exts)
        except OSError as exc:
            QMessageBox.warning(self.parent, "无法加载", f"无法扫描数据集: {exc}")
            self.dataset_dir_edit.setText(self._loaded_dataset_dir)
            return False
        
        image_list_data = []
        dataset_counts = {}          # 全数据集各类别实例数（用于「数据集常用」候选）
        for img_path in img_files:
            # 按当前格式定位标注文件（同目录同名 -> images/labels 兄弟目录）
            label_path = self._label_path_for(img_path, self.annot_format)

            annot_count = 0
            has_annot = False
            label_types = set()
            label_error = None

            if label_path:
                try:
                    if self.annot_format == 'txt':
                        annot_count, label_types, cnt = self._count_txt_labels(label_path)
                        has_annot = annot_count > 0
                        for k, v in cnt.items():
                            dataset_counts[k] = dataset_counts.get(k, 0) + v
                    else:
                        objects = read_xml_objects(label_path, self.classes or None)
                        has_annot = True
                        annot_count = len(objects)
                        for obj in objects:
                            nm = obj['name']
                            label_types.add(nm)
                            dataset_counts[nm] = dataset_counts.get(nm, 0) + 1
                except LabelFormatError as exc:
                    label_error = str(exc)
            
            image_list_data.append({
                'path': str(img_path),
                'name': img_path.name,
                'has_annotation': has_annot,
                'annot_count': annot_count,
                'label_types': list(label_types),
                'label_path': str(label_path) if label_path else None,
                'label_error': label_error,
            })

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
        self.dataset_class_counts = dataset_counts
        self.image_class_counts = {}
        self._cand_sig = None
        self.refresh_candidates()
        self.annotate_image_label.update() # 触发重绘
        self.annotate_image_label.setFocus()
        self._update_dataset_status()
        self._update_img_count()
        self.save_settings()  # 记住当前数据集

        # 载入数据集后自动显示第一张图，避免「导入后图片区空白、必须手动点列表」。
        # select_first=False 的场景（启动恢复 _restore_dataset）由调用方自行定位到 last_image。
        if select_first and self.image_list_data:
            self.image_list.selectRow(0)
            self.load_image_data(0)
        return True

    def _update_dataset_status(self):
        """状态栏显示当前格式下的扫描结果（一张都没找到时给出明确提示，避免误以为数据丢了）"""
        total = len(self.image_list_data)
        found = sum(1 for d in self.image_list_data if d['has_annotation'])
        fmt_name = "YOLO TXT" if self.annot_format == 'txt' else "VOC XML"
        if total and found == 0:
            self.status_label.setText(
                f"{fmt_name} 模式：{total} 张图均未找到 .{self.annot_format} 标注"
            )
        else:
            self.status_label.setText(
                f"{fmt_name} 模式：共 {total} 张图，{found} 张有标注"
            )

    def _update_img_count(self):
        """刷新「当前第几张 / 共多少张」，例如 12 / 2928（当前张数用主色突出）"""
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

    def update_image_list_ui(self):
        """填充图像列表。

        性能关键：列 1/2 是 ResizeToContents，每 setItem 一个都会让表头对**全部行**
        重算列宽（O(n²)，2928 张实测 76s）。所以填充期间先切到 Interactive 并暂停刷新，
        填完用 resizeColumnsToContents() 一次性算宽，再恢复模式。
        """
        tbl = self.image_list
        tbl.setUpdatesEnabled(False)
        tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        try:
            tbl.setRowCount(len(self.image_list_data))
            for i, data in enumerate(self.image_list_data):
                name_item = QTableWidgetItem(data['name'])
                # 「种类」不再单占一列（列太窄会挤成看不清的竖排），改挂到行提示里
                types = "、".join(data['label_types']) if data['label_types'] else "无"
                name_item.setToolTip(f"{data['name']}\n标注类别：{types}")
                tbl.setItem(i, 0, name_item)
                item_status = QTableWidgetItem("无效" if data.get('label_error') else
                                              "是" if data['has_annotation'] else "否")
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

    # ================= 优化2：切换图片与未保存检测 =================

    def check_unsaved_changes(self):
        """检查是否有未保存的修改"""
        if self.is_modified:
            reply = QMessageBox.question(
                self.parent, "未保存的更改", 
                "当前图片有未保存的标注，是否保存？\n(选择'否'将丢弃更改，'取消'将留在当前图片)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel
            )
            if reply == QMessageBox.StandardButton.Yes:
                return self.save_annotation()
            elif reply == QMessageBox.StandardButton.No:
                return True # 允许切换，不保存
            else:
                return False # 取消切换
        return True

    def on_image_list_clicked(self, row, column):
        # 如果点击的是当前行，不做处理
        if row == self.last_selected_row:
            return

        # 检查未保存
        if not self.check_unsaved_changes():
            # 恢复选中状态到上一行
            if self.last_selected_row != -1:
                self.image_list.selectRow(self.last_selected_row)
            else:
                self.image_list.clearSelection()
            return

        self.load_image_data(row)

    def _load_xml_boxes(self, label_path):
        """读取 VOC XML -> self.boxes（像素坐标）"""
        # 完整解析成功后再接收结果，避免坏对象后面的标注被静默丢掉。
        objects = read_xml_objects(label_path, self.classes or None)
        for obj in objects:
            name = obj['name']
            self.boxes.append({
                'class_id': self._ensure_class(name), 'class_name': name,
                'x1': obj['x1'], 'y1': obj['y1'], 'x2': obj['x2'], 'y2': obj['y2'],
            })

    def _load_txt_boxes(self, label_path):
        """读取 YOLO TXT -> self.boxes（归一化坐标转像素）

        类别名优先用已加载的类别表回译（class_id 即行号）；类别表未加载时保留
        原始 class_id 并显示为「类#id」，保存时仍能写回正确的数字索引。
        """
        objs = read_txt_objects(
            Path(label_path), self.img_width, self.img_height,
            self.classes if self.classes else None
        )
        for o in objs:
            cid = o.get('cls_id', -1)
            try:
                cid = int(cid)
            except (TypeError, ValueError):
                cid = -1
            if 0 <= cid < len(self.classes):
                name = self.classes[cid]
            elif cid >= 0:
                name = f"类#{cid}"
            else:
                name = self.classes[0] if self.classes else "目标"
                cid = 0
            self.boxes.append({
                'class_id': cid, 'class_name': name,
                'x1': o['x1'], 'y1': o['y1'], 'x2': o['x2'], 'y2': o['y2']
            })

    def load_image_data(self, row):
        if not 0 <= row < len(self.image_list_data):
            return False
        data = self.image_list_data[row]
        # 优化1：只读取一次硬盘（imread_unicode 兼容中文路径）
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
        # 让显示框跟着这张图的宽高比走（否则框比图宽就会在两侧留出空条）
        if getattr(self, 'image_frame', None) is not None and self.img_height > 0:
            self.image_frame.set_ratio(self.img_width / self.img_height)
        
        self.boxes = []
        self.cancel_drawing()
        self.current_box = None
        self.is_modified = False
        self._label_load_error = None
        # 重置框编辑状态
        self.selected_box_index = -1
        self.resize_handle = None
        self.moving_box = False
        
        # 解析标注（按当前格式：VOC XML 或 YOLO TXT）
        if data['label_path']:
            try:
                if self.annot_format == 'txt':
                    self._load_txt_boxes(data['label_path'])
                else:
                    self._load_xml_boxes(data['label_path'])
            except LabelFormatError as exc:
                self.boxes = []
                self._label_load_error = str(exc)
                QMessageBox.warning(self.parent, "标注无法编辑",
                                    f"{exc}\n为保护原文件，已禁止保存。请修正标注后重新加载。")

        self._undo.clear()                       # 换图后撤销历史只属于上一张图
        self._saved_boxes = copy.deepcopy(self.boxes)
        self._drag_undo_state = None
        self.refresh_candidates()   # 框集合变了 -> 本图候选类别跟着刷新
        self.btn_save_annot.setEnabled(not self._label_load_error)

        # 本图已有标注 -> 预选该图框数最多的类别，按 W 拖框就能直接画
        picked = self._auto_pick_class_for_image()
        note = f"正在标注: {data['name']}"
        if self._label_load_error:
            note = f"标注无效，已禁止保存：{self._label_load_error}"
        if picked:
            note += f"　·　已预选「{picked[0]}」(本图 {picked[1]} 个框)"
        self.status_label.setText(note)

        # 初始视图复位
        self.reset_view_fit()
        self._update_img_count()   # 右上角「当前第几张 / 共多少张」
        self.annotate_image_label.setFocus()
        self.save_settings()  # 记住当前编辑的图片
        return True

    # ================= 优化3：视图变换与渲染 (QPainter) =================

    def reset_view_fit(self):
        """重置视图以适应窗口（并回到「自适应」状态）"""
        self.auto_fit = True
        self._actual_pixels = False
        if self.qt_pixmap is None: return

        label_w = self.annotate_image_label.width()
        label_h = self.annotate_image_label.height()
        if label_w == 0 or label_h == 0: return # 防止除零

        # 留 2px 内边距（label 自身有 2px 描边），其余尽量铺满图像框
        avail_w = max(1, label_w - 4)
        avail_h = max(1, label_h - 4)
        scale_w = avail_w / self.img_width
        scale_h = avail_h / self.img_height
        self.scale_factor = max(1e-6, min(scale_w, scale_h))

        # 居中偏移
        new_w = self.img_width * self.scale_factor
        new_h = self.img_height * self.scale_factor
        self.offset = QPointF((label_w - new_w) / 2, (label_h - new_h) / 2)
        self._align_device_origin(self.annotate_image_label.devicePixelRatioF())
        self._update_zoom_controls()

        self.annotate_image_label.update() # 触发 PaintEvent

    def show_actual_pixels(self):
        """以当前视图中心为锚点，让一个原图像素占一个屏幕物理像素。"""
        if self.qt_pixmap is None:
            return
        self.auto_fit = False
        self._actual_pixels = True
        dpr = self.annotate_image_label.devicePixelRatioF()
        self._zoom_at(1 / dpr, QRectF(self.annotate_image_label.rect()).center())
        self._align_device_origin(dpr)
        self._update_zoom_controls()
        self.annotate_image_label.update()

    def _zoom_at(self, scale, anchor):
        self.offset = anchor - (anchor - self.offset) * (scale / self.scale_factor)
        self.scale_factor = scale

    def _align_device_origin(self, dpr):
        """对齐物理像素网格，避免高 DPI 下亚像素位移再次插值。"""
        self.offset = QPointF(round(self.offset.x() * dpr) / dpr,
                              round(self.offset.y() * dpr) / dpr)

    def _update_zoom_controls(self):
        if not hasattr(self, 'zoom_label'):
            return
        available = self.qt_pixmap is not None
        self.btn_draw_box.setEnabled(available and not self._label_load_error)
        self.btn_reset_view.setEnabled(available)
        self.btn_actual_pixels.setEnabled(available)
        self.btn_reset_view.setChecked(available and self.auto_fit)
        self.btn_actual_pixels.setChecked(available and self._actual_pixels)
        if available:
            percent = 100 * self.scale_factor * self.annotate_image_label.devicePixelRatioF()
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
            self._zoom_at(1 / dpr, QRectF(self.annotate_image_label.rect()).center())
        if self._actual_pixels or self.auto_fit:
            self._align_device_origin(dpr)
        self._update_zoom_controls()

    def refit_view_if_auto(self):
        """仍处于自适应状态时，按当前控件尺寸重新适配。

        用于「切回标注页」这类场景：后台 Tab 的 label 从未被真正布局过
        （尺寸停在默认的 640x480），必须在拿到真实尺寸后补一次适配。
        """
        if self.auto_fit and self.qt_pixmap is not None:
            self.reset_view_fit()

    def on_label_resize(self, event):
        """图像框尺寸变化 -> 自适应状态下跟随重新适配"""
        QLabel.resizeEvent(self.annotate_image_label, event)
        if self.auto_fit or self.qt_pixmap is None:
            self.refit_view_if_auto()
            return
        # 用户手动缩放/平移过（auto_fit=False）：倍率和视角要保留，但 offset 是
        # 按旧尺寸算的，框一变图像就会被画到框外（表现成「只显示一半」）。
        # 把视图平移尺寸差的一半，让图像中心跟着框中心走。
        old = event.oldSize()
        if old.width() > 0 and old.height() > 0:
            dx = (self.annotate_image_label.width() - old.width()) / 2
            dy = (self.annotate_image_label.height() - old.height()) / 2
            if dx or dy:
                self.offset += QPointF(dx, dy)
                if self._actual_pixels:
                    self._align_device_origin(self.annotate_image_label.devicePixelRatioF())
                self.annotate_image_label.update()

    def on_label_show(self, event):
        """页面首次显示 -> 延迟一拍补适配（此刻布局刚生效，尺寸才是真的）"""
        QLabel.showEvent(self.annotate_image_label, event)
        QTimer.singleShot(0, self.refit_view_if_auto)

    def img_to_screen(self, x, y):
        """图像坐标 -> 屏幕坐标"""
        sx = x * self.scale_factor + self.offset.x()
        sy = y * self.scale_factor + self.offset.y()
        return sx, sy

    def screen_to_img(self, sx, sy):
        """屏幕坐标 -> 图像坐标"""
        ix, iy = self.screen_to_img_float(sx, sy)
        # 分数 DPI 下先消除整数边界的浮点尾差，再按原规则截断。
        return int(round(ix, 9)), int(round(iy, 9))

    def screen_to_img_float(self, sx, sy):
        """屏幕坐标 -> 图像坐标（保留浮点精度，用于框的移动/缩放）"""
        ix = (sx - self.offset.x()) / self.scale_factor
        iy = (sy - self.offset.y()) / self.scale_factor
        return ix, iy

    # ================= 新增：框编辑（选中/移动/缩放） =================

    def hit_test_box(self, sx, sy):
        """判断屏幕坐标命中的框索引，未命中返回 -1（优先选中更小的框）"""
        ix, iy = self.screen_to_img_float(sx, sy)
        tol = 6.0 / self.scale_factor  # 6px 屏幕容差转图像坐标
        best = -1
        best_area = None
        for i, box in enumerate(self.boxes):
            x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
            if x1 - tol <= ix <= x2 + tol and y1 - tol <= iy <= y2 + tol:
                area = (x2 - x1) * (y2 - y1)
                if best == -1 or area < best_area:
                    best = i
                    best_area = area
        return best

    def hit_test_handle(self, sx, sy):
        """判断屏幕坐标命中的调整手柄，未命中返回 None"""
        if self.selected_box_index < 0 or self.selected_box_index >= len(self.boxes):
            return None
        box = self.boxes[self.selected_box_index]
        h = self.handle_size / 2
        handles = {
            'tl': (box['x1'], box['y1']),
            'tr': (box['x2'], box['y1']),
            'bl': (box['x1'], box['y2']),
            'br': (box['x2'], box['y2']),
            't':  ((box['x1'] + box['x2']) / 2, box['y1']),
            'b':  ((box['x1'] + box['x2']) / 2, box['y2']),
            'l':  (box['x1'], (box['y1'] + box['y2']) / 2),
            'r':  (box['x2'], (box['y1'] + box['y2']) / 2),
        }
        for name, (ix, iy) in handles.items():
            hx, hy = self.img_to_screen(ix, iy)
            if abs(sx - hx) <= h and abs(sy - hy) <= h:
                return name
        return None

    def _apply_resize(self, handle, ix, iy):
        """根据手柄与鼠标图像坐标调整选中框（限制在图像内，保证最小尺寸）"""
        sb = self.drag_start_box
        if not sb:
            return
        x1, y1, x2, y2 = sb['x1'], sb['y1'], sb['x2'], sb['y2']
        ix = max(0, min(ix, self.img_width))
        iy = max(0, min(iy, self.img_height))
        min_size = 2
        if 'l' in handle:
            x1 = min(ix, x2 - min_size)
        if 'r' in handle:
            x2 = max(ix, x1 + min_size)
        if 't' in handle:
            y1 = min(iy, y2 - min_size)
        if 'b' in handle:
            y2 = max(iy, y1 + min_size)
        box = self.boxes[self.selected_box_index]
        box['x1'], box['y1'], box['x2'], box['y2'] = int(x1), int(y1), int(x2), int(y2)

    def draw_handles(self, painter, box):
        """绘制选中框的 8 个调整手柄 + 中心点"""
        hs = self.handle_size
        h = hs // 2
        xs = [box['x1'], (box['x1'] + box['x2']) / 2, box['x2']]
        ys = [box['y1'], (box['y1'] + box['y2']) / 2, box['y2']]
        painter.setBrush(QColor(0, 229, 255))
        painter.setPen(QPen(QColor(0, 0, 0), 1))
        for ix in xs:
            for iy in ys:
                hx, hy = self.img_to_screen(ix, iy)
                painter.drawRect(int(hx - h), int(hy - h), hs, hs)

    def _draw_label(self, painter, x, baseline, text, col, fm):
        """画类别名（x = 左端，baseline = 基线）。

        三种画法见 ``LABEL_STYLE``：默认 'halo' —— **没有底色**，靠一圈深色描边
        把类别色的字从背景里"抠"出来，所以浅色照片、亮色类别上同样清楚。
        """
        if not text:
            return
        style = LABEL_STYLE
        if style == 'pill':
            tw = fm.horizontalAdvance(text)
            bg = QColor(theme.SURFACE)
            bg.setAlpha(205)
            rect = QRectF(x - 3, baseline - fm.ascent() - 2,
                          tw + 8, fm.height() + 2)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(bg)
            painter.drawRoundedRect(rect, 3, 3)
            painter.setPen(col)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawText(x, baseline, text)
            return

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        path = QPainterPath()
        path.addText(QPointF(x, baseline), painter.font(), text)
        if style == 'plain':
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(col)
        else:      # 'halo'
            # 描边用「类别色压暗」而不是纯黑：既撑起对比度，又保住颜色辨识
            #（纯黑描边在 1:1 下会把字芯的类别色吃掉，看着就是黑字）
            halo = col.darker(260)
            halo.setAlpha(235)
            painter.setPen(QPen(halo, 2.2))
            painter.setBrush(col)
        painter.drawPath(path)          # 一次调用同时描边 + 填充
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

    def on_paint_event(self, event):
        """核心渲染函数：替代原来的 redraw_image"""
        painter = QPainter(self.annotate_image_label)
        # 平滑缩放：缩小抗锯齿、放大双线性插值，消除 drawPixmap 默认最近邻采样导致的锯齿/马赛克
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)  # 框线保持锐利
        
        # 1. 绘制背景（画布底色统一取自 theme.CANVAS，别再写死深色）
        painter.fillRect(self.annotate_image_label.rect(), QColor(theme.CANVAS))
        
        if self.qt_pixmap is None:
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(self.annotate_image_label.rect(), Qt.AlignmentFlag.AlignCenter, "请加载数据集")
            return

        # 2. 适应窗口时缓存按物理像素缩放的整图；手动放大时只绘制可见原图区域。
        dpr = self.annotate_image_label.devicePixelRatioF()
        self._sync_view_dpr(dpr)
        target_rect = QRectF(
            self.offset.x(), self.offset.y(),
            self.img_width * self.scale_factor,
            self.img_height * self.scale_factor
        )
        fit_pixmap = self._fit_pixmap(dpr) if self.auto_fit else None
        if fit_pixmap is None:
            draw_visible_pixmap(painter, self.qt_pixmap, target_rect, QRectF(self.annotate_image_label.rect()))
        else:
            painter.drawPixmap(self.offset, fit_pixmap)

        # 3. 绘制已有的框
        #    · 颜色按类别区分（与「数据集管理」页共用 class_color，同一类在两页同色）
        #    · 框线细（普通 1px，选中 2px）
        #    · 标签是**纯文字**，不画底色
        painter.setBrush(Qt.BrushStyle.NoBrush)
        
        font = painter.font()
        font.setPointSize(10)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()

        for i, box in enumerate(self.boxes):
            # 转换坐标
            x1, y1 = self.img_to_screen(box['x1'], box['y1'])
            x2, y2 = self.img_to_screen(box['x2'], box['y2'])
            w, h = x2 - x1, y2 - y1

            col = QColor(class_color(box.get('class_name', '')))
            is_selected = (i == self.selected_box_index)
            # 每个框都重置为无填充，防止手柄等绘制状态污染后面的框
            painter.setBrush(Qt.BrushStyle.NoBrush)
            # 选中框仅加粗一档，颜色仍保持类别色（选中另由八个手柄标示）
            painter.setPen(QPen(col, 2 if is_selected else 1))
            painter.drawRect(QRectF(x1, y1, w, h))

            # 类别名：颜色与框一致；'halo' 模式下加一圈深色描边（仍然是纯文字，没有底色），
            # 这样在浅色照片、亮色类别上也能看清
            label_text = box.get('class_name', '')
            baseline = y1 - 3
            if baseline - fm.ascent() < 0:
                baseline = y1 + fm.ascent() + 2
            self._draw_label(painter, int(x1), int(baseline), label_text, col, fm)

        # 选中框的手柄统一在最后绘制（避免污染其它框的填充状态）
        if 0 <= self.selected_box_index < len(self.boxes):
            self.draw_handles(painter, self.boxes[self.selected_box_index])

        # 4. 绘制当前正在画的框（用当前目标类别的颜色，拖的时候就预览出最终配色）
        if self.current_box:
            cur_col = QColor(class_color(self.class_combo.currentText().strip()))
            pen_curr = QPen(cur_col, 2)
            # 虚线效果
            pen_curr.setStyle(Qt.PenStyle.DashLine) 
            painter.setPen(pen_curr)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            
            x1, y1 = self.img_to_screen(self.current_box['x1'], self.current_box['y1'])
            x2, y2 = self.img_to_screen(self.current_box['x2'], self.current_box['y2'])
            painter.drawRect(QRectF(x1, y1, x2 - x1, y2 - y1))

        # 5. 十字辅助线（画在最上层，贯穿整幅可见图像）
        if self.crosshair_on and self.crosshair_screen is not None:
            self._paint_crosshair(painter, target_rect)

    def _fit_pixmap(self, dpr):
        """只缓存适应窗口的结果，按屏幕物理像素一次缩放。"""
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

    def _paint_crosshair(self, painter, img_rect):
        """绘制贯穿整幅图像的横竖辅助线（labelImg 风格）"""
        pt = self.crosshair_screen
        if pt is None:
            return
        # 只在图像实际覆盖的区域内画（letterbox 留白处不画，避免误导）
        visible = img_rect.intersected(QRectF(self.annotate_image_label.rect()))
        if visible.isEmpty() or not visible.contains(pt):
            return
        sp = pt.toPoint()
        x, y = sp.x() + 0.5, sp.y() + 0.5  # +0.5 让 1px 线落在像素列/行正中，锐利不虚
        painter.save()
        pen = QPen(QColor(0, 229, 255, 190), 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        # 水平线：贯穿图像宽度；垂直线：贯穿图像高度
        painter.drawLine(QPointF(visible.left(), y), QPointF(visible.right(), y))
        painter.drawLine(QPointF(x, visible.top()), QPointF(x, visible.bottom()))
        painter.restore()

    # ================= 撤销（Ctrl+Z） =================

    def _snapshot_boxes(self):
        return copy.deepcopy(self.boxes)

    def _push_undo(self, snapshot=None):
        """在动作发生前调用：把当前框快照压入撤销栈（最多 60 步）。"""
        self._undo.push(copy.deepcopy(self.boxes) if snapshot is None else snapshot)

    def _sync_current_row(self):
        """把当前图片的框数 / 已标注状态 / 类别集合写回左侧列表行。"""
        row = self.last_selected_row
        if not (0 <= row < len(self.image_list_data)):
            return
        data = self.image_list_data[row]
        data['annot_count'] = len(self.boxes)
        data['has_annotation'] = len(self.boxes) > 0
        data['label_types'] = sorted({str(b.get('class_name', '')) for b in self.boxes
                                      if b.get('class_name')})
        item = self.image_list.item(row, 0)
        if item is not None:
            types = "、".join(data['label_types']) if data['label_types'] else "无"
            item.setToolTip(f"{data['name']}\n标注类别：{types}")
        self.update_image_list_ui_item(row)

    def undo(self):
        """Ctrl+Z：撤销上一次动作，恢复到动作前的框集合与修改状态。"""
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
        # 与磁盘最近一次读入/保存的框比较，撤销回已保存状态时不再误报未保存
        self.is_modified = (self.boxes != self._saved_boxes)
        self.refresh_candidates()
        self._sync_current_row()
        self.annotate_image_label.update()
        self.status_label.setText(f"已撤销上一步操作（Ctrl+Z，剩余 {len(self._undo)} 步）")
        return True

    # ================= 模型预测（加载模型 -> 预测 -> 写入标签） =================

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
            fname, _ = QFileDialog.getOpenFileName(self.parent, "选择预测模型", start,
                                                   "YOLO 模型 (*.pt)")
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
        """对当前图片推理一次：预测框并入当前标注并直接写入标签文件。"""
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
            predictions = predict_boxes(self.predict_model, self.current_cv_img, conf=conf)
        except PredictionError as exc:
            QMessageBox.warning(self.parent, "模型预测失败", str(exc))
            self.status_label.setText(f"模型预测失败：{exc}")
            return False
        finally:
            QApplication.restoreOverrideCursor()

        added = self.apply_predictions(predictions)
        if not added:
            self.status_label.setText(
                f"模型预测：没有新增框（与已有框重叠，或置信度阈值 {conf:.2f} 过高）")
            return True
        saved_name = Path(self.current_image_path).name
        if self.save_annotation():
            row = self.last_selected_row
            if 0 <= row < len(self.image_list_data) and self.image_list_data[row].get('label_path'):
                saved_name = Path(self.image_list_data[row]['label_path']).name
            self.status_label.setText(
                f"模型预测：新增 {added} 个框，已写入 {saved_name}（Ctrl+Z 可撤销）")
        return True

    @staticmethod
    def _box_iou(a, b):
        ax1, ay1, ax2, ay2 = float(a['x1']), float(a['y1']), float(a['x2']), float(a['y2'])
        bx1, by1, bx2, by2 = float(b['x1']), float(b['y1']), float(b['x2']), float(b['y2'])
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
        """把预测框并入当前标注框列表，返回新增数量。

        同类别且与已有框（或同批预测框）IoU≥0.85 视为重复，自动跳过，
        这样重复点「加载模型」不会叠出一堆同样的框；撤销（Ctrl+Z）可整体撤回。
        """
        candidates = []
        combined = list(self.boxes)
        for pred in predictions or []:
            name = str(pred.get('class_name') or '').strip()
            if not name:
                continue
            try:
                x1 = int(round(max(0.0, min(float(pred['x1']), float(self.img_width)))))
                y1 = int(round(max(0.0, min(float(pred['y1']), float(self.img_height)))))
                x2 = int(round(max(0.0, min(float(pred['x2']), float(self.img_width)))))
                y2 = int(round(max(0.0, min(float(pred['y2']), float(self.img_height)))))
            except (KeyError, TypeError, ValueError):
                continue
            if x2 - x1 <= 2 or y2 - y1 <= 2:
                continue
            candidate = {'class_name': name, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}
            duplicate = any(
                str(b.get('class_name', '')).strip() == name and self._box_iou(candidate, b) >= 0.85
                for b in combined)
            if duplicate:
                continue
            combined.append(candidate)
            candidates.append(candidate)
        if not candidates:
            return 0
        self._push_undo()
        for candidate in candidates:
            cid = self._ensure_class(candidate['class_name'])
            self.boxes.append({
                'class_id': cid,
                'class_name': candidate['class_name'],
                'x1': candidate['x1'], 'y1': candidate['y1'],
                'x2': candidate['x2'], 'y2': candidate['y2'],
            })
        self.is_modified = True
        self.refresh_candidates()
        self._sync_current_row()
        self.annotate_image_label.update()
        return len(candidates)

    # ================= 交互事件处理 =================

    def on_wheel_event(self, event):
        """滚轮缩放"""
        if self.qt_pixmap is None: return

        angle = event.angleDelta().y()
        if angle == 0: return
        self.auto_fit = False
        self._actual_pixels = False
        zoom_rate = 1.1 ** (angle / 120)
        scale = max(0.01, min(self.scale_factor * zoom_rate, 50.0))
        self._zoom_at(scale, event.position())
        self._update_zoom_controls()
        self.annotate_image_label.update()

    def on_mouse_press(self, event):
        if self.qt_pixmap is None: return
        
        # 点击时让图像区域获得键盘焦点（W / A / D 等快捷键才能生效）
        self.annotate_image_label.setFocus()
        
        # 右键或中键拖拽
        if event.button() == Qt.MouseButton.RightButton or event.button() == Qt.MouseButton.MiddleButton:
            self.panning = True
            self.auto_fit = False   # 用户手动平移 -> 退出自适应
            self.last_mouse_pos = event.position()
            self._update_zoom_controls()
            self.annotate_image_label.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        # 左键处理
        if event.button() == Qt.MouseButton.LeftButton:
            # 如果是绘制模式
            if self.drawing:
                ix, iy = self.screen_to_img(event.position().x(), event.position().y())
                # 限制在图片范围内
                ix = max(0, min(ix, self.img_width))
                iy = max(0, min(iy, self.img_height))
                
                self.start_point = (ix, iy)
                self.current_box = {'x1': ix, 'y1': iy, 'x2': ix, 'y2': iy}
                self.annotate_image_label.update()
            else:
                # ---- 浏览/编辑模式：框的选中 / 移动 / 缩放 ----
                # 1. 点击选中框的调整手柄 -> 进入缩放
                handle = self.hit_test_handle(event.position().x(), event.position().y())
                if handle:
                    self.resize_handle = handle
                    self.drag_start_img = self.screen_to_img_float(event.position().x(), event.position().y())
                    self.drag_start_box = dict(self.boxes[self.selected_box_index])
                    self._drag_undo_state = self._snapshot_boxes()
                    return
                # 2. 点击框内部 -> 选中该框并进入移动
                idx = self.hit_test_box(event.position().x(), event.position().y())
                if idx >= 0:
                    self.selected_box_index = idx
                    self.moving_box = True
                    self.drag_start_img = self.screen_to_img_float(event.position().x(), event.position().y())
                    self.drag_start_box = dict(self.boxes[idx])
                    self._drag_undo_state = self._snapshot_boxes()
                    self.annotate_image_label.update()
                    return
                # 3. 点击空白处 -> 取消选中，并进入平移
                if self.selected_box_index != -1:
                    self.selected_box_index = -1
                    self.annotate_image_label.update()
                self.panning = True
                self.last_mouse_pos = event.position()
                self.annotate_image_label.setCursor(Qt.CursorShape.ClosedHandCursor)

    def on_mouse_move(self, event):
        if self.qt_pixmap is None: return

        # 十字辅助线跟随鼠标（Qt 会把多次 update() 合并成一帧，不会重复重绘）
        self.crosshair_screen = event.position()
        if self.crosshair_on:
            self.annotate_image_label.update()

        if self.panning:
            delta = event.position() - self.last_mouse_pos
            self.offset += delta
            self.last_mouse_pos = event.position()
            if not delta.isNull():
                self.auto_fit = False   # 真的拖动了才算用户接管视角（点空白取消选中不算）
                if self._actual_pixels:
                    self._align_device_origin(self.annotate_image_label.devicePixelRatioF())
                self._update_zoom_controls()
            self.annotate_image_label.update()
            return

        if self.drawing and self.start_point:
            ix, iy = self.screen_to_img(event.position().x(), event.position().y())
            ix = max(0, min(ix, self.img_width))
            iy = max(0, min(iy, self.img_height))
            
            self.current_box = {
                'x1': min(self.start_point[0], ix),
                'y1': min(self.start_point[1], iy),
                'x2': max(self.start_point[0], ix),
                'y2': max(self.start_point[1], iy)
            }
            self.annotate_image_label.update()
            return

        # ---- 新增：拖动移动选中框 ----
        if self.moving_box and self.selected_box_index >= 0:
            ix, iy = self.screen_to_img_float(event.position().x(), event.position().y())
            dx = ix - self.drag_start_img[0]
            dy = iy - self.drag_start_img[1]
            sb = self.drag_start_box
            w = sb['x2'] - sb['x1']
            h = sb['y2'] - sb['y1']
            nx1 = sb['x1'] + dx
            ny1 = sb['y1'] + dy
            # 限制在图像范围内
            if nx1 < 0: nx1 = 0
            if ny1 < 0: ny1 = 0
            if nx1 + w > self.img_width: nx1 = self.img_width - w
            if ny1 + h > self.img_height: ny1 = self.img_height - h
            box = self.boxes[self.selected_box_index]
            box['x1'], box['y1'] = int(nx1), int(ny1)
            box['x2'], box['y2'] = int(nx1 + w), int(ny1 + h)
            self.annotate_image_label.update()
            return

        # ---- 新增：拖动调整手柄缩放选中框 ----
        if self.resize_handle and self.selected_box_index >= 0:
            ix, iy = self.screen_to_img_float(event.position().x(), event.position().y())
            self._apply_resize(self.resize_handle, ix, iy)
            self.annotate_image_label.update()
            return

        # ---- 新增：悬停光标反馈（仅浏览/编辑模式） ----
        if not self.drawing:
            handle = self.hit_test_handle(event.position().x(), event.position().y())
            if handle:
                cursor_map = {
                    'tl': Qt.CursorShape.SizeFDiagCursor,
                    'br': Qt.CursorShape.SizeFDiagCursor,
                    'tr': Qt.CursorShape.SizeBDiagCursor,
                    'bl': Qt.CursorShape.SizeBDiagCursor,
                    't':  Qt.CursorShape.SizeVerCursor,
                    'b':  Qt.CursorShape.SizeVerCursor,
                    'l':  Qt.CursorShape.SizeHorCursor,
                    'r':  Qt.CursorShape.SizeHorCursor,
                }
                self.annotate_image_label.setCursor(cursor_map[handle])
                return
            if self.hit_test_box(event.position().x(), event.position().y()) >= 0:
                self.annotate_image_label.setCursor(Qt.CursorShape.SizeAllCursor)
                return
            self.annotate_image_label.setCursor(Qt.CursorShape.ArrowCursor)

    def on_mouse_leave(self, event):
        """鼠标离开图像区域时收起十字辅助线"""
        if self.crosshair_screen is not None:
            self.crosshair_screen = None
            self.annotate_image_label.update()

    def toggle_crosshair(self, checked):
        """十字辅助线开关"""
        self.crosshair_on = bool(checked)
        if not self.crosshair_on:
            self.crosshair_screen = None
        self.annotate_image_label.update()
        set_section("annotation", {"crosshair": self.crosshair_on})

    def on_mouse_release(self, event):
        if self.qt_pixmap is None: return

        if self.panning:
            self.panning = False
            cursor = Qt.CursorShape.CrossCursor if self.drawing else Qt.CursorShape.ArrowCursor
            self.annotate_image_label.setCursor(cursor)
            return

        # ---- 新增：结束移动/缩放 ----
        if self.moving_box or self.resize_handle:
            changed = False
            if self.selected_box_index >= 0 and self.drag_start_box:
                box = self.boxes[self.selected_box_index]
                sb = self.drag_start_box
                changed = (box['x1'], box['y1'], box['x2'], box['y2']) != \
                          (int(sb['x1']), int(sb['y1']), int(sb['x2']), int(sb['y2']))
            self.moving_box = False
            self.resize_handle = None
            self.drag_start_box = None
            self.drag_start_img = None
            if changed:
                if self._drag_undo_state is not None:
                    self._push_undo(self._drag_undo_state)
                self.is_modified = True   # 只挪了位置，候选类别不受影响
            self._drag_undo_state = None
            self.annotate_image_label.update()
            return

        if self.drawing and self.start_point:
            if self.class_combo.currentIndex() == -1:
                QMessageBox.warning(self.parent, "提示", "请先选择类别")
                self.cancel_drawing()
                self.annotate_image_label.update()
                return

            ix, iy = self.screen_to_img(event.position().x(), event.position().y())
            ix = max(0, min(ix, self.img_width))
            iy = max(0, min(iy, self.img_height))
            
            x1 = min(self.start_point[0], ix)
            y1 = min(self.start_point[1], iy)
            x2 = max(self.start_point[0], ix)
            y2 = max(self.start_point[1], iy)

            if x2 - x1 > 2 and y2 - y1 > 2: # 忽略极小框
                cid = self.class_combo.currentIndex()
                self._push_undo()          # 撤销点：新增框之前
                self.boxes.append({
                    'class_id': cid,
                    'class_name': self.class_combo.currentText(),
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2
                })
                self.is_modified = True # 标记已修改
                self.refresh_candidates()   # 新框立刻进入「本图已框」候选
                self._sync_current_row()    # 更新列表显示数量
            
            self.cancel_drawing()
            self.annotate_image_label.update()

    def cancel_drawing(self):
        self.drawing = False
        self.btn_draw_box.setChecked(False)
        self.annotate_image_label.setCursor(Qt.CursorShape.ArrowCursor)
        self.start_point = None
        self.current_box = None
        self.status_label.setText(STATUS_BROWSE)

    # ================= 新增：键盘快捷键与翻页 =================

    def on_key_press(self, event):
        """图像区域键盘事件：
        W 进入/退出绘制模式，A/D 上一张/下一张（←/→ 同样可用），
        Delete 删除选中框，C 十字辅助线，Esc 取消，
        数字键 1~9 直选候选类别，R 沿用选中框的类别
        """
        key = event.key()
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        alt = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        if ctrl and key == Qt.Key.Key_Z:
            # 撤销上一次标注动作（按钮 / 图像区快捷键 Ctrl+Z 同入口）
            self.undo()
            event.accept()
            return
        # 数字键：直选候选类别（1~9），比翻下拉框快得多
        txt = event.text()
        if txt and txt.isdigit() and txt != '0' and not ctrl and not alt:
            self.pick_candidate(int(txt) - 1)
            event.accept()
            return
        if key == Qt.Key.Key_R and not ctrl:
            # 沿用当前选中框的类别，继续画同一种虫子
            self.adopt_selected_class()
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
        if key == Qt.Key.Key_W:
            # 直接调 toggle 而不是 setChecked：clicked 信号不会因 setChecked 触发
            self.enable_draw_box(not self.btn_draw_box.isChecked())
            self.btn_draw_box.setChecked(self.drawing)
            event.accept()
            return
        if key == Qt.Key.Key_Delete:
            self.delete_selected_box()
            event.accept()
            return
        if key == Qt.Key.Key_C and not (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            # 十字辅助线开关
            self.btn_crosshair.setChecked(not self.btn_crosshair.isChecked())
            event.accept()
            return
        if key == Qt.Key.Key_Escape:
            self.cancel_drawing()
            if self.selected_box_index != -1:
                self.selected_box_index = -1
                self.annotate_image_label.update()
            event.accept()
            return
        # 其余按键交给 QLabel 默认处理
        QLabel.keyPressEvent(self.annotate_image_label, event)

    def go_prev_image(self):
        self.switch_image_by_offset(-1)

    def go_next_image(self):
        self.switch_image_by_offset(1)

    def switch_image_by_offset(self, offset):
        """按偏移切换图片（含未保存检测）"""
        if not self.image_list_data:
            return
        if self.last_selected_row < 0:
            target = 0
        else:
            target = self.last_selected_row + offset
            if target < 0 or target >= len(self.image_list_data):
                self.status_label.setText("已是第一张" if offset < 0 else "已是最后一张")
                return
        # 检查未保存的修改
        if not self.check_unsaved_changes():
            return
        if not self.load_image_data(target):
            return
        self.image_list.selectRow(target)
        item = self.image_list.item(target, 0)
        if item:
            self.image_list.scrollToItem(item)

    # ===== 单个框改类别（原「标注信息」表的功能，改为双击图上的框） =====

    def change_box_class(self, row, new_name):
        """把第 row 个框的类别改成 new_name，返回是否真的改了"""
        new_name = str(new_name or '').strip()
        if not (0 <= row < len(self.boxes)) or not new_name:
            return False
        if new_name not in self.classes:
            self._ensure_class(new_name)      # 不在类别表里就自动补进去
        box = self.boxes[row]
        if box.get('class_name') == new_name:
            return False
        self._push_undo()
        box['class_name'] = new_name
        box['class_id'] = self._class_id_of(box)
        self.is_modified = True
        self.refresh_candidates()             # 类别变了，候选区跟着刷新
        self.annotate_image_label.update()
        # 同步左侧图像列表的「种类」提示（列已移除，改挂 tooltip）
        if self.last_selected_row >= 0:
            label_types = sorted(set(b['class_name'] for b in self.boxes))
            self.image_list_data[self.last_selected_row]['label_types'] = label_types
            name_item = self.image_list.item(self.last_selected_row, 0)
            if name_item is not None:
                name_item.setToolTip(
                    f"{name_item.text()}\n标注类别：{'、'.join(label_types) if label_types else '无'}")
        self.status_label.setText(f"已把第 {row + 1} 个框的类别改为：{new_name}")
        return True

    def on_mouse_double_click(self, event):
        """双击图上的框 -> 弹窗改这个框的类别（替代原「标注信息」表）"""
        if self.qt_pixmap is None or self.drawing:
            return
        idx = self.hit_test_box(event.position().x(), event.position().y())
        if idx < 0:
            self.status_label.setText("双击要落在框上才能改类别")
            return
        self.selected_box_index = idx
        self.annotate_image_label.update()
        if not self.classes:
            self.status_label.setText("还没有加载类别表，无法改类别")
            return
        cur = self.boxes[idx].get('class_name', '')
        name, ok = QInputDialog.getItem(
            self.parent, f"框 #{idx + 1} 的类别", "改为：",
            list(self.classes), self.classes.index(cur) if cur in self.classes else 0, True)
        if ok and name:
            self.change_box_class(idx, name)
        event.accept()

    # ================= 其他功能 =================

    def update_image_list_ui_item(self, row):
        """仅更新列表中的单行，避免全量刷新"""
        data = self.image_list_data[row]
        item_status = QTableWidgetItem("是" if len(self.boxes) > 0 else "否")
        item_status.setForeground(QColor("#4caf50") if len(self.boxes) > 0 else QColor("#ff9800"))
        item_status.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_list.setItem(row, 1, item_status)
        self.image_list.setItem(row, 2, QTableWidgetItem(str(len(self.boxes))))

    def enable_draw_box(self, checked):
        if not self.qt_pixmap or self._label_load_error:
            self.btn_draw_box.setChecked(False)
            self.drawing = False
            return
        self.drawing = checked
        if checked:
            self.annotate_image_label.setFocus()
            # 进入绘制模式时取消当前框选中，避免手柄干扰
            if self.selected_box_index != -1:
                self.selected_box_index = -1
                self.annotate_image_label.update()
            self.annotate_image_label.setCursor(Qt.CursorShape.CrossCursor)
            self.status_label.setText("绘制模式 · 按住左键拖动")
        else:
            self.annotate_image_label.setCursor(Qt.CursorShape.ArrowCursor)
            self.status_label.setText(STATUS_BROWSE)

    def delete_selected_box(self):
        row = self.selected_box_index
        if row < 0 or row >= len(self.boxes):
            return
        self._push_undo()
        del self.boxes[row]
        # 维护选中索引
        if self.selected_box_index >= row:
            self.selected_box_index -= 1
        if self.selected_box_index >= len(self.boxes):
            self.selected_box_index = -1
        self.is_modified = True
        self.refresh_candidates()   # 删框后候选区同步
        self.annotate_image_label.update()
        if self.last_selected_row >= 0:
            self.image_list_data[self.last_selected_row]['annot_count'] = len(self.boxes)
            self.update_image_list_ui_item(self.last_selected_row)

    def clear_all_boxes(self):
        if not self.boxes: return
        if QMessageBox.question(self.parent, "确认", "确定清空当前图片所有标注？") == QMessageBox.StandardButton.Yes:
            self._push_undo()
            self.boxes = []
            self.selected_box_index = -1
            self.is_modified = True
            self.refresh_candidates()
            self._sync_current_row()
            self.annotate_image_label.update()

    def _class_id_of(self, box):
        """取框的类别索引：优先按当前类别名在类别表中的位置，否则沿用读入时的原始 id"""
        name = str(box.get('class_name', '')).strip()
        if name in self.classes:
            return self.classes.index(name)
        try:
            cid = int(box.get('class_id', -1))
        except (TypeError, ValueError):
            cid = -1
        return cid if cid >= 0 else 0

    def _write_xml(self, save_path, img_path):
        """写出 VOC XML（像素坐标，name 写类别名）"""
        W, H = int(self.img_width), int(self.img_height)
        if W <= 0 or H <= 0:
            raise ValueError("图片宽高必须大于 0")
        if self.current_cv_img is not None and self.current_cv_img.ndim == 3:
            depth = int(self.current_cv_img.shape[2])
        else:
            depth = 3

        root = ET.Element('annotation')
        ET.SubElement(root, 'folder').text = img_path.parent.name or ''
        ET.SubElement(root, 'filename').text = img_path.name
        ET.SubElement(root, 'path').text = str(img_path)
        source = ET.SubElement(root, 'source')
        ET.SubElement(source, 'database').text = 'Unknown'
        size = ET.SubElement(root, 'size')
        ET.SubElement(size, 'width').text = str(W)
        ET.SubElement(size, 'height').text = str(H)
        ET.SubElement(size, 'depth').text = str(depth)
        ET.SubElement(root, 'segmented').text = '0'

        for box in self.boxes:
            if not all(math.isfinite(float(box[key])) for key in ('x1', 'y1', 'x2', 'y2')):
                raise ValueError("检测框坐标必须为有限数值")
            x1 = max(0, min(int(box['x1']), W))
            y1 = max(0, min(int(box['y1']), H))
            x2 = max(0, min(int(box['x2']), W))
            y2 = max(0, min(int(box['y2']), H))
            if x2 <= x1 or y2 <= y1:
                raise ValueError("检测框宽高必须大于 0，保存已取消")
            obj = ET.SubElement(root, 'object')
            ET.SubElement(obj, 'name').text = str(box['class_name'])
            ET.SubElement(obj, 'pose').text = 'Unspecified'
            ET.SubElement(obj, 'truncated').text = '0'
            ET.SubElement(obj, 'difficult').text = '0'
            bnd = ET.SubElement(obj, 'bndbox')
            ET.SubElement(bnd, 'xmin').text = str(x1)
            ET.SubElement(bnd, 'ymin').text = str(y1)
            ET.SubElement(bnd, 'xmax').text = str(x2)
            ET.SubElement(bnd, 'ymax').text = str(y2)

        ET.indent(root, space='    ')
        xml_str = '<?xml version="1.0" ?>\n' + ET.tostring(root, encoding='unicode') + '\n'
        _atomic_write_text(save_path, xml_str)

    def _write_txt(self, save_path):
        """写出 YOLO TXT（每行 class_id cx cy w h，归一化到 0~1）"""
        W, H = float(self.img_width), float(self.img_height)
        if not math.isfinite(W) or not math.isfinite(H) or W <= 0 or H <= 0:
            raise ValueError("图片宽高必须是大于 0 的有限数值")
        lines = []
        for box in self.boxes:
            cid = self._class_id_of(box)
            if not 0 <= cid < len(self.classes):
                raise ValueError(f"类别 ID {cid} 不在当前类别表中，请先修正类别")
            if not all(math.isfinite(float(box[key])) for key in ('x1', 'y1', 'x2', 'y2')):
                raise ValueError("检测框坐标必须为有限数值")
            x1 = max(0.0, min(float(box['x1']), W))
            y1 = max(0.0, min(float(box['y1']), H))
            x2 = max(0.0, min(float(box['x2']), W))
            y2 = max(0.0, min(float(box['y2']), H))
            if x2 <= x1 or y2 <= y1:
                raise ValueError("检测框宽高必须大于 0，保存已取消")
            cx = ((x1 + x2) / 2.0) / W
            cy = ((y1 + y2) / 2.0) / H
            bw = (x2 - x1) / W
            bh = (y2 - y1) / H
            lines.append(f"{cid} {cx:.10g} {cy:.10g} {bw:.10g} {bh:.10g}")
        _atomic_write_text(save_path, '\n'.join(lines) + ('\n' if lines else ''))

    def save_annotation(self):
        """成功落盘返回 True；任何失败都保留当前编辑状态。"""
        if not self.current_image_path:
            return False
        if self._label_load_error:
            QMessageBox.warning(self.parent, "无法保存", "原标注未能完整加载，为保护文件已禁止覆盖保存。")
            return False

        # TXT 模式：class_id 是数字索引，必须有类别表才能保证写出的 id 正确
        if self.annot_format == 'txt' and not self.classes:
            QMessageBox.warning(
                self.parent, "缺少类别文件",
                "YOLO TXT 使用数字类别索引（class_id），请先在「类别文件」中加载类别列表：\n"
                "每行一个类别名，行号即 class_id。"
            )
            return False

        img_path = Path(self.current_image_path)
        suffix = '.txt' if self.annot_format == 'txt' else '.xml'
        save_path = img_path.with_suffix(suffix)

        # 路径逻辑同前（沿用当前格式，或 images/labels 兄弟目录）
        curr_row = self.last_selected_row
        if curr_row >= 0 and self.image_list_data[curr_row]['label_path']:
             save_path = Path(self.image_list_data[curr_row]['label_path'])
        else:
            if 'images' in img_path.parts:
                try:
                    parts = list(img_path.parts)
                    idx = len(parts) - 1 - parts[::-1].index('images')
                    parts[idx] = 'labels'
                    label_path = Path(*parts).with_suffix(suffix)
                    save_path = label_path
                except: pass

        try:
            if self.annot_format == 'txt':
                self._write_txt(save_path)
            else:
                self._write_xml(save_path, img_path)

            self.status_label.setText(f"已保存: {save_path.name}")
            self.is_modified = False # 重置修改标记
            self._saved_boxes = copy.deepcopy(self.boxes)   # 撤销时据此判断是否与磁盘一致

            if curr_row >= 0:
                self.image_list_data[curr_row]['label_path'] = str(save_path)
                self.image_list_data[curr_row]['has_annotation'] = len(self.boxes) > 0
                self.image_list_data[curr_row]['annot_count'] = len(self.boxes)
                self.update_image_list_ui_item(curr_row)
            return True

        except Exception as e:
            QMessageBox.critical(self.parent, "错误", f"保存失败: {e}")
            return False
