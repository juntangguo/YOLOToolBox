# -*- coding: utf-8 -*-
"""统一的浅色主题：设计令牌 + 全局样式表。

**为什么单独一个模块**：配色散落在样式表和各模块的 QPainter 自绘代码里时，
换主题必然出现「样式表换了、自绘部分还是老颜色」的割裂。这里把颜色/字号/圆角
收成一组常量，样式表与自绘代码都从这儿取。

样式表用 ``string.Template`` 拼（QSS 里全是花括号，不能用 f-string）。
"""

from string import Template

# --------------------------------------------------------------------------
# 颜色令牌
# --------------------------------------------------------------------------
# 层级背景：窗口底 -> 卡片 -> 交替行
BG = '#f4f6fa'
SURFACE = '#ffffff'
SURFACE_ALT = '#f4f6fa'
SURFACE_SUNK = '#edf1f6'          # 内凹区域（表格头、图表底）

# 描边
BORDER = '#dde3ec'
BORDER_SOFT = '#eaeef5'
BORDER_STRONG = '#c6cfdd'

# 文字
TEXT = '#202a3a'
TEXT_SUB = '#4d5c73'
TEXT_MUTE = '#69788e'
TEXT_ON_ACCENT = '#ffffff'

# 强调色（全应用**唯一**的主色）
ACCENT = '#2f6feb'
ACCENT_HOVER = '#1f5cd7'
ACCENT_PRESS = '#1b4fbc'
ACCENT_SOFT = '#e8f0ff'
ACCENT_DISABLED = '#b7c6e8'

# 语义色
OK = '#178a4c'
WARN = '#b07208'
DANGER = '#cf3b3b'
DANGER_SOFT = '#fdecec'
DANGER_BORDER = '#eeb9b9'

# 图像画布：图像查看/标注区保留中性深色（Photoshop / labelImg / CVAT 都这样），
# 一是让图像本身成为视觉焦点，二是框线与十字线在深底上对比度更好。
CANVAS = '#293345'
CANVAS_BORDER = '#d2dae6'
CANVAS_TEXT = '#c8d3e4'

# 字号 / 圆角 / 间距
FS = 13
FS_SMALL = 12
FS_MICRO = 11
R_CARD = 10
R_CTRL = 7

# 类别色盘 —— 叠加在**深色画布**上的框线（要亮、要分得开）
PALETTE = [
    '#00bcd4', '#ffb74d', '#81c784', '#e57373', '#ba68c8', '#ffd54f',
    '#4fc3f7', '#f06292', '#aed581', '#ff8a65', '#90a4ae', '#7986cb',
    '#4dd0e1', '#fff176', '#ce93d8',
]

# 类别色盘 —— 画在**浅色面板**上的条形图（要够深，否则在白底上看不见）
PALETTE_LIGHT = [
    '#2f6feb', '#e07b39', '#178a4c', '#cf3b3b', '#8250c4', '#b07208',
    '#0b8fa8', '#c2447a', '#5c7d1f', '#a2553a', '#5a6b7d', '#4a5bb8',
    '#0f7f8f', '#9a7b0b', '#8e5aa8',
]


def qcolor(name, alpha=None):
    """令牌名/十六进制串 -> QColor（自绘代码用，避免再抄一遍字面量）"""
    from PyQt6.QtGui import QColor
    c = QColor(globals().get(name, name))
    if alpha is not None:
        c.setAlpha(alpha)
    return c


# --------------------------------------------------------------------------
# 全局样式表
# --------------------------------------------------------------------------
_QSS = Template('''
/* ============================ 基础 ============================ */
/* 颜色/字体写在 QWidget 上会继承给所有子控件 —— 这是防「某类控件没写进规则、
   回落成系统浅色/黑字」的第一道保险。注意背景色**不会**继承，需要逐个写。 */
QWidget {
    color: $TEXT;
    font-family: "Microsoft YaHei", "Segoe UI", "PingFang SC", sans-serif;
    font-size: ${FS}px;
}
QMainWindow, QDialog, QInputDialog, QMessageBox { background-color: $BG; }

QToolTip {
    background-color: #2b3240;
    color: #ffffff;
    border: 1px solid #3a4252;
    border-radius: 4px;
    padding: 5px 8px;
    font-size: ${FS_SMALL}px;
}

/* ============================ 卡片 / 分组 ============================ */
QGroupBox {
    background-color: $SURFACE;
    border: 1px solid $BORDER;
    border-radius: ${R_CARD}px;
    margin-top: 13px;
    padding: 3px 7px 6px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    top: 2px;
    padding: 0 4px;
    color: $TEXT_SUB;
    font-weight: 600;
    font-size: ${FS_SMALL}px;
}

QLabel { background: transparent; }
QLabel[role="muted"] { color: $TEXT_MUTE; font-size: ${FS_SMALL}px; }
QLabel[role="sectionTitle"] { color: $TEXT; font-size: ${FS}px; font-weight: 600; }
QLabel[role="status"] {
    color: $TEXT_SUB;
    background-color: $SURFACE_ALT;
    border: 1px solid $BORDER_SOFT;
    border-radius: ${R_CTRL}px;
    padding: 4px 8px;
    font-size: ${FS_SMALL}px;
}

/* ============================ 按钮 ============================ */
/* 默认 = 次要操作：白底描边。主操作/危险操作用 variant 属性区分，
   否则满屏实心蓝按钮，主次不分。 */
QPushButton {
    background-color: $SURFACE;
    color: $TEXT;
    border: 1px solid $BORDER;
    border-radius: ${R_CTRL}px;
    padding: 4px 10px;
    min-height: 18px;
    font-size: ${FS}px;
}
QPushButton:hover {
    background-color: $ACCENT_SOFT;
    border-color: $BORDER_STRONG;
    color: $ACCENT;
}
QPushButton:pressed { background-color: #dbe7ff; }
QPushButton:focus { border-color: $ACCENT; }
QPushButton:disabled {
    background-color: $SURFACE_ALT;
    color: $TEXT_MUTE;
    border-color: $BORDER;
}
/* 开关型按钮（绘制框 / 十字辅助线）选中态 */
QPushButton:checked {
    background-color: $ACCENT_SOFT;
    border-color: $ACCENT;
    color: $ACCENT;
    font-weight: 600;
}

/* 主操作：实心主色，一屏最多一个 */
QPushButton[variant="primary"] {
    background-color: $ACCENT;
    border-color: $ACCENT;
    color: $TEXT_ON_ACCENT;
    font-weight: 600;
}
QPushButton[variant="primary"]:hover {
    background-color: $ACCENT_HOVER;
    border-color: $ACCENT_HOVER;
    color: $TEXT_ON_ACCENT;
}
QPushButton[variant="primary"]:pressed { background-color: $ACCENT_PRESS; }
QPushButton[variant="primary"]:disabled {
    background-color: $SURFACE_SUNK;
    border-color: $BORDER;
    color: $TEXT_MUTE;
}
QPushButton[variant="primary"]:checked {
    background-color: $ACCENT_PRESS;
    border-color: $ACCENT_PRESS;
    color: $TEXT_ON_ACCENT;
}

/* 危险操作：描边红字，hover 才填色 —— 平时不抢注意力 */
QPushButton[variant="danger"] {
    color: $DANGER;
    border-color: $DANGER_BORDER;
}
QPushButton[variant="danger"]:hover {
    background-color: $DANGER_SOFT;
    border-color: $DANGER;
    color: $DANGER;
}
QPushButton[variant="danger"]:pressed { background-color: #f8d9d9; }
QPushButton[variant="danger"]:disabled { color: $TEXT_MUTE; border-color: $BORDER; background: $SURFACE_ALT; }

/* 幽灵按钮：图标/翻页等轻量动作，无边框 */
QPushButton[variant="ghost"] {
    background: transparent;
    border-color: transparent;
    color: $TEXT_SUB;
    padding: 4px 8px;
}
QPushButton[variant="ghost"]:hover {
    background-color: $SURFACE_ALT;
    border-color: $BORDER;
    color: $ACCENT;
}
QPushButton[variant="ghost"]:disabled { background: transparent; color: $TEXT_MUTE; }
/* 属性选择器与伪类的特异性相同，后写的会赢 —— ghost 必须显式写一份 :checked，
   否则「绘制框 / 十字辅助线」这种开关按下去看不出状态变化 */
QPushButton[variant="ghost"]:checked {
    background-color: $ACCENT_SOFT;
    border-color: $ACCENT;
    color: $ACCENT;
    font-weight: 600;
}
QPushButton[variant="ghost"]:checked:hover {
    background-color: #dbe7ff;
    color: $ACCENT;
}

/* 兼容老写法 */
QPushButton#stop_btn { color: $DANGER; border-color: $DANGER_BORDER; }
QPushButton#stop_btn:hover { background-color: $DANGER_SOFT; border-color: $DANGER; }

/* ============================ 输入控件 ============================ */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: $SURFACE;
    color: $TEXT;
    border: 1px solid $BORDER_STRONG;
    border-radius: ${R_CTRL}px;
    padding: 4px 8px;
    min-height: 17px;
    selection-background-color: $ACCENT_SOFT;
    selection-color: $TEXT;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QComboBox:focus, QComboBox:on { border-color: $ACCENT; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
    background-color: $SURFACE_ALT;
    color: $TEXT_MUTE;
}
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QLineEdit { background: transparent; border: none; padding: 0; }

/* 下拉弹层 */
QComboBox QAbstractItemView {
    background-color: $SURFACE;
    color: $TEXT;
    border: 1px solid $BORDER_STRONG;
    border-radius: ${R_CTRL}px;
    padding: 4px;
    outline: 0;
    selection-background-color: $ACCENT_SOFT;
    selection-color: $TEXT;
}
QComboBox QAbstractItemView::item { padding: 6px 8px; min-height: 20px; }
QComboBox QAbstractItemView::item:hover { background-color: $SURFACE_ALT; color: $TEXT; }
QComboBox QAbstractItemView::item:selected { background-color: $ACCENT_SOFT; color: $TEXT; }

/* ============================ 表格 ============================ */
QTableWidget, QTableView {
    background-color: $SURFACE;
    alternate-background-color: $SURFACE_ALT;
    color: $TEXT;
    gridline-color: $BORDER_SOFT;
    border: 1px solid $BORDER;
    border-radius: ${R_CTRL}px;
    outline: 0;
    selection-background-color: $ACCENT_SOFT;
    selection-color: $TEXT;
}
QTableWidget::item, QTableView::item { padding: 2px 4px; }
QTableWidget::item:selected, QTableView::item:selected {
    background-color: $ACCENT_SOFT;
    color: $TEXT;
}
QHeaderView { background: transparent; }
QHeaderView::section {
    background-color: $SURFACE_SUNK;
    color: $TEXT_SUB;
    padding: 6px 4px;
    border: none;
    border-right: 1px solid $BORDER_SOFT;
    border-bottom: 1px solid $BORDER;
    font-weight: 600;
    font-size: ${FS_SMALL}px;
}
QTableCornerButton::section {
    background-color: $SURFACE_SUNK;
    border: none;
    border-bottom: 1px solid $BORDER;
}

/* ============================ 列表 ============================ */
QListWidget, QListView {
    background-color: $SURFACE;
    color: $TEXT;
    border: 1px solid $BORDER;
    border-radius: ${R_CTRL}px;
    outline: 0;
    padding: 2px;
}
QListWidget::item, QListView::item { padding: 5px 6px; border-radius: 4px; }
QListWidget::item:hover, QListView::item:hover { background-color: $SURFACE_ALT; }
QListWidget::item:selected, QListView::item:selected {
    background-color: $ACCENT_SOFT;
    color: $TEXT;
}

/* ============================ 文本区 / 日志 ============================ */
QTextEdit, QPlainTextEdit {
    background-color: #fbfcfe;
    color: $TEXT_SUB;
    border: 1px solid $BORDER;
    border-radius: ${R_CTRL}px;
    font-family: Consolas, "Microsoft YaHei", monospace;
    font-size: ${FS_SMALL}px;
    selection-background-color: $ACCENT_SOFT;
    selection-color: $TEXT;
}

/* ============================ 复选框 ============================ */
/* 刻意**不**覆盖 ::indicator：覆盖后 Qt 不画系统对勾，只剩一个色块 */
QCheckBox { color: $TEXT; spacing: 6px; font-size: ${FS}px; }
QCheckBox:hover { color: $ACCENT; }
QCheckBox:disabled { color: $TEXT_MUTE; }

/* ============================ 滑块 ============================ */
QSlider::groove:horizontal {
    height: 4px;
    background: $SURFACE_SUNK;
    border-radius: 2px;
}
QSlider::sub-page:horizontal { background: $ACCENT; border-radius: 2px; }
QSlider::handle:horizontal {
    width: 13px;
    margin: -5px 0;
    border-radius: 7px;
    background: $SURFACE;
    border: 2px solid $ACCENT;
}
QSlider::handle:horizontal:hover { background: $ACCENT_SOFT; }
QSlider::handle:horizontal:disabled { border-color: $BORDER_STRONG; }

/* ============================ 滚动条 ============================ */
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 2px;
    border: none;
}
QScrollBar::handle:vertical {
    background: #c6cedb;
    border-radius: 5px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover { background: #a9b3c3; }
QScrollBar:horizontal {
    background: transparent;
    height: 10px;
    margin: 2px;
    border: none;
}
QScrollBar::handle:horizontal {
    background: #c6cedb;
    border-radius: 5px;
    min-width: 30px;
}
QScrollBar::handle:horizontal:hover { background: #a9b3c3; }
QScrollBar::add-line, QScrollBar::sub-line {
    width: 0px;
    height: 0px;
    border: none;
    background: none;
}
QScrollBar::add-page, QScrollBar::sub-page { background: none; }

/* ============================ 标签页 ============================ */
/* 当前页同时用浅色背景和下边线标记，避免仅靠文字颜色区分。 */
QTabWidget::pane {
    border: none;
    border-top: 1px solid $BORDER;
    background: transparent;
}
QTabBar { background: transparent; }
QTabBar::tab {
    background: transparent;
    color: $TEXT_SUB;
    padding: 8px 16px;
    margin-right: 4px;
    border: none;
    border-top-left-radius: ${R_CTRL}px;
    border-top-right-radius: ${R_CTRL}px;
    border-bottom: 2px solid transparent;
    font-size: ${FS}px;
}
QTabBar::tab:hover { color: $ACCENT; background: $SURFACE_ALT; }
QTabBar::tab:selected {
    background-color: $ACCENT_SOFT;
    color: $ACCENT;
    border-bottom: 2px solid $ACCENT;
    font-weight: 600;
}

/* ============================ 容器 / 其它 ============================ */
QScrollArea { background: transparent; border: none; }
QScrollArea > QWidget#qt_scrollarea_viewport,
QScrollArea > QWidget#qt_scrollarea_viewport > QWidget { background-color: $BG; }
QSplitter::handle { background: $BORDER; }
QSplitter::handle:horizontal { width: 2px; }
QSplitter::handle:vertical { height: 2px; }
QSplitter::handle:hover { background: $ACCENT; }

QMenu {
    background-color: $SURFACE;
    border: 1px solid $BORDER;
    border-radius: ${R_CTRL}px;
    padding: 4px;
}
QMenu::item { padding: 6px 20px 6px 12px; border-radius: 4px; }
QMenu::item:selected { background-color: $ACCENT_SOFT; color: $TEXT; }
QMenu::separator { height: 1px; background: $BORDER; margin: 4px 6px; }

/* ============================ 对话框 ============================ */
QMessageBox { background-color: $SURFACE; }
QMessageBox QLabel { color: $TEXT; font-size: ${FS}px; }
QMessageBox QPushButton { min-width: 78px; }
QDialog QLabel { color: $TEXT; }
''')


def stylesheet():
    """渲染后的全局样式表"""
    return _QSS.substitute(globals())
