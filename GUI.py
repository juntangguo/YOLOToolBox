import os
import sys
from datetime import datetime
from pathlib import Path

from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont

# 导入自定义模块
from core.detection import DetectionModule
from core.annotation import AnnotationModule
from core.dataset import DatasetModule
from core.utils import ensure_ultralytics_assets

# ==========================================
# 样式表 (CSS)
# ==========================================
STYLESHEET = """
QMainWindow {
    background-color: #1e1e1e;
}
QLabel {
    color: #e0e0e0;
    font-family: "Segoe UI", "Microsoft YaHei";
    font-size: 14px;
}
/* 分组框 */
QGroupBox {
    border: 1px solid #3d3d3d;
    border-radius: 8px;
    margin-top: 10px;
    color: #00bcd4;
    font-weight: bold;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}
/* 按钮 */
QPushButton {
    background-color: #007acc;
    color: white;
    border: none;
    border-radius: 5px;
    padding: 8px 15px;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #0098ff;
}
QPushButton:pressed {
    background-color: #005c99;
}
QPushButton:disabled {
    background-color: #444444;
    color: #888888;
}
QPushButton#stop_btn {
    background-color: #d32f2f;
}
QPushButton#stop_btn:hover {
    background-color: #f44336;
}
/* 输入控件 */
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
    background-color: #2d2d2d;
    color: white;
    border: 1px solid #3d3d3d;
    border-radius: 4px;
    padding: 5px;
}
/* 复选框：样式表不会自动继承给没写进规则的控件类，缺了这条就会回落成
   系统默认黑字，在深色面板上几乎看不见（QLabel 是因为上面显式写了 color 才正常） */
QCheckBox {
    color: #ffffff;
    font-family: "Segoe UI", "Microsoft YaHei";
    font-size: 14px;
    spacing: 6px;
}
QCheckBox:hover {
    color: #00e5ff;
}
QCheckBox:disabled {
    color: #777777;
}
/* 下拉框弹出列表：浅色背景 + 深色文字，翻找类别时更清晰 */
QComboBox QAbstractItemView {
    background-color: #f7f7f7;
    color: #1e1e1e;
    border: 1px solid #007acc;
    border-radius: 4px;
    selection-background-color: #007acc;
    selection-color: #ffffff;
    outline: 0;
}
QComboBox QAbstractItemView::item {
    padding: 5px 10px;
    min-height: 24px;
}
QComboBox QAbstractItemView::item:hover {
    background-color: #d6e9ff;
    color: #1e1e1e;
}
/* 下拉列表滚动条样式 */
QComboBox QAbstractItemView QScrollBar:vertical {
    background: #e0e0e0;
    width: 12px;
    border-radius: 6px;
    margin: 2px 0;
}
QComboBox QAbstractItemView QScrollBar::handle:vertical {
    background: #999999;
    border-radius: 5px;
    min-height: 30px;
    margin: 2px;
}
QComboBox QAbstractItemView QScrollBar::add-line:vertical,
QComboBox QAbstractItemView QScrollBar::sub-line:vertical {
    height: 0px;
}
/* 滑块 */
QSlider::groove:horizontal {
    border: 1px solid #3d3d3d;
    height: 8px;
    background: #2d2d2d;
    margin: 2px 0;
    border-radius: 4px;
}
QSlider::handle:horizontal {
    background: #007acc;
    border: 1px solid #007acc;
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
/* 表格 */
QTableWidget {
    background-color: #252526;
    color: #cccccc;
    gridline-color: #3d3d3d;
    border: 1px solid #3d3d3d;
}
QHeaderView::section {
    background-color: #1e1e1e;
    color: #ffffff;
    padding: 4px;
    border: 1px solid #3d3d3d;
    font-weight: bold;
}
/* 列表控件（智能识别的「图片文件夹」列表）：配色与上面的表格保持一致，
   否则 QListWidget 会用系统默认的白底 */
QListWidget {
    background-color: #252526;
    color: #cccccc;
    border: 1px solid #3d3d3d;
    outline: 0;
}
QListWidget::item {
    padding: 4px 6px;
}
QListWidget::item:hover {
    background-color: #2f3338;
}
QListWidget::item:selected {
    background-color: #007acc;
    color: #ffffff;
}
/* 滚动条统一深色：默认是浅灰，在深色面板里很突兀 */
QScrollBar:vertical {
    background: #1e1e1e;
    width: 12px;
    margin: 0;
    border: none;
}
QScrollBar::handle:vertical {
    background: #4a4a4a;
    border-radius: 5px;
    min-height: 28px;
    margin: 2px;
}
QScrollBar::handle:vertical:hover {
    background: #5d5d5d;
}
QScrollBar:horizontal {
    background: #1e1e1e;
    height: 12px;
    margin: 0;
    border: none;
}
QScrollBar::handle:horizontal {
    background: #4a4a4a;
    border-radius: 5px;
    min-width: 28px;
    margin: 2px;
}
QScrollBar::handle:horizontal:hover {
    background: #5d5d5d;
}
QScrollBar::add-line, QScrollBar::sub-line {
    width: 0px;
    height: 0px;
    border: none;
    background: none;
}
QScrollBar::add-page, QScrollBar::sub-page {
    background: none;
}
/* 标签页 QTabWidget */
QTabWidget::pane {
    border: 1px solid #3d3d3d;
    background-color: #1e1e1e;
}
QTabBar::tab {
    background: #2d2d2d;
    color: #cccccc;
    padding: 8px 20px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background: #3d3d3d;
    color: #00bcd4;
    font-weight: bold;
}
QTabBar::tab:hover {
    background: #3e3e42;
}
/* 日志输出框 */
QTextEdit {
    background-color: #000000;
    color: #00ff00;
    font-family: "Consolas", "Courier New";
    border: 1px solid #3d3d3d;
    font-size: 12px;
}

/* 消息框 QMessageBox 基础样式 */
QMessageBox {
    background-color: #1e1e1e;
    color: #e0e0e0;
    font-family: "Segoe UI", "Microsoft YaHei";
    font-size: 14px;
    border: 1px solid #3d3d3d;
    border-radius: 8px;
    padding: 10px;
}

QMessageBox QLabel {
    color: #e0e0e0;
    font-size: 14px;
    margin: 10px 15px;
    padding: 5px;
    min-height: 0px;
    height: auto;
    line-height: 1.5;
}

QMessageBox QPushButton {
    color: white;
    border: none;
    border-radius: 5px;
    padding: 8px 18px;
    font-weight: bold;
    font-size: 13px;
    min-width: 85px;
    margin: 5px 8px;
    transition: background-color 0.2s, border-color 0.2s;
}

QMessageBox QPushButton:hover {
    opacity: 0.9;
}

QMessageBox QPushButton:pressed {
    transform: translateY(1px);
}

/* 消息框标题样式 */
QMessageBox QGroupBox {
    background-color: #1e1e1e;
    border: none;
    font-weight: bold;
    font-size: 16px;
    margin: 5px 10px 15px 10px;
    padding: 5px 10px;
}

/* 消息框按钮容器 */
QMessageBox QDialogButtonBox {
    padding: 5px;
    margin-top: 10px;
    background-color: transparent;
    alignment: center;
}

/* 确保按钮居中对齐 */
QMessageBox QDialogButtonBox QPushButton {
    alignment: center;
}

/* 优化消息框内部布局 */
QMessageBox QVBoxLayout {
    spacing: 10px;
}

QMessageBox QWidget {
    background-color: #1e1e1e;
}

/* 错误类型消息框样式 */
QMessageBox QGroupBox {
    color: #ff4444;
}

/* 信息类型消息框按钮 */
QMessageBox QPushButton {
    background-color: #007acc;
}

QMessageBox QPushButton:hover {
    background-color: #0098ff;
}

QMessageBox QPushButton:pressed {
    background-color: #005c99;
}

/* 确认对话框的特殊按钮样式 */
QMessageBox QPushButton:first-child {
    background-color: #00cc88;
}

QMessageBox QPushButton:first-child:hover {
    background-color: #00eeaa;
}

QMessageBox QPushButton:first-child:pressed {
    background-color: #009966;
}

QMessageBox QPushButton:last-child {
    background-color: #ff4444;
}

QMessageBox QPushButton:last-child:hover {
    background-color: #ff6666;
}

QMessageBox QPushButton:last-child:pressed {
    background-color: #cc0000;
}
"""

class YoloSystem(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO工作台")
        self.setGeometry(100, 100, 1300, 850)
        self.setStyleSheet(STYLESHEET)

        # 初始化模块
        self.detection_module = None
        self.annotation_module = None
        self.dataset_module = None

        # 主容器
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)
        main_layout.setContentsMargins(5, 5, 5, 5)

        # 选项卡控件
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)

        # 添加标签页
        self.tab_detect = QWidget()
        self.tab_annotate = QWidget()
        self.tab_dataset = QWidget()

        self.tabs.addTab(self.tab_detect, "🕵️‍♂️ 智能识别")
        self.tabs.addTab(self.tab_annotate, "📝 数据集标注")
        self.tabs.addTab(self.tab_dataset, "🗂️ 数据集管理")
        self.tabs.currentChanged.connect(self.on_tab_changed)

        # 初始化各模块
        self.init_modules()

    def on_tab_changed(self, index):
        """切页时补一次视图自适应。

        后台 Tab 里的图像控件从未被真正布局过（尺寸一直停在默认的 640x480），
        按那个尺寸算出来的缩放比会让图像看起来很小、根本没铺满图像框；
        切过来拿到真实尺寸后必须补一次。延后一拍执行，等布局生效。
        """
        QTimer.singleShot(0, lambda: self._refit_tab_view(index))

    def _refit_tab_view(self, index):
        """按当前页面补做视图适配（0=智能识别, 1=数据集标注, 2=数据集管理）"""
        if index == 1:
            m = self.annotation_module
            if m is not None and hasattr(m, 'refit_view_if_auto'):
                m.refit_view_if_auto()
        elif index == 2:
            m = self.dataset_module
            label = getattr(m, 'preview_label', None) if m is not None else None
            if label is not None and hasattr(label, 'reapply_auto_view'):
                label.reapply_auto_view()

    def init_modules(self):
        """初始化各功能模块"""
        # 先把 ultralytics 画框字体部署到位（否则目标机器没网时画不出结果）
        ensure_ultralytics_assets()

        # 初始化检测模块
        self.detection_module = DetectionModule(self)
        self.detection_module.init_ui(self.tab_detect)
        
        # 初始化标注模块
        self.annotation_module = AnnotationModule(self)
        self.annotation_module.init_ui(self.tab_annotate)

        # 初始化数据集管理模块
        self.dataset_module = DatasetModule(self)
        self.dataset_module.init_ui(self.tab_dataset)

    def closeEvent(self, event):
        """关闭窗口时的处理"""
        # 停止检测线程
        if hasattr(self.detection_module, 'stop_detection'):
            self.detection_module.stop_detection()
        
        # 停止数据集管理线程
        if hasattr(self.dataset_module, 'stop'):
            self.dataset_module.stop()

        # 保存各页参数（下次启动自动恢复）
        for module in (self.detection_module, self.annotation_module):
            if module is not None and hasattr(module, 'save_settings'):
                try:
                    module.save_settings()
                except Exception as e:
                    print(f"[settings] 退出保存失败: {e}")

        super().closeEvent(event)


def write_crash_log(text):
    """把异常写到 exe 同级的 crash_log.txt。

    打包成窗口程序后没有控制台，出错会静默退出；有了这个日志，
    换电脑部署时可以第一时间定位问题。
    """
    try:
        from core.settings import APP_DIR
        with open(APP_DIR / "crash_log.txt", "a", encoding="utf-8") as f:
            f.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} =====\n{text}\n")
    except Exception:
        pass


def run_selftest(out_file):
    """打包自检：离屏构建主窗口并检查关键依赖，结果写入 out_file。

    用法：YOLOToolBox.exe --selftest result.txt
    """
    import traceback
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    lines = []
    code = 0
    try:
        from core.settings import APP_DIR, CONFIG_DIR, app_resource
        lines.append(f"frozen       = {getattr(sys, 'frozen', False)}")
        lines.append(f"APP_DIR      = {APP_DIR}")
        lines.append(f"CONFIG_DIR   = {CONFIG_DIR}")
        lines.append(f"builtin model= {app_resource('yolov8n.pt')}")

        import torch
        lines.append(f"torch        = {torch.__version__} (cuda={torch.version.cuda})")
        import ultralytics
        lines.append(f"ultralytics  = {ultralytics.__version__}")
        import cv2
        lines.append(f"opencv       = {cv2.__version__}")

        app = QApplication(sys.argv)
        window = YoloSystem()
        lines.append(f"tabs         = {window.tabs.count()}")
        lines.append(f"model_path   = {window.detection_module.model_path}")
        lines.append(f"model_loaded = {window.detection_module.model is not None}")

        # 真正跑一次推理 + 画框：验证 cv2 / 字体 / 渲染整条链路可用
        # （画框依赖 Arial 字体，这是打包后最容易缺失、且只有联网才能补的一环）
        import numpy as np
        model = window.detection_module.model
        if model is not None:
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            res = model(dummy, conf=0.25, verbose=False)
            drawn = res[0].plot()
            lines.append(f"inference    = OK, out={tuple(drawn.shape)}, "
                         f"boxes={len(res[0].boxes)}")
        else:
            lines.append("inference    = SKIPPED (模型未加载)")
        lines.append("SELFTEST OK")
    except Exception:
        code = 1
        lines.append("SELFTEST FAILED")
        lines.append(traceback.format_exc())
    try:
        Path(out_file).write_text("\n".join(lines), encoding="utf-8")
    except Exception:
        pass
    return code


if __name__ == "__main__":
    # 打包后保留调用：ultralytics 内部部分流程仍可能起子进程，缺了这句在 Windows 上
    # 会无限派生进程（PyInstaller 经典坑），把机器资源耗光。
    import multiprocessing
    multiprocessing.freeze_support()

    if "--selftest" in sys.argv:
        i = sys.argv.index("--selftest")
        out = sys.argv[i + 1] if len(sys.argv) > i + 1 else "selftest.txt"
        sys.exit(run_selftest(out))

    try:
        app = QApplication(sys.argv)
        font = QFont("Microsoft YaHei", 10)
        app.setFont(font)
        window = YoloSystem()
        window.show()
        sys.exit(app.exec())
    except Exception:
        import traceback
        write_crash_log(traceback.format_exc())
        raise
