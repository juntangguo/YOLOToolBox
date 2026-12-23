import os
import sys
from datetime import datetime
from pathlib import Path

from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QIcon, QPalette

# 导入自定义模块
from core.detection import DetectionModule
from core.annotation import AnnotationModule
from core.segmentation import SegmentationModule
from core.rotated import RotatedModule
from core.utils import ensure_ultralytics_assets
from core import theme

# ==========================================
# 样式表 (CSS)
# ==========================================
# 配色 / 字号 / 圆角统一收在 core/theme.py，自绘代码也从那里取，避免改一半。
STYLESHEET = theme.stylesheet()


def app_icon():
    """应用图标：优先多尺寸 ICO（任务栏 / 窗口清晰），读取失败时回退 PNG。"""
    from core.settings import app_resource
    for name in ("assets/app.ico", "assets/app.png"):
        path = app_resource(name)
        if path:
            icon = QIcon(path)
            if not icon.isNull():
                return icon
    return QIcon()


class YoloSystem(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO 工作台")
        self.setWindowIcon(app_icon())
        self.setGeometry(100, 100, 1300, 850)
        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor(theme.BG))
        self.setPalette(palette)
        self.setStyleSheet(STYLESHEET)

        # 初始化模块
        self.detection_module = None
        self.annotation_module = None
        self.segmentation_module = None
        self.rotated_module = None

        # 主容器
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)
        main_layout.setContentsMargins(10, 8, 10, 10)

        # 选项卡控件
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)

        # 添加标签页（原「数据集管理」已移除；旋转框标注为独立标注页）
        self.tab_detect = QWidget()
        self.tab_annotate = QWidget()
        self.tab_segment = QWidget()
        self.tab_rotated = QWidget()

        self.tabs.addTab(self.tab_detect, "智能识别")
        self.tabs.addTab(self.tab_annotate, "数据集标注")
        self.tabs.addTab(self.tab_segment, "分割标注")
        self.tabs.addTab(self.tab_rotated, "旋转框标注")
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
        """按当前页面补做视图适配（0=智能识别, 1=数据集标注, 2=分割标注, 3=旋转框标注）"""
        if index == 1:
            m = self.annotation_module
            if m is not None and hasattr(m, 'refit_view_if_auto'):
                m.refit_view_if_auto()
        elif index == 2:
            m = self.segmentation_module
            if m is not None and hasattr(m, 'refit_view_if_auto'):
                m.refit_view_if_auto()
        elif index == 3:
            m = self.rotated_module
            if m is not None and hasattr(m, 'refit_view_if_auto'):
                m.refit_view_if_auto()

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

        # 初始化分割标注模块
        self.segmentation_module = SegmentationModule(self)
        self.segmentation_module.init_ui(self.tab_segment)

        # 初始化旋转框标注模块
        self.rotated_module = RotatedModule(self)
        self.rotated_module.init_ui(self.tab_rotated)

    def closeEvent(self, event):
        """关闭窗口时的处理"""
        # 先处理编辑成果；取消或保存失败时保留整个窗口及其运行状态。
        if (self.annotation_module is not None
                and not self.annotation_module.check_unsaved_changes()):
            event.ignore()
            return
        if (self.segmentation_module is not None
                and not self.segmentation_module.check_unsaved_changes()):
            event.ignore()
            return
        if (self.rotated_module is not None
                and not self.rotated_module.check_unsaved_changes()):
            event.ignore()
            return

        # 停止检测线程
        if hasattr(self.detection_module, 'stop_detection'):
            self.detection_module.stop_detection(closing=True)

        # 保存各页参数（下次启动自动恢复）
        for module in (self.detection_module, self.annotation_module,
                       self.segmentation_module, self.rotated_module):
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
    window = None
    original_stdout, original_stderr = sys.stdout, sys.stderr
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

        app = QApplication.instance() or QApplication(sys.argv)
        window = YoloSystem()
        lines.append(f"tabs         = {window.tabs.count()}")
        lines.append(f"window_icon  = {'OK' if not window.windowIcon().isNull() else 'MISSING'}")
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
            lines.append("inference    = FAILED (模型未加载)")
            raise RuntimeError("模型未加载，无法执行推理自检")
    except Exception:
        code = 1
        lines.append(traceback.format_exc())
    finally:
        try:
            if window is not None:
                window.close()
        except Exception:
            code = 1
            lines.append(traceback.format_exc())
        sys.stdout, sys.stderr = original_stdout, original_stderr
    lines.append("SELFTEST OK" if code == 0 else "SELFTEST FAILED")
    try:
        Path(out_file).write_text("\n".join(lines), encoding="utf-8")
    except Exception as e:
        print(f"[selftest] 无法写入报告 {out_file}: {e}", file=sys.stderr)
        return 1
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
        app.setWindowIcon(app_icon())
        font = QFont("Microsoft YaHei", 10)
        app.setFont(font)
        window = YoloSystem()
        window.show()
        sys.exit(app.exec())
    except Exception:
        import traceback
        write_crash_log(traceback.format_exc())
        raise
