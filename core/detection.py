import sys
import time
import cv2
import numpy as np
from pathlib import Path
from mss import mss

from PyQt6.QtWidgets import (QApplication, QLabel, QComboBox, QSlider, QCheckBox,
                             QPushButton, QGroupBox, QVBoxLayout, QHBoxLayout, QFormLayout,
                             QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
                             QListWidget, QFileDialog, QMessageBox, QWidget, QGridLayout)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QColor, QCursor
from ultralytics import YOLO
from .utils import (cv_img_to_qt, imread_unicode, imwrite_unicode,
                    ZoomableImageLabel, LoadingOverlay, set_variant,
                    AspectRatioFrame, DEFAULT_IMAGE_RATIO)
from .settings import (get_section, set_section, save as flush_settings,
                       app_resource)
from . import theme

class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray, list)

    def __init__(self, source_type='camera'):
        super().__init__()
        self._run_flag = True
        self.model = None
        self.conf = 0.25
        self.iou = 0.45
        self.agnostic_nms = True  # 跨类别 NMS：同一目标被多类同时识别时只保留 conf 最高的
        self.source = 0
        self.source_type = source_type  # 'camera' or 'screen'
        self.monitor_index = 1          # 默认抓取主屏

    def set_model(self, model_or_path):
        """支持传入路径字符串或已加载的模型对象"""
        if isinstance(model_or_path, str):
            self.model = YOLO(model_or_path)
        else:
            self.model = model_or_path

    def set_params(self, conf, iou, agnostic_nms=None):
        self.conf = conf
        self.iou = iou
        if agnostic_nms is not None:
            self.agnostic_nms = agnostic_nms

    def set_monitor(self, index):
        """设置要抓取的屏幕索引"""
        self.monitor_index = index

    def run(self):
        # --- 屏幕捕获模式 ---
        if self.source_type == 'screen':
            with mss() as sct:
                # 校验显示器索引，防止越界
                try:
                    # 如果索引超出范围，回退到主屏(1)或全屏(0)
                    if self.monitor_index >= len(sct.monitors):
                        target_mon_idx = 1
                    else:
                        target_mon_idx = self.monitor_index
                    
                    monitor = sct.monitors[target_mon_idx]
                except Exception:
                    # 极端情况兜底
                    monitor = sct.monitors[0]

                while self._run_flag:
                    start_time = time.time()
                    
                    # 截图并转换
                    try:
                        screenshot = sct.grab(monitor)
                        frame = np.array(screenshot)
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                        
                        self._process_and_emit(frame)
                    except Exception as e:
                        print(f"Screen capture error: {e}")
                    
                    # FPS 控制 (限制在 ~30 FPS，减少CPU占用)
                    self._cap_fps(start_time)

        # --- 摄像头模式 ---
        elif self.source_type == 'camera':
            cap = cv2.VideoCapture(self.source)
            while self._run_flag:
                start_time = time.time()
                ret, frame = cap.read()
                if ret:
                    self._process_and_emit(frame)
                else:
                    # 如果摄像头读取失败（如被占用），稍微等待避免死循环
                    time.sleep(0.1)
                
                self._cap_fps(start_time)
            cap.release()

    def _process_and_emit(self, frame):
        """统一的推理和信号发送逻辑"""
        if self.model:
            # verbose=False 防止控制台刷屏
            results = self.model(frame, conf=self.conf, iou=self.iou, agnostic_nms=self.agnostic_nms, verbose=False)
            annotated_frame = results[0].plot()
            detections = []
            # 解析结果
            if results[0].boxes:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    class_name = self.model.names[cls_id] if self.model.names else str(cls_id)
                    detections.append({
                        "class": class_name,
                        "conf": float(box.conf[0]),
                        "box": box.xyxy[0].tolist()
                    })
            self.change_pixmap_signal.emit(annotated_frame, detections)
        else:
            self.change_pixmap_signal.emit(frame, [])

    def _cap_fps(self, start_time):
        """控制帧率，释放CPU"""
        elapsed = time.time() - start_time
        target_delay = 0.033  # 约 30 FPS
        if elapsed < target_delay:
            time.sleep(target_delay - elapsed)

    def stop(self):
        self._run_flag = False
        self.wait()


class VideoPlayerThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray, list)
    playback_finished_signal = pyqtSignal()
    
    def __init__(self, video_path, model):
        super().__init__()
        self._run_flag = True
        self._pause_flag = False
        self.video_path = video_path
        self.model = model
        self.conf = 0.25
        self.iou = 0.45
        self.agnostic_nms = True
        self.speed = 1.0  # 播放速度倍数
        self.current_frame = 0
        self.total_frames = 0

    def set_params(self, conf, iou, agnostic_nms=None):
        self.conf = conf
        self.iou = iou
        if agnostic_nms is not None:
            self.agnostic_nms = agnostic_nms
    
    def set_speed(self, speed):
        self.speed = max(0.1, min(3.0, speed))  # 限制速度在0.1x到3.0x之间
    
    def pause(self):
        self._pause_flag = True
    
    def resume(self):
        self._pause_flag = False
    
    def toggle_pause(self):
        self._pause_flag = not self._pause_flag
    
    def seek(self, frame_number):
        self.current_frame = max(0, min(self.total_frames - 1, frame_number))
    
    def fast_forward(self, seconds=5):
        # 快进指定秒数
        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 30
        cap.release()
        self.seek(self.current_frame + int(seconds * fps * self.speed))
    
    def rewind(self, seconds=5):
        # 后退指定秒数
        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 30
        cap.release()
        self.seek(self.current_frame - int(seconds * fps * self.speed))
    
    def stop(self):
        self._run_flag = False
        self.wait()
    
    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.playback_finished_signal.emit()
            return
        
        # 获取视频属性
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0: fps = 30  # 默认30fps
        
        while self._run_flag:
            # 暂停功能
            while self._pause_flag and self._run_flag:
                time.sleep(0.1)
                continue

            if not self._run_flag:
                break
            
            # 设置当前播放位置
            cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
            
            ret, frame = cap.read()
            if not ret:
                break  # 视频播放完毕
            
            # 更新当前帧计数
            self.current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            
            # 执行目标检测
            results = self.model(frame, conf=self.conf, iou=self.iou, agnostic_nms=self.agnostic_nms, verbose=False)
            annotated_frame = results[0].plot()
            detections = []
            if results[0].boxes:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    class_name = self.model.names[cls_id] if self.model.names else str(cls_id)
                    detections.append({
                        "class": class_name,
                        "conf": float(box.conf[0]),
                        "box": box.xyxy[0].tolist()
                    })
            
            # 发送信号更新UI
            self.change_pixmap_signal.emit(annotated_frame, detections)
            
            # 控制播放速度
            frame_delay = int(1000 / (fps * self.speed))
            time.sleep(frame_delay / 1000.0)
        
        cap.release()
        self.playback_finished_signal.emit()


class InferenceWorker(QThread):
    """
    单张图片推理工作线程：后台跑 cv2.imread + model.predict + plot，
    通过信号把阶段进度(百分比/文案)与最终结果回传到主线程，
    让主线程有时间重绘等待动画（LoadingOverlay）。
    """
    progress = pyqtSignal(int, str)          # (进度百分比, 阶段文案)
    done = pyqtSignal(object, object)        # (annotated BGR ndarray, detections list)
    failed = pyqtSignal(str)

    def __init__(self, model, img_path, conf, iou, agnostic_nms, parent=None):
        super().__init__(parent)
        self.model = model
        self.img_path = img_path
        self.conf = conf
        self.iou = iou
        self.agnostic_nms = agnostic_nms

    def run(self):
        try:
            if self.isInterruptionRequested():
                return
            self.progress.emit(6, "读取图像…")
            img = imread_unicode(self.img_path)
            if img is None:
                self.failed.emit("图片文件打开失败，请确认文件有效")
                return

            if self.isInterruptionRequested():
                return
            self.progress.emit(25, "模型推理中…")
            results = self.model(img, conf=self.conf, iou=self.iou,
                                 agnostic_nms=self.agnostic_nms, verbose=False)

            if self.isInterruptionRequested():
                return
            self.progress.emit(78, "整理检测结果…")
            annotated_frame = results[0].plot()
            detections = []
            if results[0].boxes:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    class_name = self.model.names[cls_id] if self.model.names else str(cls_id)
                    detections.append({
                        "class": class_name,
                        "conf": float(box.conf[0]),
                        "box": box.xyxy[0].tolist()
                    })

            self.progress.emit(96, "渲染完成…")
            self.done.emit(annotated_frame, detections)
        except Exception as e:
            self.failed.emit(f"识别失败: {e}")


class DetectionModule:
    def __init__(self, parent):
        self.parent = parent
        # 上次保存的设置（模型 / 阈值 / 上次文件夹…），在 init_ui 末尾恢复
        self._saved = get_section("detection")
        self.model_path = self._resolve_default_model(self._saved.get("model_path"))
        self.model = None  # 初始化为 None，稍后加载
        self.video_thread = None
        self.video_player_thread = None
        self.current_file = None  # 存储当前选择的文件路径
        self.is_running = False  # 运行状态标志，用于控制视频处理循环
        
        # 用于存储检测结果
        self.latest_frame = None  # 最新的检测帧（用于保存）
        self.latest_detections = []  # 最新的检测结果数据
        self.current_file_type = None  # 'image' / 'video' / 'camera' / 'screen'
        self.agnostic_nms = True  # 跨类别 NMS（图片识别兜底默认，UI 初始化后以复选框为准）

        # 文件夹批量识别状态
        self.folder_images = []   # 当前文件夹的图片路径列表（排序后）
        self.folder_index = -1    # 当前展示图片在 folder_images 中的下标
        self.current_folder = None  # 当前文件夹路径（用于下次启动恢复）

        # 后台单图推理状态（配合等待动画 LoadingOverlay）
        self._infer_worker = None        # 正在运行的 InferenceWorker
        self._pending_infer_path = None  # 推理期间的连点请求（切图只记住最新一张）
        self._stopping = False
        self._closing = False
        
        # 预加载默认模型（可选，避免第一次卡顿）
        try:
            self.model = YOLO(self.model_path)
        except Exception:
            print(f"提示: 默认模型 {self.model_path} 未找到，请在界面选择或下载。")

    @staticmethod
    def _resolve_default_model(saved_path):
        """确定启动时要加载的模型路径。

        - 上次保存的绝对路径若已失效（换了电脑 / 挪了文件），退回内置模型；
        - 内置模型 yolov8n.pt 随程序分发，打包后要解析成绝对路径，
          否则 ultralytics 会按当前工作目录找、找不到就去联网下载。
        """
        if saved_path:
            p = Path(saved_path)
            if p.name == saved_path:
                # 裸文件名（如 yolov8n.pt）：优先解析成随程序分发的绝对路径，
                # 找不到再原样交给 ultralytics（它会联网下载）
                return app_resource(saved_path) or saved_path
            if p.exists():
                return saved_path                      # 上次的模型还在，直接用
        return app_resource("yolov8n.pt") or "yolov8n.pt"

    @staticmethod
    def _field_label(text):
        """分组内的小字段名（比正文弱一档，避免和分组标题抢视线）"""
        lab = QLabel(text)
        lab.setStyleSheet(
            f"color:{theme.TEXT_MUTE};font-size:{theme.FS_SMALL}px;background:transparent;")
        return lab

    def init_ui(self, tab_detect):
        layout = tab_detect.layout()
        if not layout:
            layout = QHBoxLayout(tab_detect)

        # --- 左侧控制面板 ---
        controls_layout = QVBoxLayout()
        controls_layout.setSpacing(8)

        # 1. 「输入源」：识别模式 + 桌面识别才用得到的屏幕选择，合成一张卡片
        #    （原来「识别模式」分组里只有一个下拉框，属于空壳分组，白占一层边框）
        mode_group = QGroupBox("输入源")
        mode_layout = QVBoxLayout()
        mode_layout.setSpacing(6)
        self.detect_mode_combo = QComboBox()
        self.detect_mode_combo.addItems(["📂 图片/视频识别", "📹 摄像头识别", "🖥️ 桌面识别"])
        # 连接信号到槽函数，用于控制输入源设置的可见性
        self.detect_mode_combo.currentIndexChanged.connect(self.on_detect_mode_changed)
        mode_layout.addWidget(self._field_label("识别模式"))
        mode_layout.addWidget(self.detect_mode_combo)

        # 屏幕选择：用无边框 QWidget 包着，便于整块显隐，同时不与卡片边框重叠
        self.screen_group = QWidget()
        screen_layout = QVBoxLayout(self.screen_group)
        screen_layout.setContentsMargins(0, 8, 0, 0)
        screen_layout.setSpacing(6)
        self.monitor_combo = QComboBox()
        # 获取屏幕列表
        try:
            with mss() as sct:
                for i, m in enumerate(sct.monitors):
                    if i == 0:
                        self.monitor_combo.addItem(f"全屏拼接 (Index:0)")
                    else:
                        self.monitor_combo.addItem(f"显示器 {i}: {m['width']}x{m['height']}")
            # 默认尝试选中第二个选项（通常是主显示器 Index 1）
            if self.monitor_combo.count() > 1:
                self.monitor_combo.setCurrentIndex(1)
        except Exception as e:
            self.monitor_combo.addItem("无法检测屏幕")
            print(f"Monitor detect error: {e}")

        screen_layout.addWidget(self._field_label("截取屏幕"))
        screen_layout.addWidget(self.monitor_combo)
        self.screen_group.setLayout(screen_layout)

        # 默认隐藏输入源设置，只有在选择桌面识别时才显示
        self.screen_group.hide()
        mode_layout.addWidget(self.screen_group)
        mode_group.setLayout(mode_layout)

        # 2. 模型设置（分组标题已经说明是「推理模型」，不再重复一个「选择模型」标签）
        model_group = QGroupBox("推理模型")
        model_layout = QVBoxLayout()
        model_layout.setSpacing(6)
        self.det_model_combo = QComboBox()
        self.det_model_combo.addItems(["yolov8n.pt", "yolov8s.pt", "自定义..."])
        self.det_model_combo.currentTextChanged.connect(self.select_detect_model)
        model_layout.addWidget(self.det_model_combo)
        model_group.setLayout(model_layout)

        # 3. 参数调整
        param_group = QGroupBox("参数调整")
        param_layout = QFormLayout()
        
        self.conf_label = QLabel("置信度: 0.40")
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(1, 99)
        self.conf_slider.setValue(40)
        self.conf_slider.valueChanged.connect(self.update_detect_params)

        self.iou_label = QLabel("IoU 阈值: 0.45")
        self.iou_slider = QSlider(Qt.Orientation.Horizontal)
        self.iou_slider.setRange(1, 99)
        self.iou_slider.setValue(45)
        self.iou_slider.valueChanged.connect(self.update_detect_params)

        # 跨类别 NMS：同一目标被多类同时识别时只保留 conf 最高的，避免重复框
        self.agnostic_nms_check = QCheckBox("跨类别去重 (NMS)")
        self.agnostic_nms_check.setChecked(True)
        self.agnostic_nms_check.setToolTip(
            "关闭时只对同类框去重；开启后跨类也去重（推荐）\n"
            "适合 25 类虫情这种类别间视觉重叠严重的场景"
        )
        self.agnostic_nms_check.stateChanged.connect(self.update_detect_params)

        param_layout.addRow(self.conf_label, self.conf_slider)
        param_layout.addRow(self.iou_label, self.iou_slider)
        param_layout.addRow("", self.agnostic_nms_check)
        param_group.setLayout(param_layout)

        # 4. 功能按钮（主次分明：开始识别=主操作，停止=危险，其余=次要）
        btn_group = QGroupBox("功能控制")
        btn_layout = QVBoxLayout()
        btn_layout.setSpacing(8)
        
        # 选择图片文件夹按钮（文件夹内批量浏览识别）
        self.btn_select_folder = QPushButton("📂 选择图片文件夹")
        self.btn_select_folder.clicked.connect(self.load_image_folder)

        # 选择识别文件按钮
        self.btn_select_file = QPushButton("📁 选择识别文件")
        self.btn_select_file.clicked.connect(self.open_image)
        
        # 开始和停止按钮
        self.btn_start = QPushButton("▶ 开始识别")
        set_variant(self.btn_start, "primary")
        self.btn_start.clicked.connect(self.start_detection)
        self.btn_stop = QPushButton("⏹ 停止识别")
        set_variant(self.btn_stop, "danger")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_detection)
        
        # 保存结果按钮
        self.btn_save_result = QPushButton("💾 保存结果")
        self.btn_save_result.clicked.connect(self.save_detection_result)
        self.btn_save_result.setEnabled(False)  # 初始禁用，检测完成后启用
        
        btn_layout.addWidget(self.btn_select_folder)
        btn_layout.addWidget(self.btn_select_file)
        btn_layout.addWidget(self.btn_start)
        btn_layout.addWidget(self.btn_stop)
        btn_layout.addWidget(self.btn_save_result)
        
        # 视频播放控制按钮（初始隐藏）
        video_controls_group = QGroupBox("视频控制")
        video_controls_layout = QVBoxLayout()
        
        # 播放控制按钮行
        playback_controls = QHBoxLayout()
        self.btn_rewind = QPushButton("⏪ 后退")
        set_variant(self.btn_rewind, "ghost")
        self.btn_rewind.clicked.connect(self.rewind_video)
        self.btn_play_pause = QPushButton("⏯ 暂停")
        set_variant(self.btn_play_pause, "ghost")
        self.btn_play_pause.clicked.connect(self.toggle_video_pause)
        self.btn_forward = QPushButton("⏩ 快进")
        set_variant(self.btn_forward, "ghost")
        self.btn_forward.clicked.connect(self.forward_video)
        
        playback_controls.addWidget(self.btn_rewind)
        playback_controls.addWidget(self.btn_play_pause)
        playback_controls.addWidget(self.btn_forward)
        video_controls_layout.addLayout(playback_controls)
        
        # 播放速度控制
        speed_layout = QHBoxLayout()
        speed_layout.addWidget(QLabel("播放速度:"))
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(1, 30)  # 0.1x到3.0x
        self.speed_slider.setValue(10)  # 默认1.0x
        self.speed_slider.valueChanged.connect(self.change_video_speed)
        self.speed_label = QLabel("1.0x")
        
        speed_layout.addWidget(self.speed_slider)
        speed_layout.addWidget(self.speed_label)
        video_controls_layout.addLayout(speed_layout)
        
        video_controls_group.setLayout(video_controls_layout)
        video_controls_group.hide()  # 初始隐藏
        
        # 将视频控制组添加到功能按钮布局
        btn_layout.addWidget(video_controls_group)
        
        # 保存视频控制组引用
        self.video_controls_group = video_controls_group
        
        btn_group.setLayout(btn_layout)

        # 5.5 文件夹图片列表（批量识别时点击切换，类似标注页）
        folder_group = QGroupBox("📂 图片文件夹")
        folder_layout = QVBoxLayout()
        nav_layout = QHBoxLayout()
        self.btn_prev_img = QPushButton("◀ 上一张")
        set_variant(self.btn_prev_img, "ghost")
        self.btn_prev_img.setEnabled(False)
        self.btn_prev_img.clicked.connect(self.show_prev_image)
        self.folder_progress_label = QLabel("未加载")
        self.folder_progress_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.btn_next_img = QPushButton("下一张 ▶")
        set_variant(self.btn_next_img, "ghost")
        self.btn_next_img.setEnabled(False)
        self.btn_next_img.clicked.connect(self.show_next_image)
        nav_layout.addWidget(self.btn_prev_img)
        nav_layout.addWidget(self.folder_progress_label, 1)
        nav_layout.addWidget(self.btn_next_img)
        folder_layout.addLayout(nav_layout)

        self.img_list = QListWidget()
        self.img_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.img_list.itemClicked.connect(self.on_folder_image_clicked)
        self.img_list.setMinimumHeight(64)
        folder_layout.addWidget(self.img_list)
        folder_group.setLayout(folder_layout)

        # 6. 数据表格
        data_group = QGroupBox("实时结果")
        data_layout = QVBoxLayout()
        self.result_table = QTableWidget()
        self.result_table.setColumnCount(3)
        self.result_table.setHorizontalHeaderLabels(["类别", "置信度", "坐标"])
        self.result_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.result_table.verticalHeader().setVisible(False)
        self.result_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        data_layout.addWidget(self.result_table)
        data_group.setLayout(data_layout)

        # screen_group 已经并进「输入源」卡片，不再单独占一层
        controls_layout.addWidget(mode_group)
        controls_layout.addWidget(model_group)
        controls_layout.addWidget(param_group)
        controls_layout.addWidget(btn_group)
        controls_layout.addWidget(folder_group)
        controls_layout.addWidget(data_group)

        # 将左侧面板添加到主布局
        left_widget = QWidget()
        left_widget.setLayout(controls_layout)
        left_widget.setFixedWidth(320)
        layout.addWidget(left_widget)

        # --- 右侧显示区域（图片 + 识别等待遮罩层叠加） ---
        # 关键：所有控件构造时显式传 parent，不依赖 addWidget 的隐式 reparent
        #（PyQt6 下布局未安装完成的时序会让 addWidget 不挂父链，导致整块不可见）
        # 图片与遮罩先叠在一层上，整层再套「比例框」—— 显示框会锁成图片的宽高比，
        # 图片正好铺满，不会在两侧留出画布底色的空条。
        self._display_stack = QWidget(tab_detect)
        _disp_grid = QGridLayout(self._display_stack)
        _disp_grid.setContentsMargins(0, 0, 0, 0)
        self.image_label = ZoomableImageLabel(self._display_stack)
        self.image_label.setText("等待输入...\n(若桌面识别无限放大，请在左上角切换屏幕)")
        _disp_grid.addWidget(self.image_label, 0, 0)
        # 等待动画遮罩：与图片同格重叠，默认隐藏
        self.loading_overlay = LoadingOverlay(self._display_stack)
        _disp_grid.addWidget(self.loading_overlay, 0, 0)
        self.loading_overlay.hide()

        self.image_frame = AspectRatioFrame(self._display_stack,
                                            ratio=DEFAULT_IMAGE_RATIO,
                                            parent=tab_detect)
        self._display_container = self.image_frame   # 兼容既有名字
        self.image_label.set_size_callback(
            lambda iw, ih: self.image_frame.set_ratio(iw / max(1, ih)))
        layout.addWidget(self.image_frame, 1)

        # 支持左右方向键切换文件夹图片（与标注页习惯一致；仅文件夹模式生效）
        self.image_label.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        _orig_key_event = self.image_label.keyPressEvent

        def _folder_arrow_key(event):
            if self.folder_images and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                if self._stream_busy() or self._closing or self._stopping:
                    event.accept()
                    return
                if event.key() == Qt.Key.Key_Left:
                    self.show_prev_image()
                else:
                    self.show_next_image()
                event.accept()
                return
            _orig_key_event(event)

        self.image_label.keyPressEvent = _folder_arrow_key

        # 恢复上次的模型 / 阈值 / 文件夹（避免每次启动重新选择）
        self._restore_settings()

    # ================= 参数持久化 =================

    def _restore_settings(self):
        """从本地配置恢复上次的识别模式、模型、阈值与文件夹"""
        s = self._saved
        if not s:
            return

        # 1) 重建自定义模型下拉历史（跳过已失效的路径）
        try:
            for entry in (s.get("custom_models") or []):
                try:
                    name, path = entry[0], entry[1]
                except Exception:
                    continue
                if not path or not Path(path).exists():
                    continue
                already = any(
                    self.det_model_combo.itemText(i) == name
                    for i in range(self.det_model_combo.count())
                )
                if not already:
                    self.det_model_combo.addItem(name, path)
        except Exception as e:
            print(f"[settings] 恢复模型列表失败: {e}")

        # 2) 选中上次的模型（blockSignals 避免触发文件对话框 / 重复加载）
        want_path = s.get("model_path")
        # 换电脑/挪目录后旧路径可能已失效，失效就别再显示
        if want_path and Path(str(want_path)).name != str(want_path) \
                and not Path(str(want_path)).exists():
            want_path = None
        if want_path:
            self.det_model_combo.blockSignals(True)
            want_name = Path(str(want_path)).name
            target = -1
            for i in range(self.det_model_combo.count()):
                if self.det_model_combo.itemText(i) == "自定义...":
                    continue
                data = self.det_model_combo.itemData(i) or self.det_model_combo.itemText(i)
                # 自定义模型按完整路径匹配；内置模型允许裸名 <-> 绝对路径互相匹配
                if data == want_path or (i < 2 and self.det_model_combo.itemText(i) == want_name):
                    target = i
                    break
            if target >= 0:
                self.det_model_combo.setCurrentIndex(target)
            elif Path(str(want_path)).exists():
                self.det_model_combo.addItem(want_name, str(want_path))
                self.det_model_combo.setCurrentIndex(self.det_model_combo.count() - 1)
            self.det_model_combo.blockSignals(False)
            self.model_path = want_path

        # 3) 识别模式（会自动联动"输入源设置"的显隐）
        try:
            mode = int(s.get("mode", 0))
            if 0 <= mode < self.detect_mode_combo.count():
                self.detect_mode_combo.setCurrentIndex(mode)
        except Exception:
            pass

        # 4) 阈值 / NMS / 播放速度
        for slider, key, default in (
            (self.conf_slider, "conf", 40),
            (self.iou_slider, "iou", 45),
            (self.speed_slider, "speed", 10),
        ):
            try:
                slider.setValue(int(s.get(key, default)))
            except Exception:
                pass
        try:
            self.agnostic_nms_check.setChecked(bool(s.get("agnostic_nms", True)))
        except Exception:
            pass
        self.update_detect_params()   # 同步标签文案 + self.agnostic_nms
        self.change_video_speed()     # 同步播放速度文案

        # 5) 截取屏幕
        try:
            mon = int(s.get("monitor_index", 1))
            if 0 <= mon < self.monitor_combo.count():
                self.monitor_combo.setCurrentIndex(mon)
        except Exception:
            pass

        # 6) 上次的文件夹 / 文件：只恢复列表与当前位置，不自动推理（避免启动卡顿）
        self.current_folder = s.get("last_folder") or None
        last_file = s.get("last_file") or None
        restored = False

        if self.current_folder and Path(self.current_folder).is_dir():
            files = sorted(
                p for p in Path(self.current_folder).iterdir()
                if p.is_file() and p.suffix.lower() in
                ('.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff')
            )
            if files:
                self.folder_images = [str(p) for p in files]
                self.img_list.clear()
                self.img_list.addItems(
                    [f"{i + 1:02d}  {p.name}" for i, p in enumerate(files)]
                )
                idx = 0
                if last_file in self.folder_images:
                    idx = self.folder_images.index(last_file)
                else:
                    try:
                        idx = max(0, min(int(s.get("folder_index", 0)), len(files) - 1))
                    except Exception:
                        idx = 0
                self.folder_index = idx
                self.current_file = self.folder_images[idx]
                self.img_list.setCurrentRow(idx)
                self._update_folder_nav()
                self.image_label.setText(
                    f"已恢复上次文件夹 ({idx + 1}/{len(files)})\n"
                    f"{Path(self.current_file).name}\n"
                    f"点击「▶ 开始识别」，或用 ◀ ▶ / 方向键切换图片"
                )
                restored = True

        # 文件夹不可用时，退回恢复上次的单个文件（仅预览，不推理）
        if not restored and last_file and Path(last_file).is_file():
            self.current_file = last_file
            ext = Path(last_file).suffix.lower()
            img = imread_unicode(last_file) if ext in (
                '.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'
            ) else None
            if img is not None:
                self.image_label.set_image(img, detections=[])
            else:
                self.image_label.setText(
                    f"已恢复上次文件: {Path(last_file).name}\n点击「▶ 开始识别」"
                )

    def save_settings(self):
        """把当前模型 / 参数 / 文件夹写入本地配置（关键操作后与退出时调用）"""
        try:
            custom_models = []
            # 前两项是内置模型、第三项是「自定义...」占位，只记录用户后来添加的模型
            for i in range(2, self.det_model_combo.count()):
                text = self.det_model_combo.itemText(i)
                if text == "自定义...":
                    continue
                data = self.det_model_combo.itemData(i) or text
                if Path(str(data)).exists():
                    custom_models.append([text, str(data)])
        except Exception:
            custom_models = []

        set_section("detection", {
            "mode": self.detect_mode_combo.currentIndex(),
            "model_path": self.model_path,
            "conf": self.conf_slider.value(),
            "iou": self.iou_slider.value(),
            "agnostic_nms": self.agnostic_nms_check.isChecked(),
            "speed": self.speed_slider.value(),
            "monitor_index": self.monitor_combo.currentIndex(),
            "custom_models": custom_models,
            "last_folder": self.current_folder or "",
            "last_file": self.current_file or "",
            "folder_index": self.folder_index,
        })

    def select_detect_model(self, text):
        """切换模型逻辑"""
        if self._closing or self._stopping or self._stream_busy() or self._infer_busy_hint():
            return
        if text == "自定义...":
            fname, _ = QFileDialog.getOpenFileName(self.parent, '选择模型', '.', "YOLO Model (*.pt)")
            if fname:
                # 将路径保存到 itemData，显示只显示文件名
                display_name = Path(fname).name
                
                # 检查是否已经存在相同文件名的模型
                existing_idx = -1
                for i in range(self.det_model_combo.count()):
                    if i < 2:  # 跳过前两个默认模型
                        continue
                    if self.det_model_combo.itemText(i) == display_name:
                        existing_idx = i
                        break
                
                if existing_idx != -1:
                    # 如果已存在，直接选中
                    self.det_model_combo.setCurrentIndex(existing_idx)
                else:
                    # 如果不存在，添加新选项
                    self.det_model_combo.addItem(display_name, fname)
                    self.det_model_combo.setCurrentIndex(self.det_model_combo.count() - 1)
                
                # 立即加载自定义模型，避免后续路径问题
                self.model_path = fname
                
                # 加载模型 (显示忙碌光标)
                QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
                try:
                    print(f"Loading model: {self.model_path}")
                    self.model = YOLO(self.model_path)
                    # 如果线程正在运行，实时更新线程中的模型
                    if self.video_thread and self.video_thread.isRunning():
                        self.video_thread.set_model(self.model)
                    self.save_settings()  # 记住这次选的模型
                except Exception as e:
                    QMessageBox.critical(self.parent, "错误", f"模型加载失败: {e}\n请确认文件存在且格式正确。")
                    self.det_model_combo.setCurrentIndex(0)
                    self.model = None
                finally:
                    QApplication.restoreOverrideCursor()
                return
            else:
                # 如果用户取消选择，保持当前选项
                return
        
        # 获取模型路径
        idx = self.det_model_combo.currentIndex()
        full_path = self.det_model_combo.itemData(idx)
        self.model_path = full_path if full_path else text

        # 加载模型 (显示忙碌光标)
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            print(f"Loading model: {self.model_path}")
            self.model = YOLO(self.model_path)
            # 如果线程正在运行，实时更新线程中的模型
            if self.video_thread and self.video_thread.isRunning():
                self.video_thread.set_model(self.model)
            self.save_settings()  # 记住这次选的模型
        except Exception as e:
            QMessageBox.critical(self.parent, "错误", f"模型加载失败: {e}\n请确认文件存在且格式正确。")
            self.det_model_combo.setCurrentIndex(0)
        finally:
            QApplication.restoreOverrideCursor()

    def update_detect_params(self):
        conf = self.conf_slider.value() / 100.0
        iou = self.iou_slider.value() / 100.0
        self.conf_label.setText(f"置信度: {conf:.2f}")
        self.iou_label.setText(f"IoU 阈值: {iou:.2f}")

        # 跨类别 NMS 开关状态
        agnostic_nms = self.agnostic_nms_check.isChecked()
        self.agnostic_nms = agnostic_nms  # 同步给单帧/图片识别路径使用

        # 实时更新运行中线程的参数
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.set_params(conf, iou, agnostic_nms=agnostic_nms)
        if self.video_player_thread and self.video_player_thread.isRunning():
            self.video_player_thread.set_params(conf, iou, agnostic_nms=agnostic_nms)

        # 参数记忆：只写内存不落盘（滑块拖动会高频触发），退出时统一保存
        set_section("detection", {
            "conf": self.conf_slider.value(),
            "iou": self.iou_slider.value(),
            "agnostic_nms": agnostic_nms,
        }, flush=False)


    def update_table_data(self, detections):
        self.result_table.setRowCount(0)
        self.result_table.setRowCount(len(detections))
        for i, det in enumerate(detections):
            item_cls = QTableWidgetItem(det['class'])
            item_cls.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.result_table.setItem(i, 0, item_cls)

            conf_val = f"{det['conf']:.2%}"
            item_conf = QTableWidgetItem(conf_val)
            item_conf.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            item_conf.setForeground(QColor(theme.OK if det['conf'] > 0.7 else theme.WARN))
            self.result_table.setItem(i, 1, item_conf)

            box = det['box']
            coord_str = f"({int(box[0])}, {int(box[1])})"
            item_coord = QTableWidgetItem(coord_str)
            item_coord.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.result_table.setItem(i, 2, item_coord)

    def _infer_busy_hint(self):
        """后台单图推理进行中时提示并返回 True（用于并发保护）"""
        if self._infer_worker is not None:
            QMessageBox.information(self.parent, "提示", "图片识别正在进行，请稍候…")
            return True
        return False

    def _stream_busy(self):
        """统一拦截按钮、快捷键或直接调用造成的并发推理。"""
        return self.is_running or any(
            thread is not None and thread.isRunning()
            for thread in (self.video_thread, self.video_player_thread)
        )

    def _can_start_stream(self):
        return not (self._closing or self._stopping or self._stream_busy()
                    or self._infer_busy_hint())

    def start_detection(self):
        """根据选择的模式开始识别"""
        if self._closing or self._stopping or self._stream_busy():
            return
        mode = self.detect_mode_combo.currentIndex()
        
        if mode == 0:  # 图片识别
            self.process_image_file()
        elif mode == 1:  # 摄像头识别
            if self._infer_busy_hint(): return
            self.start_camera()
        elif mode == 2:  # 桌面识别
            if self._infer_busy_hint(): return
            self.start_screen()
    
    def load_image_folder(self):
        """选择文件夹：列出其中全部图片并自动识别第一张"""
        if self._closing or self._stopping or self._stream_busy():
            return
        if self._infer_busy_hint():
            return
        start_dir = "."
        if self.current_file:
            start_dir = str(Path(self.current_file).parent)
        folder = QFileDialog.getExistingDirectory(self.parent, '选择图片文件夹', start_dir)
        if not folder:
            return
        files = sorted(
            p for p in Path(folder).iterdir()
            if p.is_file() and p.suffix.lower() in
            ('.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff')
        )
        self.current_folder = folder  # 记住这次选的文件夹
        self.folder_images = [str(p) for p in files]
        self.folder_index = -1
        self.img_list.clear()
        self.img_list.addItems([f"{i + 1:02d}  {p.name}" for i, p in enumerate(files)])
        if not files:
            self._update_folder_nav()
            self.save_settings()
            QMessageBox.information(self.parent, "提示", "该文件夹下没有找到支持的图片")
            return
        self.show_folder_image(0)
        self.save_settings()

    def on_folder_image_clicked(self, item):
        """点击文件夹图片列表 -> 识别该图"""
        row = self.img_list.row(item)
        if row != self.folder_index:
            self.show_folder_image(row)

    def show_folder_image(self, index):
        """识别并显示文件夹中的第 index 张图片（复用单图识别全流程）"""
        if self._closing or self._stopping or self._stream_busy():
            return
        if not self.folder_images or not (0 <= index < len(self.folder_images)):
            return
        if not self.model:
            QMessageBox.information(self.parent, "提示", "请先在「推理模型」中选择并加载模型")
            return
        self.folder_index = index
        self.current_file = self.folder_images[index]
        self.current_file_type = 'image'
        self.img_list.setCurrentRow(index)
        self._update_folder_nav()
        self.process_image_file()      # 后台推理，结果通过信号回到主线程
        self.image_label.setFocus()    # 让方向键焦点回到图片区
        self.save_settings()           # 记住当前浏览到第几张（下次从这里继续）

    def show_prev_image(self):
        if self.folder_images and self.folder_index > 0:
            self.show_folder_image(self.folder_index - 1)

    def show_next_image(self):
        if self.folder_images and self.folder_index < len(self.folder_images) - 1:
            self.show_folder_image(self.folder_index + 1)

    def _update_folder_nav(self):
        """刷新上一张/下一张可用状态与当前序号"""
        n = len(self.folder_images)
        self.btn_prev_img.setEnabled(self.folder_index > 0)
        self.btn_next_img.setEnabled(0 <= self.folder_index < n - 1)
        self.folder_progress_label.setText(
            f"{self.folder_index + 1} / {n}" if n else "未加载"
        )

    def open_image(self):
        if self._closing or self._stopping or self._stream_busy():
            return
        if self._infer_busy_hint():
            return
        self.stop_detection()
        # 修改文件选择对话框，支持图片和MP4视频文件
        fname, _ = QFileDialog.getOpenFileName(self.parent, '选择图片或视频', '.', "媒体文件 (*.png *.jpg *.jpeg *.mp4)")
        if fname:
            self.current_file = fname
            file_name = Path(fname).name

            # 与文件夹模式联动：单文件若在文件夹列表中则定位，否则退出文件夹模式
            if fname in self.folder_images:
                self.folder_index = self.folder_images.index(fname)
                self.img_list.setCurrentRow(self.folder_index)
                self._update_folder_nav()
            else:
                self.folder_images = []
                self.folder_index = -1
                self.current_folder = None
                self.img_list.clear()
                self._update_folder_nav()
            
            # 判断文件类型
            import os
            _, ext = os.path.splitext(self.current_file)
            ext = ext.lower()
            
            # 如果是图片文件，直接显示预览
            if ext in ['.png', '.jpg', '.jpeg']:
                img = imread_unicode(self.current_file)
                if img is not None:
                    self.image_label.set_image(img, detections=[])
                else:
                    self.image_label.clear_image()
                    self.image_label.setText(f"图片预览失败: {file_name}")
            # 如果是视频文件，显示文本提示
            elif ext == '.mp4':
                self.image_label.setText(f"已选择视频: {file_name}\n点击'开始识别'进行播放")
            else:
                self.image_label.setText(f"已选择文件: {file_name}")

            self.save_settings()  # 记住这次选的文件 / 文件夹

    def process_image_file(self):
        """处理当前选择的图片/视频文件（图片改为后台线程推理 + 等待动画）"""
        if self._closing or self._stopping or self._stream_busy():
            return
        if not self.current_file:
            QMessageBox.information(self.parent, "提示", "请先选择要识别的文件")
            return

        # 判断文件类型
        ext = Path(self.current_file).suffix.lower()

        # 视频文件仍走播放线程
        if ext == '.mp4':
            self.open_video(self.current_file)
            return

        # 图片文件：确保模型已加载
        if not self.model:
            self.select_detect_model(self.model_path)
            if not self.model:
                QMessageBox.information(self.parent, "提示", "请先在「推理模型」中选择并加载模型")
                return
        self._start_image_inference(self.current_file)

    # ================= 后台推理 + 等待动画 =================

    def _start_image_inference(self, path):
        """启动一张图片的后台推理；若上一张仍在推理，只记住最新请求自动续跑"""
        if self._closing or self._stopping or self._stream_busy():
            return
        if self._infer_worker is not None:
            if path == getattr(self._infer_worker, 'img_path', None):
                return
            self._pending_infer_path = path
            return

        conf = self.conf_slider.value() / 100.0
        iou = self.iou_slider.value() / 100.0
        self._pending_infer_path = None

        # 遮罩文案：文件夹模式带序号
        name = Path(path).name
        sub = name
        if path in self.folder_images:
            idx = self.folder_images.index(path)
            sub = f"{idx + 1} / {len(self.folder_images)}  ·  {name}"
        self.loading_overlay.start_loading("正在识别…", sub)

        worker = InferenceWorker(self.model, path, conf, iou, self.agnostic_nms)
        self._infer_worker = worker
        # stop() 后 Qt 队列里仍可能有旧信号；按线程身份过滤，避免污染新会话。
        worker.progress.connect(lambda pct, stage: self._on_infer_progress(pct, stage)
                                if self._accept_infer_result(worker) else None)
        worker.done.connect(lambda frame, detections: self._on_infer_done(frame, detections)
                            if self._accept_infer_result(worker) else None)
        worker.failed.connect(lambda msg: self._on_infer_failed(msg)
                              if self._accept_infer_result(worker) else None)
        worker.finished.connect(lambda: self._on_infer_thread_finished(worker))
        self._set_ui_running(False)
        worker.start()

    def _accept_infer_result(self, worker):
        return (worker is self._infer_worker and not self._closing
                and not self._stopping)

    def _on_infer_progress(self, pct, stage):
        self.loading_overlay.set_target(pct, stage)

    def _on_infer_done(self, annotated_frame, detections):
        """推理成功：主线程更新结果"""
        self.image_label.set_image(annotated_frame, detections=detections)
        self.update_table_data(detections)
        self.latest_frame = annotated_frame
        self.latest_detections = detections
        self.current_file_type = 'image'
        self._update_save_button_state()

    def _on_infer_failed(self, msg):
        self.image_label.clear_image()
        self.image_label.setText(msg)

    def _on_infer_thread_finished(self, worker):
        """线程收尾：清理引用；有排队请求则自动续跑，否则关闭遮罩"""
        if worker is not self._infer_worker:
            return
        self._infer_worker = None
        worker.deleteLater()
        if self._closing or self._stopping:
            self._pending_infer_path = None
        if self._pending_infer_path:
            path, self._pending_infer_path = self._pending_infer_path, None
            self._start_image_inference(path)
        else:
            self.loading_overlay.finish_loading()
            self._set_ui_running(False)

    def open_video(self, fname):
        """打开并处理视频文件"""
        if not self._can_start_stream():
            return
        # 确保模型已加载
        if not self.model:
            self.select_detect_model(self.det_model_combo.currentText())
            if self.model is None:
                return
        
        # 显示处理中状态
        self.image_label.setText("视频处理中...")
        
        # 检查视频文件是否可打开
        cap = cv2.VideoCapture(fname)
        if not cap.isOpened():
            self.image_label.setText("视频文件打开失败")
            return
        cap.release()
        
        # 设置UI为运行状态
        self._set_ui_running(True)
        
        # 创建并启动视频播放线程
        self.video_player_thread = VideoPlayerThread(fname, self.model)
        
        # 设置检测参数
        conf = self.conf_slider.value() / 100.0
        iou = self.iou_slider.value() / 100.0
        self.video_player_thread.set_params(conf, iou, agnostic_nms=self.agnostic_nms)
        
        # 设置播放速度
        speed_value = self.speed_slider.value() / 10.0
        self.video_player_thread.set_speed(speed_value)
        
        # 连接信号
        thread = self.video_player_thread
        thread.change_pixmap_signal.connect(
            lambda frame, detections: self._on_stream_frame(thread, 'video', frame, detections))
        thread.finished.connect(lambda: self.video_playback_finished(thread))
        
        # 启动线程
        self.video_player_thread.start()
        
        # 显示视频控制按钮
        self.show_video_controls(True)
    
    def video_playback_finished(self, thread):
        """视频播放完成后的处理"""
        if thread is not self.video_player_thread:
            return
        self.video_player_thread = None
        thread.deleteLater()
        # 隐藏视频控制按钮
        self.show_video_controls(False)
        
        # 只有当视频正常播放完毕（而不是手动暂停）时，才显示完成信息
        if self.is_running:
            self.image_label.setText("视频识别完成")
            self._set_ui_running(False)

    def _start_video_thread(self, source_type):
        """启动视频线程的通用方法"""
        if not self._can_start_stream():
            return
        
        # 确保模型已加载
        if self.model is None:
            self.select_detect_model(self.det_model_combo.currentText())
            # 如果自动加载失败（可能是没文件），终止启动
            if self.model is None:
                return 

        self._set_ui_running(True)

        self.video_thread = VideoThread(source_type=source_type)
        # 直接传递已加载的模型对象
        self.video_thread.set_model(self.model)
        
        # 传递当前选中的显示器索引
        self.video_thread.set_monitor(self.monitor_combo.currentIndex())
        
        self.video_thread.set_params(self.conf_slider.value() / 100.0,
                                  self.iou_slider.value() / 100.0,
                                  agnostic_nms=self.agnostic_nms_check.isChecked())
        thread = self.video_thread
        thread.change_pixmap_signal.connect(
            lambda frame, detections: self._on_stream_frame(thread, source_type, frame, detections))
        self.video_thread.start()

    def start_camera(self):
        self._start_video_thread('camera')

    def start_screen(self):
        self._start_video_thread('screen')

    def _on_stream_frame(self, thread, source_type, cv_img, detections):
        active = self.video_player_thread if source_type == 'video' else self.video_thread
        if (thread is not active or self._closing or self._stopping
                or not self.is_running):
            return
        self.update_frame(cv_img, detections, source_type)

    def update_frame(self, cv_img, detections, source_type=None):
        if cv_img is None or not cv_img.size: return
        # 视频流：保持用户当前的缩放/平移状态，避免每帧 fit 覆盖用户的视图
        self.image_label.set_image(cv_img, detections=detections, reset_view=False)
        self.update_table_data(detections)
        
        # 更新最新检测结果
        self.latest_frame = cv_img
        self.latest_detections = detections
        self.current_file_type = source_type or (
            'video' if self.video_player_thread is not None
            else getattr(self.video_thread, 'source_type', 'image'))
        # 启用保存按钮
        self._update_save_button_state()

    def stop_detection(self, closing=False):
        """停止所有推理并等待线程结束；关闭期间永久禁止新任务。"""
        self._closing = self._closing or closing
        if self._stopping:
            return
        self._stopping = True
        self._pending_infer_path = None
        # 先移除活动身份，再等待；旧信号即使稍后送达也不会启动下一张。
        worker, self._infer_worker = self._infer_worker, None
        streams = (self.video_player_thread, self.video_thread)
        self.video_player_thread = self.video_thread = None
        try:
            if worker is not None:
                worker.requestInterruption()
                worker.wait()
                worker.deleteLater()
            for thread in streams:
                if thread is not None:
                    thread.stop()
                    thread.deleteLater()
        finally:
            self._stopping = False
            self.loading_overlay.finish_loading()
            self.show_video_controls(False)
            self._set_ui_running(False)

    def on_detect_mode_changed(self, index):
        """当识别模式改变时，控制输入源设置的可见性"""
        # 只有选择桌面识别模式（索引2）时才显示输入源设置
        if index == 2:
            self.screen_group.show()
        else:
            self.screen_group.hide()
    
    def _set_ui_running(self, is_running):
        """统一管理按钮状态"""
        self.is_running = is_running
        image_busy = self._infer_worker is not None
        ready = not (is_running or image_busy or self._closing or self._stopping)
        self.btn_select_file.setEnabled(ready)
        self.btn_select_folder.setEnabled(ready)
        # 文件夹翻页/列表交互运行时禁用，避免与摄像头/视频线程并发
        browse = not (is_running or self._closing or self._stopping)
        self.btn_prev_img.setEnabled(browse and self.folder_index > 0)
        self.btn_next_img.setEnabled(browse and 0 <= self.folder_index < len(self.folder_images) - 1)
        self.img_list.setEnabled(browse)
        self.btn_start.setEnabled(ready)
        self.detect_mode_combo.setEnabled(ready)
        self.monitor_combo.setEnabled(ready)
        self.btn_stop.setEnabled(not self._closing and (is_running or image_busy))
        self.det_model_combo.setEnabled(ready)
        
    def _update_save_button_state(self):
        """更新保存按钮状态"""
        self.btn_save_result.setEnabled(self.latest_frame is not None)
        
    def toggle_video_pause(self):
        """切换视频播放/暂停状态"""
        if self.video_player_thread:
            self.video_player_thread.toggle_pause()
            # 更新按钮文本
            if self.video_player_thread._pause_flag:
                self.btn_play_pause.setText("▶ 继续")
            else:
                self.btn_play_pause.setText("⏯ 暂停")
    
    def forward_video(self):
        """视频快进5秒"""
        if self.video_player_thread:
            self.video_player_thread.fast_forward(5)
    
    def rewind_video(self):
        """视频后退5秒"""
        if self.video_player_thread:
            self.video_player_thread.rewind(5)
    
    def change_video_speed(self):
        """改变视频播放速度"""
        speed_value = self.speed_slider.value() / 10.0  # 转换为0.1x到3.0x
        self.speed_label.setText(f"{speed_value}x")
        if self.video_player_thread:
            self.video_player_thread.set_speed(speed_value)
        # 参数记忆：只写内存不落盘
        set_section("detection", {"speed": self.speed_slider.value()}, flush=False)
    
    def show_video_controls(self, show=True):
        """显示或隐藏视频控制按钮"""
        self.video_controls_group.setVisible(show)
        if show:
            self.btn_play_pause.setText("⏯ 暂停")
        else:
            self.btn_play_pause.setText("⏯ 暂停")
    
    def save_detection_result(self):
        """保存当前检测结果"""
        # 检查latest_frame是否为有效数组
        if self.latest_frame is None or not hasattr(self.latest_frame, 'shape') or self.latest_frame.size == 0:
            QMessageBox.information(self.parent, "提示", "没有可保存的检测结果")
            return
        
        # 根据当前文件类型选择保存方式
        if self.current_file_type == 'image':
            self._save_image_result()
        elif self.current_file_type == 'video':
            self._save_video_result()
        elif self.current_file_type in ('camera', 'screen'):
            self._save_video_current_frame()
        else:
            QMessageBox.information(self.parent, "提示", "当前模式不支持保存结果")
    
    def _save_image_result(self):
        """保存图片检测结果"""
        # 再次检查latest_frame是否有效
        if self.latest_frame is None or not hasattr(self.latest_frame, 'shape') or self.latest_frame.size == 0:
            QMessageBox.information(self.parent, "提示", "没有可保存的检测结果")
            return
        
        # 选择保存路径和格式
        save_path, _ = QFileDialog.getSaveFileName(
            self.parent, 
            "保存检测结果", 
            str(Path.home() / "detection_result.png"), 
            "PNG图片 (*.png);;JPEG图片 (*.jpg);;BMP图片 (*.bmp)"
        )
        
        if not save_path:
            return
        
        # 保存图片
        try:
            # 直接保存BGR格式，因为OpenCV默认使用BGR
            if not imwrite_unicode(save_path, self.latest_frame):
                raise OSError(f"无法写入图片，请检查保存路径及写入权限：{save_path}")
            
            # 如果有检测结果，保存为JSON文件
            if self.latest_detections:
                import json
                json_path = save_path.rsplit('.', 1)[0] + '.json'
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(self.latest_detections, f, ensure_ascii=False, indent=2)
                
            QMessageBox.information(self.parent, "成功", f"检测结果已保存到:\n{save_path}")
        except Exception as e:
            QMessageBox.critical(self.parent, "错误", f"保存图片失败: {str(e)}")
    
    def _save_video_result(self):
        """保存视频检测结果"""
        # 显示保存选项对话框
        save_option = QMessageBox.question(
            self.parent,
            "保存视频结果",
            "请选择保存方式:\n\n" 
            "1. 保存当前帧 (快速)\n" 
            "2. 保存整个视频 (耗时较长)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes
        )
        
        if save_option == QMessageBox.StandardButton.Cancel:
            return
        elif save_option == QMessageBox.StandardButton.Yes:
            # 保存当前帧
            self._save_video_current_frame()
        else:
            # 保存整个视频（TODO：实现完整视频保存）
            QMessageBox.information(self.parent, "提示", "保存整个视频功能正在开发中")
    
    def _save_video_current_frame(self):
        """保存视频当前帧"""
        # 检查latest_frame是否有效
        if self.latest_frame is None or not hasattr(self.latest_frame, 'shape') or self.latest_frame.size == 0:
            QMessageBox.information(self.parent, "提示", "没有可保存的帧")
            return
        
        # 选择保存路径和格式
        save_path, _ = QFileDialog.getSaveFileName(
            self.parent, 
            "保存当前帧", 
            str(Path.home() / "video_frame.png"), 
            "PNG图片 (*.png);;JPEG图片 (*.jpg);;BMP图片 (*.bmp)"
        )
        
        if not save_path:
            return
        
        try:
            # 保存图片
            if not imwrite_unicode(save_path, self.latest_frame):
                raise OSError(f"无法写入图片，请检查保存路径及写入权限：{save_path}")
            
            # 如果有检测结果，保存为JSON文件
            if self.latest_detections:
                import json
                json_path = save_path.rsplit('.', 1)[0] + '.json'
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(self.latest_detections, f, ensure_ascii=False, indent=2)
            
            QMessageBox.information(self.parent, "成功", f"当前帧已保存到:\n{save_path}")
        except Exception as e:
            QMessageBox.critical(self.parent, "错误", f"保存帧失败: {str(e)}")
