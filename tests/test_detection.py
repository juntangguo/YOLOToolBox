"""Offscreen regressions for inference ownership, shutdown and saving."""
import json
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests.support import get_app, isolated_settings

import numpy as np
from PyQt6.QtCore import QEvent, QThread, Qt, pyqtSignal
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QWidget

from core.detection import DetectionModule, VideoPlayerThread
from core.utils import imread_unicode


class ModelStub:
    """A deterministic model that can hold real InferenceWorker threads open."""
    names = {}

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.calls = []
        self.active = 0
        self.max_active = 0

    def __call__(self, frame, **kwargs):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.calls.append(int(frame[0, 0, 0]))
        self.started.set()
        try:
            if not self.release.wait(2):
                raise RuntimeError('test model was not released')
            return [SimpleNamespace(boxes=[], plot=lambda: frame.copy())]
        finally:
            self.active -= 1


class LiveThreadStub(QThread):
    """Emit one queued frame, then stay alive until the module stops us."""
    change_pixmap_signal = pyqtSignal(np.ndarray, list)

    def __init__(self, source_type):
        super().__init__()
        self.source_type = source_type
        self.started_frame = threading.Event()
        self.running = True

    def set_model(self, model):
        self.model = model

    def set_monitor(self, monitor):
        pass

    def set_params(self, *args, **kwargs):
        pass

    def run(self):
        self.change_pixmap_signal.emit(np.full((8, 8, 3), 7, np.uint8), [])
        self.started_frame.set()
        while self.running:
            self.msleep(1)

    def stop(self):
        self.running = False
        self.wait()


class DetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = get_app()

    def setUp(self):
        self.settings = isolated_settings()
        self.directory = self.settings.__enter__()
        self.model = ModelStub()
        self.view = QWidget()
        monitors = SimpleNamespace(monitors=[{'width': 800, 'height': 600}])
        with patch('core.detection.YOLO', return_value=self.model), \
                patch('core.detection.mss') as capture:
            capture.return_value.__enter__.return_value = monitors
            self.module = DetectionModule(self.view)
            self.module.init_ui(self.view)

    def tearDown(self):
        self.model.release.set()
        self.module.stop_detection(closing=True)
        self.app.processEvents()
        self.view.close()
        self.view.deleteLater()
        self.app.processEvents()
        self.settings.__exit__(None, None, None)

    def wait_for_inference(self):
        deadline = time.monotonic() + 3
        while self.module._infer_worker is not None and time.monotonic() < deadline:
            QTest.qWait(5)
        self.assertIsNone(self.module._infer_worker, 'inference did not finish')

    @staticmethod
    def image(value=1):
        return np.full((8, 8, 3), value, dtype=np.uint8)

    def test_failed_image_writes_never_report_success_or_write_json(self):
        self.module.latest_frame = self.image()
        self.module.latest_detections = [{'class': 'object', 'conf': .9, 'box': [0, 0, 1, 1]}]
        for save in (self.module._save_image_result, self.module._save_video_current_frame):
            with self.subTest(save=save.__name__):
                output = self.directory / 'missing-directory' / 'result.png'
                with patch('core.detection.QFileDialog.getSaveFileName', return_value=(str(output), '')), \
                        patch('core.detection.QMessageBox.information') as success, \
                        patch('core.detection.QMessageBox.critical') as error:
                    save()
                success.assert_not_called()
                error.assert_called_once()
                self.assertFalse(output.exists())
                self.assertFalse(output.with_suffix('.json').exists())

    def test_successful_image_and_frame_writes_keep_image_and_json(self):
        self.module.latest_frame = self.image(9)
        self.module.latest_detections = [{'class': 'object', 'conf': .9, 'box': [0, 0, 1, 1]}]
        for save in (self.module._save_image_result, self.module._save_video_current_frame):
            with self.subTest(save=save.__name__):
                output = self.directory / (save.__name__ + '.png')
                with patch('core.detection.QFileDialog.getSaveFileName', return_value=(str(output), '')), \
                        patch('core.detection.QMessageBox.information') as success:
                    save()
                success.assert_called_once()
                np.testing.assert_array_equal(imread_unicode(output), self.module.latest_frame)
                self.assertEqual(json.loads(output.with_suffix('.json').read_text(encoding='utf-8')),
                                 self.module.latest_detections)

    def test_close_waits_for_image_worker_and_discards_queued_results(self):
        self.model.release.clear()
        with patch('core.detection.imread_unicode', return_value=self.image()):
            self.module._start_image_inference('first.png')
            worker = self.module._infer_worker
            self.assertTrue(self.model.started.wait(1))
            self.module._start_image_inference('queued.png')
            release = threading.Timer(.04, self.model.release.set)
            release.start()
            try:
                self.module.stop_detection(closing=True)
            finally:
                self.model.release.set()
                release.join()
            self.assertFalse(worker.isRunning())
            self.assertIsNone(self.module._pending_infer_path)
            self.app.processEvents()
            self.module._start_image_inference('after-close.png')
            self.app.processEvents()
        self.assertIsNone(self.module._infer_worker)
        self.assertIsNone(self.module.latest_frame)
        self.assertIsNone(self.module.image_label.qt_pixmap)
        self.assertEqual(self.model.calls, [1])

    def test_stop_then_restart_ignores_old_finished_and_result_signals(self):
        self.model.release.clear()
        with patch('core.detection.imread_unicode', side_effect=lambda path: self.image(1 if path == 'old.png' else 2)):
            self.module._start_image_inference('old.png')
            self.assertTrue(self.model.started.wait(1))
            self.module._start_image_inference('discarded.png')
            self.model.release.set()
            self.module.stop_detection()
            # No event pumping before restart: old done/finished callbacks remain queued.
            self.module._start_image_inference('new.png')
            self.wait_for_inference()
        self.assertEqual(self.model.calls, [1, 2])
        self.assertEqual(int(self.module.latest_frame[0, 0, 0]), 2)
        self.assertEqual(self.model.max_active, 1)

    def test_stop_preserves_an_already_completed_result(self):
        with patch('core.detection.imread_unicode', return_value=self.image(4)):
            self.module._start_image_inference('complete.png')
            self.wait_for_inference()
        self.module.stop_detection()
        self.assertFalse(self.module.is_running)
        self.assertIsNone(self.module._infer_worker)
        self.assertTrue(self.module.btn_save_result.isEnabled())
        self.assertEqual(self.module.current_file_type, 'image')
        np.testing.assert_array_equal(self.module.latest_frame, self.image(4))

    def test_picture_queue_runs_only_the_latest_request_serially(self):
        self.model.release.clear()
        values = {'first.png': 1, 'skip.png': 2, 'last.png': 3}
        with patch('core.detection.imread_unicode', side_effect=lambda path: self.image(values[path])):
            self.module._start_image_inference('first.png')
            self.assertTrue(self.model.started.wait(1))
            self.module._start_image_inference('skip.png')
            self.module._start_image_inference('last.png')
            self.model.release.set()
            self.wait_for_inference()
        self.assertEqual(self.model.calls, [1, 3])
        self.assertEqual(self.model.max_active, 1)
        self.assertEqual(int(self.module.latest_frame[0, 0, 0]), 3)

    def test_all_stream_entry_points_are_blocked_during_image_inference(self):
        self.model.release.clear()
        with patch('core.detection.imread_unicode', return_value=self.image()), \
                patch('core.detection.QMessageBox.information'), \
                patch('core.detection.VideoThread') as live, \
                patch('core.detection.VideoPlayerThread') as video:
            self.module._start_image_inference('first.png')
            self.assertTrue(self.model.started.wait(1))
            self.module.start_camera()
            self.module.start_screen()
            self.module.open_video('video.mp4')
            live.assert_not_called()
            video.assert_not_called()
            self.model.release.set()
            self.wait_for_inference()

    def test_keyboard_and_direct_image_entries_cannot_bypass_stream_lock(self):
        self.module.folder_images = ['first.png', 'second.png']
        self.module.folder_index = 0
        self.module.current_file = 'first.png'
        self.module._set_ui_running(True)
        with patch('core.detection.InferenceWorker') as worker, \
                patch('core.detection.VideoThread') as live, \
                patch('core.detection.VideoPlayerThread') as video:
            event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier)
            self.module.image_label.keyPressEvent(event)
            self.module.show_folder_image(1)
            self.module.process_image_file()
            self.module._start_image_inference('second.png')
            self.module.start_camera()
            self.module.open_video('video.mp4')
        worker.assert_not_called()
        live.assert_not_called()
        video.assert_not_called()
        self.assertEqual(self.module.current_file, 'first.png')
        self.assertEqual(self.module.folder_index, 0)

    def test_stopped_live_thread_cannot_deliver_queued_frames(self):
        with patch('core.detection.VideoThread', LiveThreadStub):
            self.module.start_camera()
            thread = self.module.video_thread
            self.assertTrue(thread.started_frame.wait(1))
            self.module.stop_detection()
            self.app.processEvents()
        self.assertIsNone(self.module.latest_frame)
        self.assertIsNone(self.module.video_thread)

    def test_camera_and_screen_frames_use_current_frame_save(self):
        for source in ('camera', 'screen'):
            with self.subTest(source=source):
                thread = SimpleNamespace(source_type=source)
                self.module.video_thread = thread
                self.module._set_ui_running(True)
                self.module._on_stream_frame(thread, source, self.image(), [])
                self.assertEqual(self.module.current_file_type, source)
                self.assertTrue(self.module.btn_save_result.isEnabled())
                with patch.object(self.module, '_save_video_current_frame') as save:
                    self.module.save_detection_result()
                save.assert_called_once()
                self.module.video_thread = None

    def test_video_threshold_and_nms_changes_reach_running_player(self):
        player = VideoPlayerThread('unused.mp4', self.model)
        self.module.video_player_thread = player
        with patch.object(player, 'isRunning', return_value=True):
            self.module.conf_slider.setValue(73)
            self.module.iou_slider.setValue(62)
            self.module.agnostic_nms_check.setChecked(False)
        self.assertEqual(player.conf, .73)
        self.assertEqual(player.iou, .62)
        self.assertFalse(player.agnostic_nms)

    def test_live_results_flush_latest_detection_on_stop(self):
        first = [{'class': 'first', 'conf': .9, 'box': [1, 1, 2, 2]}]
        latest = [{'class': 'latest', 'conf': .8, 'box': [2, 2, 3, 3]}]
        self.module._set_ui_running(True)
        self.module.update_frame(self.image(3), first, 'camera')
        self.module.update_frame(self.image(7), latest, 'camera')

        self.assertEqual(self.module.result_table.rowCount(), 0)
        self.assertTrue(self.module._result_refresh_timer.isActive())
        np.testing.assert_array_equal(self.module.latest_frame, self.image(7))
        self.assertEqual(self.module.latest_detections, latest)

        self.module.stop_detection()

        self.assertFalse(self.module._result_refresh_timer.isActive())
        self.assertEqual(self.module.result_table.item(0, 0).text(), 'latest')
        self.assertTrue(self.module.btn_save_result.isEnabled())

    def test_result_updates_retain_existing_row_selection(self):
        table = self.module.result_table
        first = {'class': 'object', 'conf': .9, 'box': [1, 1, 2, 2]}
        self.module.update_table_data([first])
        table.selectRow(0)

        changed = dict(first, conf=.8, box=[3, 4, 5, 6])
        self.module.update_table_data([changed, first])

        self.assertEqual(table.rowCount(), 2)
        self.assertTrue(table.item(0, 0).isSelected())
        self.assertEqual(table.item(0, 1).text(), '80.00%')
        self.assertEqual(table.item(0, 2).text(), '(3, 4)')

        self.module.update_table_data([changed])
        self.assertEqual(table.rowCount(), 1)
        self.assertTrue(table.item(0, 0).isSelected())


if __name__ == '__main__':
    unittest.main()
