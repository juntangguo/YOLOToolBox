import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.support import get_app, isolated_settings

import numpy as np
from GUI import YoloSystem, app_icon, run_selftest


class WindowCloseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = get_app()

    def setUp(self):
        with patch.object(YoloSystem, 'init_modules'):
            self.window = YoloSystem()
        self.window.annotation_module = Mock()
        self.window.annotation_module.check_unsaved_changes.return_value = True
        self.window.segmentation_module = Mock()
        self.window.segmentation_module.check_unsaved_changes.return_value = True
        self.window.rotated_module = Mock()
        self.window.rotated_module.check_unsaved_changes.return_value = True
        self.window.detection_module = Mock()
        self.window.show()
        self.app.processEvents()
        self.addCleanup(self.dispose_window)

    def dispose_window(self):
        self.window.annotation_module.check_unsaved_changes.return_value = True
        self.window.segmentation_module.check_unsaved_changes.return_value = True
        self.window.rotated_module.check_unsaved_changes.return_value = True
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def test_window_uses_app_icon(self):
        self.assertFalse(app_icon().isNull())
        self.assertFalse(self.window.windowIcon().isNull())

    def test_cancel_or_failed_save_keeps_window_and_workers_running(self):
        self.window.annotation_module.check_unsaved_changes.return_value = False
        self.assertFalse(self.window.close())
        self.assertTrue(self.window.isVisible())
        self.window.detection_module.stop_detection.assert_not_called()
        self.window.annotation_module.save_settings.assert_not_called()
        self.window.rotated_module.save_settings.assert_not_called()

    def test_cancel_rotated_unsaved_keeps_window_and_stops_nothing(self):
        self.window.rotated_module.check_unsaved_changes.return_value = False
        self.assertFalse(self.window.close())
        self.assertTrue(self.window.isVisible())
        self.window.detection_module.stop_detection.assert_not_called()
        self.window.rotated_module.save_settings.assert_not_called()
        self.window.annotation_module.save_settings.assert_not_called()

    def test_accepted_close_finishes_inference_before_closing(self):
        operations = []
        self.window.annotation_module.check_unsaved_changes.side_effect = (
            lambda: operations.append('check edits') or True)
        self.window.detection_module.stop_detection.side_effect = (
            lambda **kwargs: operations.append(('stop inference', kwargs)))
        self.assertTrue(self.window.close())
        self.assertFalse(self.window.isVisible())
        self.assertEqual(operations[:2],
                         ['check edits', ('stop inference', {'closing': True})])
        self.window.annotation_module.save_settings.assert_called_once()
        self.window.rotated_module.save_settings.assert_called_once()
        self.assertFalse(hasattr(self.window, 'dataset_module'))


class SelftestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = get_app()

    @staticmethod
    def make_window(model):
        window = Mock()
        window.tabs.count.return_value = 4
        window.detection_module = SimpleNamespace(model=model, model_path='test.pt')
        return window

    def test_missing_model_fails_instead_of_reporting_success(self):
        window = self.make_window(None)
        with isolated_settings() as root, patch('GUI.YoloSystem', return_value=window):
            report = root / 'selftest.txt'
            self.assertEqual(run_selftest(report), 1)
            text = report.read_text(encoding='utf-8')
        self.assertIn('model_loaded = False', text)
        self.assertIn('SELFTEST FAILED', text)
        self.assertNotIn('SELFTEST OK', text)
        window.close.assert_called_once()

    def test_success_requires_inference_and_reuses_existing_application(self):
        model = Mock(return_value=[SimpleNamespace(
            plot=lambda: np.zeros((480, 640, 3), dtype=np.uint8), boxes=[])])
        window = self.make_window(model)
        with isolated_settings() as root, patch('GUI.YoloSystem', return_value=window):
            report = root / 'selftest.txt'
            self.assertEqual(run_selftest(report), 0)
            text = report.read_text(encoding='utf-8')
        self.assertIn('inference    = OK', text)
        self.assertTrue(text.endswith('SELFTEST OK'))
        model.assert_called_once()
        window.close.assert_called_once()
        self.assertIs(get_app(), self.app)

    def test_unwritable_report_returns_failure(self):
        window = self.make_window(None)
        with isolated_settings() as root, \
                patch('GUI.YoloSystem', return_value=window), \
                patch('GUI.Path.write_text', side_effect=OSError('disk full')), \
                patch('sys.stderr', new_callable=io.StringIO) as error:
            self.assertEqual(run_selftest(root / 'selftest.txt'), 1)
            self.assertIn('disk full', error.getvalue())


if __name__ == '__main__':
    unittest.main()
