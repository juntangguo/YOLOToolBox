import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.support import get_app, isolated_settings

import cv2
import numpy as np
from PyQt6.QtCore import QPoint, QPointF
from PyQt6.QtWidgets import QMessageBox, QWidget

from core.annotation import AnnotationModule
from core.dataset import read_txt_annotations


class AnnotationSafetyTests(unittest.TestCase):
    def setUp(self):
        self.app = get_app()
        self.settings_context = isolated_settings()
        self.root = self.settings_context.__enter__()
        self.addCleanup(self.settings_context.__exit__, None, None, None)
        self.parent = QWidget()
        self.tab = QWidget(self.parent)
        self.module = AnnotationModule(self.parent)
        self.module.init_ui(self.tab)
        self.addCleanup(self.parent.deleteLater)
        for name in ('warning', 'critical'):
            patcher = patch.object(QMessageBox, name)
            mock = patcher.start()
            self.addCleanup(patcher.stop)
            setattr(self, name, mock)

    def make_dataset(self, name='dataset', fmt='txt', content=None, classes=('cat', 'dog')):
        folder = self.root / name
        images = folder / 'images' / 'train'
        images.mkdir(parents=True)
        image = cv2.imencode('.png', np.zeros((100, 100, 3), np.uint8))[1].tobytes()
        for stem in ('001', '002'):
            (images / f'{stem}.png').write_bytes(image)
        if content is not None:
            labels = folder / 'labels' / 'train'
            labels.mkdir(parents=True)
            (labels / f'001.{fmt}').write_text(content, encoding='utf-8')
        self.module.classes = list(classes)
        self.module.class_combo.addItems(self.module.classes)
        self.module.format_combo.setCurrentIndex(1 if fmt == 'txt' else 0)
        self.module.dataset_dir_edit.setText(str(folder))
        self.assertTrue(self.module.load_dataset())
        return folder

    def edit_box(self, name='cat'):
        self.module.boxes = [dict(class_id=0, class_name=name, x1=10, y1=20, x2=40, y2=60)]
        self.module.is_modified = True

    def test_save_creates_mirrored_labels_directory(self):
        folder = self.make_dataset()
        self.edit_box()
        self.assertTrue(self.module.save_annotation())
        label = folder / 'labels' / 'train' / '001.txt'
        self.assertEqual(read_txt_annotations(label), [(0, .25, .4, .3, .4)])
        self.assertFalse((folder / 'images' / 'train' / '001.txt').exists())
        self.assertFalse(self.module.is_modified)

    def test_replace_failure_preserves_existing_file_and_blocks_navigation(self):
        old = '0 0.5 0.5 0.2 0.2\n'
        folder = self.make_dataset(content=old)
        self.edit_box()
        path = self.module.current_image_path
        expected_boxes = copy.deepcopy(self.module.boxes)
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes), \
                patch('core.annotation.os.replace', side_effect=PermissionError('locked')):
            self.module.go_next_image()
        self.assertEqual(self.module.current_image_path, path)
        self.assertEqual(self.module.boxes, expected_boxes)
        self.assertTrue(self.module.is_modified)
        self.assertEqual((folder / 'labels/train/001.txt').read_text(), old)
        self.assertEqual(list((folder / 'labels/train').glob('*.tmp')), [])
        self.critical.assert_called_once()

    def test_missing_class_file_blocks_format_change_after_save_requested(self):
        self.make_dataset(classes=())
        self.edit_box()
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes) as question:
            self.module.format_combo.setCurrentIndex(0)
        self.assertEqual(self.module.annot_format, 'txt')
        self.assertEqual(self.module.format_combo.currentIndex(), 1)
        self.assertTrue(self.module.is_modified)
        question.assert_called_once()
        self.warning.assert_called_once()

    def test_reload_cancel_keeps_current_image_boxes_and_path(self):
        self.make_dataset()
        self.edit_box()
        expected = (self.module.current_image_path, copy.deepcopy(self.module.boxes))
        other = self.root / 'other'
        other.mkdir()
        self.module.dataset_dir_edit.setText(str(other))
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Cancel):
            self.assertFalse(self.module.load_dataset())
        self.assertEqual((self.module.current_image_path, self.module.boxes), expected)
        self.assertEqual(self.module.dataset_dir_edit.text(), self.module._loaded_dataset_dir)
        self.assertTrue(self.module.is_modified)

    def test_choose_directory_cancel_keeps_classes_and_current_dataset(self):
        folder = self.make_dataset()
        self.edit_box()
        other = self.root / 'other'
        other.mkdir()
        (other / 'data.yaml').write_text('names: [new_class]\n')
        with patch('core.annotation.QFileDialog.getExistingDirectory', return_value=str(other)), \
                patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Cancel):
            self.assertFalse(self.module.select_dataset_dir())
        self.assertEqual(self.module.dataset_dir_edit.text(), str(folder))
        self.assertEqual(self.module.classes, ['cat', 'dog'])
        self.assertEqual(len(self.module.boxes), 1)

    def test_choose_classes_cancel_keeps_mapping_file_and_edits(self):
        self.make_dataset()
        old = self.root / 'old.txt'
        old.write_text('cat\ndog\n')
        self.assertTrue(self.module.load_classes(old))
        self.edit_box()
        new = self.root / 'new.txt'
        new.write_text('dog\ncat\n')
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Cancel):
            self.assertFalse(self.module.load_classes(new))
        self.assertEqual(self.module.classes, ['cat', 'dog'])
        self.assertEqual(self.module.classes_file_edit.text(), str(old))
        self.assertTrue(self.module.is_modified)

    def test_change_classes_saves_using_old_mapping_and_prompts_once(self):
        folder = self.make_dataset()
        self.edit_box('cat')
        new = self.root / 'new.txt'
        new.write_text('dog\ncat\n')
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes) as question:
            self.assertTrue(self.module.load_classes(new))
        self.assertEqual(read_txt_annotations(folder / 'labels/train/001.txt')[0][0], 0)
        self.assertEqual(self.module.classes, ['dog', 'cat'])
        question.assert_called_once()

    def test_format_discard_prompts_once(self):
        self.make_dataset()
        self.edit_box()
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No) as question:
            self.module.format_combo.setCurrentIndex(0)
        self.assertEqual(self.module.annot_format, 'xml')
        self.assertFalse(self.module.is_modified)
        question.assert_called_once()

    def test_change_classes_discard_prompts_once(self):
        self.make_dataset()
        self.edit_box()
        new = self.root / 'new.txt'
        new.write_text('dog\ncat\n')
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No) as question:
            self.assertTrue(self.module.load_classes(new))
        self.assertEqual(self.module.classes, ['dog', 'cat'])
        self.assertFalse(self.module.is_modified)
        question.assert_called_once()

    def test_failed_class_reload_rolls_back_mapping_and_selection(self):
        self.make_dataset()
        old = self.root / 'old.txt'
        old.write_text('cat\ndog\n')
        self.assertTrue(self.module.load_classes(old))
        self.module.class_combo.setCurrentIndex(1)
        self.edit_box()
        new = self.root / 'new.txt'
        new.write_text('dog\ncat\n')
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No), \
                patch.object(self.module, 'load_dataset', return_value=False):
            self.assertFalse(self.module.load_classes(new))
        self.assertEqual(self.module.classes, ['cat', 'dog'])
        self.assertEqual(self.module.classes_file_edit.text(), str(old))
        self.assertEqual(self.module.class_combo.currentIndex(), 1)
        self.assertTrue(self.module.is_modified)
        self.assertEqual(len(self.module.boxes), 1)

    def test_failed_directory_reload_rolls_back_automatic_class_selection(self):
        folder = self.make_dataset()
        self.edit_box()
        other = self.root / 'other'
        other.mkdir()
        (other / 'data.yaml').write_text('names: [new_class]\n')
        with patch('core.annotation.QFileDialog.getExistingDirectory', return_value=str(other)), \
                patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No), \
                patch.object(self.module, 'load_dataset', return_value=False):
            self.assertFalse(self.module.select_dataset_dir())
        self.assertEqual(self.module.dataset_dir_edit.text(), str(folder))
        self.assertEqual(self.module.classes, ['cat', 'dog'])
        self.assertTrue(self.module.is_modified)

    def test_restore_stops_when_reload_was_cancelled(self):
        self.make_dataset()
        self.edit_box()
        with patch('core.annotation.get_section', return_value={'last_image': self.module.current_image_path}), \
                patch.object(self.module, 'load_dataset', return_value=False), \
                patch.object(self.module, 'load_image_data') as load_image:
            self.module._restore_dataset()
        load_image.assert_not_called()
        self.assertTrue(self.module.is_modified)

    def test_invalid_txt_cannot_be_overwritten(self):
        # One valid row followed by a polygon must not leave a partial editable result.
        old = '0 0.5 0.5 0.2 0.2\n0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n'
        folder = self.make_dataset(content=old)
        self.assertEqual(self.module.boxes, [])
        self.assertTrue(self.module._label_load_error)
        self.assertFalse(self.module.btn_save_annot.isEnabled())
        self.assertFalse(self.module.save_annotation())
        self.assertEqual((folder / 'labels/train/001.txt').read_text(), old)

    def test_invalid_xml_cannot_be_overwritten(self):
        old = '<annotation><object><name>cat</name><bndbox/></object></annotation>'
        folder = self.make_dataset(fmt='xml', content=old)
        self.assertTrue(self.module._label_load_error)
        self.assertFalse(self.module.save_annotation())
        self.assertEqual((folder / 'labels/train/001.xml').read_text(), old)

    def test_unmapped_txt_id_is_not_reindexed_by_auto_class_selection(self):
        self.make_dataset(content='7 0.5 0.5 0.2 0.2\n', classes=())
        self.assertEqual(self.module.classes, [])
        self.assertEqual(self.module.boxes[0]['class_id'], 7)
        self.assertFalse(self.module.save_annotation())

    def test_actual_pixels_uses_screen_dpr_without_changing_boxes(self):
        self.make_dataset(content='0 0.5 0.5 0.2 0.2\n')
        module = self.module
        original_boxes = copy.deepcopy(module.boxes)
        dpr = 1.25
        with patch.object(module.annotate_image_label, 'devicePixelRatioF', return_value=dpr):
            module.btn_actual_pixels.click()
            self.assertFalse(module.auto_fit)
            self.assertAlmostEqual(module.scale_factor * dpr, 1.0)
            self.assertEqual(module.zoom_label.text(), '100%')
            for value in (module.offset.x(), module.offset.y()):
                self.assertAlmostEqual(value * dpr, round(value * dpr))
            x, y = module.screen_to_img_float(*module.img_to_screen(40, 60))
            self.assertAlmostEqual(x, 40)
            self.assertAlmostEqual(y, 60)
            for coordinate in range(100):
                screen = module.img_to_screen(coordinate, coordinate)
                self.assertEqual(module.screen_to_img(*screen), (coordinate, coordinate))
            module.btn_reset_view.click()
            self.assertTrue(module.auto_fit)
        self.assertEqual(module.boxes, original_boxes)
        self.assertFalse(module.is_modified)

    def test_wheel_keeps_the_image_point_under_cursor(self):
        self.make_dataset()
        module = self.module
        position = QPointF(34.25, 48.5)
        anchor = module.screen_to_img_float(position.x(), position.y())
        initial_scale = module.scale_factor

        for angle in (120, -120):
            event = SimpleNamespace(angleDelta=lambda: QPoint(0, angle), position=lambda: position)
            module.on_wheel_event(event)
            x, y = module.screen_to_img_float(position.x(), position.y())
            self.assertAlmostEqual(x, anchor[0])
            self.assertAlmostEqual(y, anchor[1])
        self.assertAlmostEqual(module.scale_factor, initial_scale)

    def test_quoted_numeric_yaml_keys_keep_numeric_id_order(self):
        file = self.root / 'data.yaml'
        file.write_text('names:\n' + ''.join(f'  "{i}": class{i}\n' for i in range(12)))
        self.assertTrue(self.module.load_classes(file))
        self.assertEqual(self.module.classes, [f'class{i}' for i in range(12)])


if __name__ == '__main__':
    unittest.main()
