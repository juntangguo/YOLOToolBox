import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.support import get_app, isolated_settings

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtWidgets import QMessageBox, QInputDialog, QWidget

from core.segmentation import (
    SegmentationModule, SegmentationFormatError, polygon_area, point_in_polygon,
    project_on_segment, read_labelme_polygons, build_labelme_payload,
    write_labelme_json, _clean_polygon_points,
)


class FakeMouse:
    """最小鼠标事件替身：只提供处理函数用到的接口。"""

    def __init__(self, x, y, button=Qt.MouseButton.LeftButton,
                 mods=Qt.KeyboardModifier.NoModifier):
        self._pos = QPointF(x, y)
        self._button = button
        self._mods = mods

    def position(self):
        return self._pos

    def button(self):
        return self._button

    def modifiers(self):
        return self._mods

    def accept(self):
        pass


class GeometryAndFormatTests(unittest.TestCase):
    def test_polygon_area_and_point_in_polygon(self):
        tri = [[0, 0], [10, 0], [0, 10]]
        self.assertAlmostEqual(polygon_area(tri), 50.0)
        self.assertAlmostEqual(polygon_area(list(reversed(tri))), 50.0)
        self.assertTrue(point_in_polygon(1, 1, tri))
        self.assertFalse(point_in_polygon(9, 9, tri))
        self.assertIsNotNone(project_on_segment(5, 5, 0, 0, 10, 0))

    def test_clean_points_removes_duplicates_and_closing_vertex(self):
        pts = _clean_polygon_points([[0, 0], [0, 0], [10, 0], [10, 10], [0, 0]])
        self.assertEqual(pts, [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])

    def test_read_labelme_polygons_roundtrip(self):
        polygons = [{'label': '旋幽夜蛾',
                     'points': [[10.5, 20.25], [100, 20], [60, 90]],
                     'group_id': None, 'shape_flags': {}}]
        with isolated_settings() as root:
            json_path = root / '001.json'
            img_path = root / '001.jpg'
            write_labelme_json(json_path, polygons, img_path, 5472, 3648)
            data = json.loads(json_path.read_text(encoding='utf-8'))
            self.assertEqual(data['imagePath'], '001.jpg')
            self.assertEqual(data['imageWidth'], 5472)
            self.assertEqual(data['imageHeight'], 3648)
            self.assertEqual(data['shapes'][0]['shape_type'], 'polygon')
            loaded = read_labelme_polygons(json_path)
            self.assertEqual(loaded[0]['label'], '旋幽夜蛾')
            self.assertEqual(loaded[0]['points'], [[10.5, 20.25], [100.0, 20.0], [60.0, 90.0]])

    def test_build_payload_rejects_bad_polygon(self):
        with self.assertRaises(ValueError):
            build_labelme_payload([{'label': 'a', 'points': [[0, 0], [1, 1]]}],
                                  'a.jpg', 'a.json', 10, 10)
        with self.assertRaises(ValueError):
            build_labelme_payload(
                [{'label': 'a', 'points': [[0, 0], [10, 10], [20, 20]]}],
                'a.jpg', 'a.json', 100, 100)
        with self.assertRaises(ValueError):
            build_labelme_payload([{'label': '', 'points': [[0, 0], [1, 0], [0, 1]]}],
                                  'a.jpg', 'a.json', 10, 10)

    def test_read_rejects_non_polygon_and_broken_json(self):
        with isolated_settings() as root:
            path = root / 'bad.json'
            path.write_text(json.dumps({'shapes': [
                {'label': 'a', 'points': [[0, 0], [10, 10]], 'shape_type': 'rectangle'}
            ]}), encoding='utf-8')
            with self.assertRaises(SegmentationFormatError):
                read_labelme_polygons(path)

            path.write_text('{not json', encoding='utf-8')
            with self.assertRaises(SegmentationFormatError):
                read_labelme_polygons(path)

            path.write_text(json.dumps({'foo': 1}), encoding='utf-8')
            with self.assertRaises(SegmentationFormatError):
                read_labelme_polygons(path)

            path.write_text(json.dumps({'shapes': [
                {'label': 'a', 'points': [[0, 0], [1, 1], [2, 2]], 'shape_type': 'polygon'}
            ]}), encoding='utf-8')
            with self.assertRaises(SegmentationFormatError):
                read_labelme_polygons(path)


class SegmentationModuleTests(unittest.TestCase):
    def setUp(self):
        self.app = get_app()
        self.settings_context = isolated_settings()
        self.root = self.settings_context.__enter__()
        self.addCleanup(self.settings_context.__exit__, None, None, None)
        self.parent = QWidget()
        self.tab = QWidget(self.parent)
        self.module = SegmentationModule(self.parent)
        # QWidget 未显示时布局尺寸可能为 0，固定成确定尺寸便于测试
        self.module.init_ui(self.tab)
        self.addCleanup(self.parent.deleteLater)
        patchers = [patch.object(QMessageBox, name) for name in ('warning', 'critical')]
        patchers.append(patch.object(QMessageBox, 'question'))
        for patcher in patchers:
            mock = patcher.start()
            self.addCleanup(patcher.stop)
        self.warning = QMessageBox.warning
        self.critical = QMessageBox.critical
        self.question = QMessageBox.question

    # ---- helpers ----

    def make_dataset(self, name='dataset', shape_data=None, classes=('cat', 'dog'), layout='flat'):
        folder = self.root / name
        if layout == 'ultralytics':
            images = folder / 'images' / 'train'
            labels = folder / 'labels' / 'train'
        else:
            images = folder
            labels = folder
        images.mkdir(parents=True, exist_ok=True)
        if labels != images:
            labels.mkdir(parents=True, exist_ok=True)
        image_bytes = cv2.imencode('.png', np.zeros((100, 100, 3), np.uint8))[1].tobytes()
        (images / '001.png').write_bytes(image_bytes)
        (images / '002.png').write_bytes(image_bytes)
        if shape_data is not None:
            (labels / '001.json').write_text(json.dumps(shape_data, ensure_ascii=False),
                                             encoding='utf-8')
        if classes:
            self.module.classes = list(classes)
            self.module.class_combo.addItems(self.module.classes)
        self.module.dataset_dir_edit.setText(str(folder))
        self.assertTrue(self.module.load_dataset())
        return folder

    @staticmethod
    def shape(label='cat', points=None):
        return {
            'version': '5.5.0', 'flags': {}, 'imagePath': '001.png',
            'imageData': None, 'imageHeight': 100, 'imageWidth': 100,
            'shapes': [{'label': label,
                        'points': points or [[10, 10], [90, 10], [50, 80]],
                        'group_id': None, 'shape_type': 'polygon', 'flags': {}}],
        }

    def screen(self, x, y):
        """在固定 1:1 视图下用图像坐标当作屏幕坐标。"""
        self.module.scale_factor = 1.0
        self.module.offset = QPointF(0, 0)
        self.module.auto_fit = False
        return x, y

    def load_first(self):
        self.module.image_list.selectRow(0)
        self.assertTrue(self.module.load_image_data(0))
        self.screen(0, 0)

    def draw_triangle(self, label='dog', pts=((10, 10), (90, 10), (50, 80))):
        self.module.set_active_class(label)
        self.module.enable_draw_poly(True)
        for x, y in pts:
            self.module.on_mouse_press(FakeMouse(x, y))
        self.assertTrue(self.module.close_polygon())

    # ---- tests ----

    def test_load_dataset_and_polygon_and_save_roundtrip(self):
        folder = self.make_dataset(shape_data=self.shape())
        self.assertEqual(len(self.module.image_list_data), 2)
        self.assertTrue(self.module.image_list_data[0]['has_annotation'])
        self.assertEqual(self.module.image_list_data[0]['annot_count'], 1)
        self.assertEqual(self.module.image_list_data[1]['annot_count'], 0)
        self.load_first()
        self.assertEqual(len(self.module.polygons), 1)
        self.assertEqual(self.module.polygons[0]['label'], 'cat')
        self.assertFalse(self.module.is_modified)

        self.module.polygons.append({'label': 'dog', 'points': [[1, 1], [20, 1], [10, 20]],
                                     'group_id': None, 'shape_flags': {}})
        self.module.is_modified = True
        self.assertTrue(self.module.save_annotation())
        self.assertFalse(self.module.is_modified)
        saved = json.loads((folder / '001.json').read_text(encoding='utf-8'))
        self.assertEqual(len(saved['shapes']), 2)
        self.assertEqual(saved['shapes'][1]['label'], 'dog')
        self.assertEqual(saved['imageWidth'], 100)
        self.assertEqual(saved['imageHeight'], 100)
        reloaded = read_labelme_polygons(folder / '001.json')
        self.assertEqual(len(reloaded), 2)

    def test_ultralytics_layout_json_saved_back_to_existing_path(self):
        payload = self.shape()
        folder = self.make_dataset(shape_data=payload, layout='ultralytics')
        self.load_first()
        self.assertTrue(self.module.current_image_path.endswith('001.png'))
        self.assertTrue(self.module.image_list_data[0]['label_path'].endswith('001.json'))
        self.assertTrue(self.module.image_list_data[0]['label_path'].replace('\\', '/')
                        .endswith('labels/train/001.json'))
        self.module.polygons[0]['label'] = 'dog'
        self.module.is_modified = True
        self.assertTrue(self.module.save_annotation())
        saved_path = Path(self.module.image_list_data[0]['label_path'])
        self.assertTrue(saved_path.is_file())
        self.assertEqual(read_labelme_polygons(saved_path)[0]['label'], 'dog')
        self.assertFalse((folder / 'images' / 'train' / '001.json').exists())

    def test_new_json_saved_next_to_image(self):
        folder = self.make_dataset(shape_data=None)
        self.load_first()
        self.assertEqual(self.module.polygons, [])
        self.draw_triangle('dog')
        self.assertTrue(self.module.save_annotation())
        json_path = folder / '001.json'
        self.assertTrue(json_path.is_file())
        data = json.loads(json_path.read_text(encoding='utf-8'))
        self.assertEqual(data['shapes'][0]['label'], 'dog')
        self.assertEqual(data['imagePath'], '001.png')

    def test_point_click_polygon_and_closing_options(self):
        self.make_dataset(shape_data=None)
        self.load_first()
        self.module.set_active_class('dog')
        self.module.enable_draw_poly(True)
        # 三个顶点 + 点的首点闭合（屏幕距离 0）
        for x, y in [(10, 10), (90, 10), (50, 80)]:
            self.module.on_mouse_press(FakeMouse(x, y))
        self.module.on_mouse_press(FakeMouse(10, 10))
        self.assertEqual(len(self.module.polygons), 1)
        self.assertEqual(self.module.polygons[0]['label'], 'dog')
        self.assertEqual(len(self.module.polygons[0]['points']), 3)
        self.assertEqual(self.module.draft_points, [])
        self.assertTrue(self.module.drawing)  # 闭合后保持绘制模式，继续画下一只
        self.assertTrue(self.module.is_modified)

        # 右键闭合
        for x, y in [(20, 20), (80, 20), (50, 60)]:
            self.module.on_mouse_press(FakeMouse(x, y))
        self.module.on_mouse_press(FakeMouse(50, 60, button=Qt.MouseButton.RightButton))
        self.assertEqual(len(self.module.polygons), 2)

        # 双击闭合（第二次 press 会多落一个重复点，应被清理）
        for x, y in [(30, 30), (70, 30), (50, 70)]:
            self.module.on_mouse_press(FakeMouse(x, y))
        self.module.on_mouse_press(FakeMouse(50, 70))
        self.module.on_mouse_double_click(FakeMouse(50, 70))
        self.assertEqual(len(self.module.polygons), 3)
        self.assertEqual(len(self.module.polygons[2]['points']), 3)

    def test_paint_event_renders_polygons_and_draft(self):
        """真实触发重绘，覆盖 on_paint_event 里的绘制路径。"""
        self.make_dataset(shape_data=self.shape())
        self.tab.resize(1200, 800)
        self.tab.show()
        self.addCleanup(self.tab.hide)
        self.load_first()
        self.module.enable_draw_poly(True)
        for x, y in ((20, 20), (80, 20), (50, 70)):
            self.module.on_mouse_press(FakeMouse(x, y))
        self.module.on_mouse_move(FakeMouse(40, 50))
        self.app.processEvents()
        pix = self.module.image_label.grab()
        self.assertFalse(pix.isNull())
        self.assertGreater(pix.width(), 0)
        self.assertGreater(pix.height(), 0)

    def test_draw_requires_label_and_three_points(self):
        self.make_dataset(shape_data=None)
        self.load_first()
        self.module.class_combo.setEditText('')
        self.module.enable_draw_poly(True)
        self.module.on_mouse_press(FakeMouse(10, 10))
        self.assertFalse(self.module.close_polygon())
        self.assertEqual(self.module.polygons, [])
        self.assertTrue(self.module.drawing)  # 失败时保留草稿与绘制状态

    def test_undo_escape_and_toggle_draw(self):
        self.make_dataset(shape_data=None)
        self.load_first()
        self.module.enable_draw_poly(True)
        self.module.on_mouse_press(FakeMouse(10, 10))
        self.module.on_mouse_press(FakeMouse(20, 10))
        self.module.undo_last_point()
        self.assertEqual(len(self.module.draft_points), 1)
        # Esc 先取消草稿，再退出绘制
        self.module.on_key_press(SimpleNamespace(
            key=lambda: Qt.Key.Key_Escape, modifiers=lambda: Qt.KeyboardModifier.NoModifier,
            text=lambda: '', accept=lambda: None))
        self.assertTrue(self.module.drawing)
        self.assertEqual(self.module.draft_points, [])
        self.module.enable_draw_poly(False)
        self.assertFalse(self.module.drawing)

    def test_vertex_drag_polygon_drag_insert_and_delete(self):
        self.make_dataset(shape_data=self.shape())
        self.load_first()
        poly = self.module.polygons[0]

        # 拖顶点 (10,10) -> (20,25)
        self.module.on_mouse_press(FakeMouse(10, 10))
        self.assertEqual(self.module.selected_vertex, (0, 0))
        self.module.on_mouse_move(FakeMouse(20, 25))
        self.module.on_mouse_release(FakeMouse(20, 25))
        self.assertEqual(poly['points'][0], [20.0, 25.0])
        self.assertTrue(self.module.is_modified)

        # 拖整块多边形：点在内部 (50,30)，位移 (+10,+5)
        self.module.is_modified = False
        before = copy.deepcopy(poly['points'])
        self.module.on_mouse_press(FakeMouse(50, 30))
        self.assertEqual(self.module.selected_poly, 0)
        self.assertIsNone(self.module.selected_vertex)
        self.module.on_mouse_move(FakeMouse(60, 35))
        self.module.on_mouse_release(FakeMouse(60, 35))
        self.assertTrue(self.module.is_modified)
        expected = [[p[0] + 10, p[1] + 5] for p in before]
        for got, exp in zip(poly['points'], expected):
            self.assertAlmostEqual(got[0], exp[0])
            self.assertAlmostEqual(got[1], exp[1])

        # Ctrl+点击边插入顶点（点(20,5)位移后的上边中点附近）
        n_before = len(poly['points'])
        # 当前上边为 (20,25)-(100,25) 与 (100,25)-(60,85)；
        # 在 (60,25) 上边中点附近 Ctrl+点击
        self.module.on_mouse_press(FakeMouse(60, 25, mods=Qt.KeyboardModifier.ControlModifier))
        self.assertEqual(len(poly['points']), n_before + 1)
        self.assertIsNotNone(self.module.selected_vertex)

        # Delete 删除选中顶点（>3 顶点时只删顶点）
        self.module.delete_selected()
        self.assertEqual(len(poly['points']), n_before)
        self.assertIsNone(self.module.selected_vertex)

        # 选中多边形并删除整个多边形
        self.module.on_mouse_press(FakeMouse(50, 30))
        self.module.delete_selected()
        self.assertEqual(self.module.polygons, [])
        self.assertEqual(self.module.selected_poly, -1)

    def test_delete_vertex_when_three_points_removes_polygon(self):
        self.make_dataset(shape_data=self.shape())
        self.load_first()
        self.module.on_mouse_press(FakeMouse(10, 10))
        self.assertEqual(self.module.selected_vertex, (0, 0))
        self.module.delete_selected()
        self.assertEqual(self.module.polygons, [])

    def test_double_click_renames_polygon(self):
        self.make_dataset(shape_data=self.shape())
        self.load_first()
        with patch.object(QInputDialog, 'getItem', return_value=('dog', True)):
            self.module.on_mouse_double_click(FakeMouse(50, 30))
        self.assertEqual(self.module.polygons[0]['label'], 'dog')
        self.assertIn('dog', self.module.classes)
        self.assertTrue(self.module.is_modified)

    def test_bad_json_blocks_saving_and_preserves_file(self):
        bad = {'shapes': [{'label': 'a', 'points': [[0, 0], [1, 1]],
                           'shape_type': 'rectangle'}]}
        folder = self.make_dataset(shape_data=bad)
        self.assertEqual(len(self.module.image_list_data), 2)
        self.module.image_list.selectRow(0)
        self.module.load_image_data(0)
        self.assertIsNotNone(self.module._label_load_error)
        self.assertFalse(self.module.btn_save_annot.isEnabled())
        self.assertFalse(self.module.save_annotation())
        self.assertFalse(self.module.enable_draw_poly(True))
        self.assertEqual((folder / '001.json').read_text(encoding='utf-8'),
                         json.dumps(bad, ensure_ascii=False))

    def test_unsaved_prompt_cancel_keeps_current_image(self):
        self.make_dataset(shape_data=self.shape())
        self.load_first()
        self.module.is_modified = True
        self.module.polygons[0]['label'] = 'changed'
        self.question.return_value = QMessageBox.StandardButton.Cancel
        self.module.go_next_image()
        self.assertEqual(self.module.last_selected_row, 0)
        self.assertEqual(self.module.polygons[0]['label'], 'changed')

    def test_save_failure_preserves_polygons_and_modified_flag(self):
        folder = self.make_dataset(shape_data=self.shape())
        self.load_first()
        self.module.is_modified = True
        before = copy.deepcopy(self.module.polygons)
        original = (folder / '001.json').read_text(encoding='utf-8')
        with patch('core.segmentation.os.replace', side_effect=PermissionError('locked')):
            self.assertFalse(self.module.save_annotation())
        self.assertEqual(self.module.polygons, before)
        self.assertTrue(self.module.is_modified)
        self.assertEqual((folder / '001.json').read_text(encoding='utf-8'), original)
        self.assertEqual(list(folder.glob('*.tmp')), [])
        self.assertEqual(list(folder.glob('.001.json.*')), [])


    # ---------------- 模型预测与撤销（Ctrl+Z） ----------------

    @staticmethod
    def _fake_model(boxes=None, masks=None, names=None):
        """最小 YOLO Results 替身：检测结果（boxes）或分割结果（masks）。"""
        names = names or {0: 'cat', 1: 'dog'}
        boxes_obj = SimpleNamespace(
            xyxy=[[b[0], b[1], b[2], b[3]] for b in (boxes or [])],
            conf=[0.9] * len(boxes or []),
            cls=[b[4] for b in (boxes or [])],
        )
        result = SimpleNamespace(names=names, boxes=boxes_obj,
                                 masks=SimpleNamespace(xy=masks) if masks is not None else None)
        from unittest.mock import Mock
        return Mock(return_value=[result])

    def test_predict_boxes_as_polygons_saved_and_undo(self):
        folder = self.make_dataset(shape_data=None)
        self.load_first()
        module = self.module
        module.predict_model = self._fake_model(boxes=[(10, 10, 50, 40, 0)])
        module.predict_model_path = 'fake.pt'
        module.predict_model_edit.setText('fake.pt')
        self.assertTrue(module.run_prediction())
        self.assertEqual(len(module.polygons), 1)
        self.assertEqual(module.polygons[0]['label'], 'cat')
        self.assertEqual(len(module.polygons[0]['points']), 4)
        saved = json.loads((folder / '001.json').read_text(encoding='utf-8'))
        self.assertEqual(len(saved['shapes']), 1)
        self.assertEqual(saved['shapes'][0]['shape_type'], 'polygon')
        self.assertFalse(module.is_modified)

        # 重复预测：同类别且外接框高重叠，自动跳过
        self.assertTrue(module.run_prediction())
        self.assertEqual(len(module.polygons), 1)

        # Ctrl+Z 撤销预测：内存清零、标记未保存
        self.assertTrue(module.undo())
        self.assertEqual(module.polygons, [])
        self.assertTrue(module.is_modified)
        self.assertEqual(len(json.loads((folder / '001.json').read_text(encoding='utf-8'))['shapes']), 1)

    def test_predict_segmentation_masks_uses_mask_contour(self):
        self.make_dataset(shape_data=None)
        self.load_first()
        module = self.module
        module.predict_model = self._fake_model(
            boxes=[(10, 10, 90, 80, 0)],
            masks=[[[10, 10], [90, 10], [50, 80], [10, 10]]])
        self.assertTrue(module.run_prediction())
        self.assertEqual(module.polygons[0]['points'], [[10.0, 10.0], [90.0, 10.0], [50.0, 80.0]])

    def test_load_model_button_reuses_loaded_model(self):
        self.make_dataset(shape_data=None)
        self.load_first()
        module = self.module
        model_file = self.root / 'best.pt'
        model_file.write_bytes(b'fake')
        fake = self._fake_model(boxes=[(10, 10, 50, 40, 0)])
        with patch.object(module, '_file_dialog', return_value=(str(model_file), '')), \
                patch('core.segmentation.load_model', return_value=fake) as loader:
            self.assertTrue(module.load_predict_model())
        loader.assert_called_once_with(str(model_file))
        self.assertEqual(len(module.polygons), 1)
        with patch.object(module, '_file_dialog', return_value=(str(model_file), '')), \
                patch('core.segmentation.load_model', return_value=fake) as loader2:
            self.assertTrue(module.load_predict_model())
        loader2.assert_not_called()
        self.assertEqual(len(module.polygons), 1)

    def test_undo_draw_drag_rename_delete_and_ctrl_z(self):
        self.make_dataset(shape_data=None)
        self.load_first()
        module = self.module

        self.draw_triangle('dog')
        self.assertEqual(len(module.polygons), 1)
        self.assertTrue(module.undo())
        self.assertEqual(module.polygons, [])
        self.assertFalse(module.is_modified)   # 回到与磁盘一致的初始状态

        module.enable_draw_poly(True)
        self.draw_triangle('dog')
        module.enable_draw_poly(False)
        original = copy.deepcopy(module.polygons[0]['points'])

        # 拖动顶点后撤销
        module.on_mouse_press(FakeMouse(10, 10))
        module.on_mouse_move(FakeMouse(20, 25))
        module.on_mouse_release(FakeMouse(20, 25))
        self.assertNotEqual(module.polygons[0]['points'], original)
        self.assertTrue(module.undo())
        self.assertEqual(module.polygons[0]['points'], original)

        # 改类别后撤销
        self.assertTrue(module._change_polygon_label(0, 'cat'))
        self.assertTrue(module.undo())
        self.assertEqual(module.polygons[0]['label'], 'dog')

        # 删除多边形后 Ctrl+Z 撤销
        module.selected_poly = 0
        module.delete_selected()
        self.assertEqual(module.polygons, [])
        module.on_key_press(SimpleNamespace(
            key=lambda: Qt.Key.Key_Z,
            modifiers=lambda: Qt.KeyboardModifier.ControlModifier,
            text=lambda: '', accept=lambda: None))
        self.assertEqual(len(module.polygons), 1)
        self.assertEqual(module.polygons[0]['label'], 'dog')

        module._undo.clear()
        self.assertFalse(module.undo())
        self.assertIn('没有可撤销', module.status_label.text())

    def test_predict_blocked_for_bad_json(self):
        bad = {'shapes': [{'label': 'a', 'points': [[0, 0], [1, 1]],
                           'shape_type': 'rectangle'}]}
        folder = self.make_dataset(shape_data=bad)
        self.module.image_list.selectRow(0)
        self.module.load_image_data(0)
        self.module.predict_model = self._fake_model(boxes=[(10, 10, 50, 40, 0)])
        self.assertFalse(self.module.run_prediction())
        self.assertEqual(self.module.polygons, [])
        self.assertEqual((folder / '001.json').read_text(encoding='utf-8'),
                         json.dumps(bad, ensure_ascii=False))

if __name__ == '__main__':
    unittest.main()
