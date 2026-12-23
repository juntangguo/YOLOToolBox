import copy
import json
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.support import get_app, isolated_settings

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtWidgets import QInputDialog, QMessageBox, QWidget

from core.history import UndoHistory
from core.rotated import (
    ROTATE_LARGE, ROTATE_SMALL, RotatedModule,
    box_corners, box_from_corners, build_obb_payload, constrain_rotated_box,
    handle_local_points, local_to_world, normalize_angle, point_in_box,
    read_obb_annotations, read_obb_objects, resize_rotated_box, rotated_corners,
    write_obb_json,
)
from core.dataset import LabelFormatError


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


def key_event(key, text='', mods=Qt.KeyboardModifier.NoModifier):
    return SimpleNamespace(key=lambda: key, modifiers=lambda: mods, text=lambda: text,
                           accept=lambda: None)


class UndoHistoryTests(unittest.TestCase):
    def test_lifo_and_limit(self):
        history = UndoHistory(limit=3)
        self.assertFalse(history.can_undo())
        self.assertIsNone(history.pop())
        for i in range(5):
            history.push({'i': i})
        self.assertEqual(len(history), 3)
        # 后进先出；超过上限时丢弃最旧的（保留最近 3 步：2/3/4）
        self.assertEqual(history.pop(), {'i': 4})
        self.assertEqual(history.pop(), {'i': 3})
        self.assertEqual(history.pop(), {'i': 2})
        self.assertIsNone(history.pop())

    def test_push_copies_nothing_but_snapshots_are_independent(self):
        history = UndoHistory()
        state = {'boxes': [1, 2]}
        history.push(copy.deepcopy(state))
        state['boxes'].append(3)
        self.assertEqual(history.pop(), {'boxes': [1, 2]})


class ObbGeometryTests(unittest.TestCase):
    def test_rotated_corners_and_box_from_corners_roundtrip(self):
        self.assertEqual(normalize_angle(180), 180)
        self.assertEqual(normalize_angle(-180), 180)
        self.assertEqual(normalize_angle(540), 180)
        self.assertAlmostEqual(normalize_angle(-271), 89)

        corners = rotated_corners(50, 40, 20, 10, 0)
        self.assertEqual(corners, [[40.0, 35.0], [60.0, 35.0], [60.0, 45.0], [40.0, 45.0]])
        box = box_from_corners(corners)
        self.assertAlmostEqual(box['cx'], 50)
        self.assertAlmostEqual(box['cy'], 40)
        self.assertAlmostEqual(box['w'], 20)
        self.assertAlmostEqual(box['h'], 10)
        self.assertAlmostEqual(box['angle'], 0)

        # 旋转 90°：宽高互换，角点相同覆盖区域
        rotated = rotated_corners(50, 50, 40, 20, 90)
        rebuilt = box_from_corners(rotated)
        self.assertAlmostEqual(rebuilt['angle'], 90)
        self.assertAlmostEqual(rebuilt['w'], 40)
        self.assertAlmostEqual(rebuilt['h'], 20)
        for p, q in zip(rotated, box_corners(rebuilt)):
            self.assertAlmostEqual(p[0], q[0])
            self.assertAlmostEqual(p[1], q[1])

        # 顺时针（正角）时，局部 +x 方向在图像上朝右下
        corners45 = rotated_corners(50, 50, 20, 20, 45)
        top_left, top_right = corners45[0], corners45[1]
        self.assertAlmostEqual(top_right[0] - top_left[0], 20 * math.cos(math.radians(45)))
        self.assertAlmostEqual(top_right[1] - top_left[1], 20 * math.sin(math.radians(45)))

    def test_point_in_box_rotated(self):
        box = {'cx': 50, 'cy': 50, 'w': 40, 'h': 10, 'angle': 45}
        self.assertTrue(point_in_box(50, 50, box))
        # 沿局部 x 轴 15px 的点在框内（半宽 20）
        x, y = local_to_world(box, 15, 0)
        self.assertTrue(point_in_box(x, y, box))
        # 沿局部 y 轴 8px 的点在框外（半高 5）
        x, y = local_to_world(box, 0, 8)
        self.assertFalse(point_in_box(x, y, box))

    def test_constrain_rotated_box_keeps_box_inside_image(self):
        box = {'cx': 5, 'cy': 5, 'w': 40, 'h': 20, 'angle': 0}
        fixed = constrain_rotated_box(box, 100, 100)
        for x, y in box_corners(fixed):
            self.assertGreaterEqual(x, -1e-6)
            self.assertLessEqual(x, 100 + 1e-6)
            self.assertGreaterEqual(y, -1e-6)
            self.assertLessEqual(y, 100 + 1e-6)
        # 比图片还大的框会被等比缩小
        huge = constrain_rotated_box({'cx': 50, 'cy': 50, 'w': 300, 'h': 150, 'angle': 30},
                                     100, 100)
        for x, y in box_corners(huge):
            self.assertGreaterEqual(x, -1e-6)
            self.assertLessEqual(x, 100 + 1e-6)
            self.assertGreaterEqual(y, -1e-6)
            self.assertLessEqual(y, 100 + 1e-6)

    def test_resize_rotated_box_in_local_coordinates(self):
        box = {'cx': 50, 'cy': 50, 'w': 40, 'h': 20, 'angle': 0}
        resized = resize_rotated_box(box, 'r', 90, 50, 100, 100)
        self.assertAlmostEqual(resized['cx'], 60)
        self.assertAlmostEqual(resized['w'], 60)
        self.assertAlmostEqual(resized['h'], 20)
        self.assertAlmostEqual(resized['angle'], 0)

        # 旋转 90° 后拖局部 'r'（世界方向向下）：宽度沿世界 y 变化
        rotated = {'cx': 50, 'cy': 50, 'w': 40, 'h': 20, 'angle': 90}
        resized = resize_rotated_box(rotated, 'r', 50, 90, 100, 100)
        self.assertAlmostEqual(resized['w'], 60)
        self.assertAlmostEqual(resized['h'], 20)
        self.assertAlmostEqual(resized['angle'], 90)
        self.assertAlmostEqual(resized['cx'], 50)
        self.assertAlmostEqual(resized['cy'], 60)

        # 拖过对面导致宽高小于最小尺寸时被夹住
        tiny = resize_rotated_box(box, 'r', 50, 50, 100, 100)
        self.assertGreaterEqual(tiny['w'], 2.0)
        self.assertEqual(set(handle_local_points(40, 20)),
                         {'tl', 't', 'tr', 'r', 'br', 'b', 'bl', 'l'})


class ObbFileTests(unittest.TestCase):
    def setUp(self):
        self.context = isolated_settings()
        self.root = Path(self.context.__enter__())
        self.addCleanup(self.context.__exit__, None, None, None)

    def write_json(self, name, payload):
        path = self.root / name
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        return path

    def test_build_and_read_roundtrip(self):
        boxes = [{'class_id': 0, 'class_name': 'cat', 'cx': 50, 'cy': 40, 'w': 20,
                  'h': 10, 'angle': 30},
                 {'class_id': 1, 'class_name': 'dog', 'cx': 20, 'cy': 30, 'w': 10,
                  'h': 10, 'angle': -45}]
        path = self.root / '001.json'
        img_path = self.root / '001.png'
        write_obb_json(path, boxes, img_path, 100, 100)
        data = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(data['imageWidth'], 100)
        self.assertEqual(data['imageHeight'], 100)
        self.assertEqual(data['imagePath'], '001.png')
        self.assertIsNone(data['imageData'])
        self.assertEqual(len(data['shapes']), 2)
        for original, shape in zip(boxes, data['shapes']):
            self.assertEqual(shape['shape_type'], 'rotation')
            self.assertEqual(shape['label'], original['class_name'])
            self.assertEqual(len(shape['points']), 4)
            self.assertIsNone(shape['score'])
            self.assertIsNone(shape['group_id'])
            self.assertEqual(shape['flags'], {})
            self.assertEqual(shape['attributes'], {})
            self.assertFalse(shape['difficult'])
            # X-AnyLabeling direction：p0 -> p1 方向角（弧度，0～2π）
            expected = math.radians(original['angle']) % (2 * math.pi)
            self.assertAlmostEqual(shape['direction'], expected, places=4)
            for x, y in shape['points']:
                self.assertGreaterEqual(x, 0)
                self.assertLessEqual(x, 100)
                self.assertGreaterEqual(y, 0)
                self.assertLessEqual(y, 100)

        rows = read_obb_annotations(path)
        self.assertEqual([r['label'] for r in rows], ['cat', 'dog'])
        self.assertEqual(len(rows[0]['corners']), 4)
        loaded = read_obb_objects(path, 100, 100, ['cat', 'dog'])
        for original, got in zip(boxes, loaded):
            self.assertEqual(got['class_name'], original['class_name'])
            self.assertEqual(got['class_id'], original['class_id'])
            self.assertAlmostEqual(got['cx'], original['cx'], places=3)
            self.assertAlmostEqual(got['cy'], original['cy'], places=3)
            self.assertAlmostEqual(got['w'], original['w'], places=3)
            self.assertAlmostEqual(got['h'], original['h'], places=3)
            self.assertAlmostEqual(got['angle'], original['angle'], places=2)
        # 没有类别表时类别名仍从 JSON label 保留，class_id 为 -1
        no_classes = read_obb_objects(path, 100, 100)
        self.assertEqual(no_classes[0]['class_name'], 'cat')
        self.assertEqual(no_classes[0]['class_id'], -1)

    def test_read_xanylabeling_example_and_preserve_metadata(self):
        example = {
            'version': '2.3.5', 'flags': {'source': 'xany'},
            'shapes': [{
                'direction': 6.153185307179589, 'label': 'nikuai', 'score': 0.91,
                'points': [[10, 10], [50, 10], [50, 30], [10, 30]],
                'group_id': 3, 'description': '备注', 'difficult': True,
                'shape_type': 'rotation', 'flags': {'occluded': True},
                'attributes': {'color': 'red'},
            }],
            'imagePath': '001.png', 'imageData': None,
            'imageHeight': 100, 'imageWidth': 100,
        }
        path = self.write_json('example.json', example)
        rows = read_obb_annotations(path)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row['label'], 'nikuai')
        self.assertEqual(row['group_id'], 3)
        self.assertEqual(row['description'], '备注')
        self.assertTrue(row['difficult'])
        self.assertEqual(row['shape_flags'], {'occluded': True})
        self.assertEqual(row['attributes'], {'color': 'red'})

        loaded = read_obb_objects(path, 100, 100, ['nikuai'])
        self.assertEqual(loaded[0]['class_id'], 0)
        self.assertAlmostEqual(loaded[0]['cx'], 30)
        self.assertAlmostEqual(loaded[0]['cy'], 20)
        self.assertAlmostEqual(loaded[0]['w'], 40)
        self.assertAlmostEqual(loaded[0]['h'], 20)
        self.assertAlmostEqual(loaded[0]['angle'], 0)
        # 再保存仍保留这些附加字段
        out = self.root / 'out.json'
        write_obb_json(out, loaded, self.root / '001.png', 100, 100)
        shape = json.loads(out.read_text(encoding='utf-8'))['shapes'][0]
        self.assertEqual(shape['label'], 'nikuai')
        self.assertEqual(shape['group_id'], 3)
        self.assertEqual(shape['description'], '备注')
        self.assertTrue(shape['difficult'])
        self.assertEqual(shape['flags'], {'occluded': True})
        self.assertEqual(shape['attributes'], {'color': 'red'})
        self.assertEqual(shape['score'], 0.91)

    def test_read_rejects_non_rotation_content(self):
        base = {'label': 'cat', 'shape_type': 'rotation',
                'points': [[10, 10], [30, 10], [30, 30], [10, 30]]}
        bad_cases = {
            'not_json': '{ bad json',
            'not_dict': '[]',
            'no_shapes': json.dumps({'version': '2.4.0'}),
            'shapes_not_list': json.dumps({'shapes': {}}),
            'shape_not_dict': json.dumps({'shapes': ['x']}),
            'polygon': json.dumps({'shapes': [
                {'label': 'cat', 'shape_type': 'polygon', 'points': [[10, 10], [30, 10], [30, 30]]}]}),
            'rectangle': json.dumps({'shapes': [
                {'label': 'cat', 'shape_type': 'rectangle', 'points': [[10, 10], [30, 30]]}]}),
            'missing_type': json.dumps({'shapes': [
                {'label': 'cat', 'points': base['points']}]}),
            'missing_label': json.dumps({'shapes': [
                {**base, 'label': '  '}]}),
            'three_points': json.dumps({'shapes': [
                {**base, 'points': [[10, 10], [30, 10], [30, 30]]}]}),
            'five_points': json.dumps({'shapes': [
                {**base, 'points': [[10, 10], [30, 10], [30, 30], [10, 30], [12, 12]]}]}),
            'bad_point': json.dumps({'shapes': [
                {**base, 'points': [[10], [30, 10], [30, 30], [10, 30]]}]}),
            'nonnumeric': json.dumps({'shapes': [
                {**base, 'points': [['a', 10], [30, 10], [30, 30], [10, 30]]}]}),
            'nan': json.dumps({'shapes': [
                {**base, 'points': [['NaN', 10], [30, 10], [30, 30], [10, 30]]}]}),
            'zero_area': json.dumps({'shapes': [
                {**base, 'points': [[10, 10], [10, 10], [10, 10], [10, 10]]}]}),
            'not_rectangle': json.dumps({'shapes': [
                {**base, 'points': [[10, 10], [30, 10], [35, 30], [10, 30]]}]}),
        }
        for name, text in bad_cases.items():
            path = self.root / f'{name}.json'
            path.write_text(text, encoding='utf-8')
            with self.subTest(name=name), self.assertRaises(LabelFormatError):
                read_obb_annotations(path)
        # 空 shapes 是合法的空标注
        empty = self.write_json('empty.json', {'shapes': []})
        self.assertEqual(read_obb_annotations(empty), [])
        self.assertEqual(read_obb_objects(empty, 100, 100), [])

    def test_build_rejects_invalid_box(self):
        good = {'class_id': 0, 'class_name': 'cat', 'cx': 50, 'cy': 50,
                'w': 20, 'h': 20, 'angle': 0}
        with self.assertRaises(ValueError):
            build_obb_payload([{**good, 'class_name': '  '}], 'a.png', 'a.json', 100, 100)
        with self.assertRaises(ValueError):
            build_obb_payload([{**good, 'w': 0}], 'a.png', 'a.json', 100, 100)
        with self.assertRaises(ValueError):
            build_obb_payload([good], 'a.png', 'a.json', 0, 100)
        with self.assertRaises(ValueError):
            build_obb_payload([{**good, 'cx': float('nan')}], 'a.png', 'a.json', 100, 100)
        # 不在类别表里的 label 依然可写入（JSON 直接记录类别名）
        payload = build_obb_payload([{**good, 'class_name': 'new_class'}],
                                    'images/a.png', 'labels/a.json', 100, 100)
        self.assertEqual(payload['shapes'][0]['label'], 'new_class')
        self.assertEqual(payload['imagePath'], '../images/a.png')


class RotatedModuleTests(unittest.TestCase):
    def setUp(self):
        self.app = get_app()
        self.settings_context = isolated_settings()
        self.root = self.settings_context.__enter__()
        self.addCleanup(self.settings_context.__exit__, None, None, None)
        self.parent = QWidget()
        self.tab = QWidget(self.parent)
        self.module = RotatedModule(self.parent)
        self.module.init_ui(self.tab)
        self.addCleanup(self.parent.deleteLater)
        for name in ('warning', 'critical', 'question'):
            patcher = patch.object(QMessageBox, name)
            mock = patcher.start()
            self.addCleanup(patcher.stop)
            setattr(self, name, mock)

    # ---- helpers ----

    def make_dataset(self, name='dataset', obb_boxes=None, obb_raw=None,
                     classes=('cat', 'dog'), layout='flat'):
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
        if obb_boxes is not None:
            write_obb_json(labels / '001.json', obb_boxes, images / '001.png', 100, 100)
        if obb_raw is not None:
            (labels / '001.json').write_text(obb_raw, encoding='utf-8')
        if classes:
            cls_file = self.root / f'{name}_classes.txt'
            cls_file.write_text('\n'.join(classes) + '\n', encoding='utf-8')
            self.assertTrue(self.module.load_classes(str(cls_file)))
        self.module.dataset_dir_edit.setText(str(folder))
        self.assertTrue(self.module.load_dataset())
        self.assertTrue(self.module.load_image_data(0))
        self.screen(0, 0)
        return folder

    @staticmethod
    def cat_box(cx=50, cy=50, w=20, h=20, angle=0, name='cat'):
        return {'class_name': name, 'cx': cx, 'cy': cy, 'w': w, 'h': h, 'angle': angle}

    def screen(self, x=0, y=0):
        """固定 1:1 视图，把图像坐标直接当屏幕坐标使用。"""
        self.module.scale_factor = 1.0
        self.module.offset = QPointF(x, y)
        self.module.auto_fit = False

    def press_key(self, key, mods=Qt.KeyboardModifier.NoModifier, text=''):
        self.module.on_key_press(key_event(key, text, mods))

    def drag_draw(self, x1, y1, x2, y2):
        self.module.enable_draw_box(True)
        self.module.on_mouse_press(FakeMouse(x1, y1))
        self.module.on_mouse_move(FakeMouse(x2, y2))
        self.module.on_mouse_release(FakeMouse(x2, y2))

    # ---- tests ----

    def test_draw_then_rotate_shortcuts_and_c_double_semantics(self):
        self.make_dataset()
        module = self.module
        self.assertEqual(module.classes, ['cat', 'dog'])
        self.assertEqual(module.boxes, [])
        module.set_active_class('cat')

        # W 进入绘制模式
        self.press_key(Qt.Key.Key_W)
        self.assertTrue(module.drawing)
        self.assertTrue(module.btn_draw_box.isChecked())

        # 拖出矩形 -> 自动选中并退出绘制，便于立即旋转
        module.on_mouse_press(FakeMouse(20, 30))
        module.on_mouse_move(FakeMouse(60, 70))
        module.on_mouse_release(FakeMouse(60, 70))
        self.assertEqual(len(module.boxes), 1)
        box = module.boxes[0]
        self.assertEqual(box['class_name'], 'cat')
        self.assertAlmostEqual(box['cx'], 40)
        self.assertAlmostEqual(box['cy'], 50)
        self.assertAlmostEqual(box['w'], 40)
        self.assertAlmostEqual(box['h'], 40)
        self.assertAlmostEqual(box['angle'], 0)
        self.assertEqual(module.selected_box_index, 0)
        self.assertFalse(module.drawing)
        self.assertTrue(module.is_modified)
        self.assertEqual(module.image_list_data[0]['annot_count'], 1)

        # 小幅度 1°、大幅度 5°：Z 逆时针 5°，X 逆时针 1°，C 顺时针 1°，V 顺时针 5°
        self.assertEqual(ROTATE_SMALL, 1.0)
        self.assertEqual(ROTATE_LARGE, 5.0)
        self.press_key(Qt.Key.Key_Z)
        self.assertAlmostEqual(module.boxes[0]['angle'], -5.0)
        self.press_key(Qt.Key.Key_X)
        self.assertAlmostEqual(module.boxes[0]['angle'], -6.0)
        self.press_key(Qt.Key.Key_C)
        self.assertAlmostEqual(module.boxes[0]['angle'], -5.0)
        self.press_key(Qt.Key.Key_V)
        self.assertAlmostEqual(module.boxes[0]['angle'], 0.0)
        self.assertTrue(module.btn_crosshair.isChecked())  # 选中框时 C 不切十字线

        # 未选中框时 C 仍是十字线开关，H 始终可开关十字线
        self.press_key(Qt.Key.Key_Escape)
        self.assertEqual(module.selected_box_index, -1)
        self.press_key(Qt.Key.Key_C)
        self.assertFalse(module.btn_crosshair.isChecked())
        self.assertFalse(module.crosshair_on)
        self.assertAlmostEqual(module.boxes[0]['angle'], 0)
        self.press_key(Qt.Key.Key_C)
        self.assertTrue(module.crosshair_on)
        self.press_key(Qt.Key.Key_H)
        self.assertFalse(module.crosshair_on)
        self.press_key(Qt.Key.Key_H)
        self.assertTrue(module.crosshair_on)

        # 未选中框按旋转键只提示，不修改框
        before = copy.deepcopy(module.boxes)
        self.assertFalse(module.rotate_selected(ROTATE_SMALL))
        self.assertEqual(module.boxes, before)
        self.assertIn('先点选', module.status_label.text())

        # 旋转把框推出图像时自动夹回图内
        module.selected_box_index = 0
        module.rotate_selected(45)
        for x, y in box_corners(module.boxes[0]):
            self.assertGreaterEqual(x, -1e-6)
            self.assertLessEqual(x, 100 + 1e-6)
            self.assertGreaterEqual(y, -1e-6)
            self.assertLessEqual(y, 100 + 1e-6)

    def test_draw_ignored_while_rotate_keys_and_tiny_box(self):
        self.make_dataset()
        module = self.module
        module.set_active_class('dog')
        module.enable_draw_box(True)
        self.assertEqual(module.selected_box_index, -1)
        # 绘制过程中 Z/X/C/V 被忽略（不旋转未完成的框）
        module.on_mouse_press(FakeMouse(10, 10))
        module.on_mouse_move(FakeMouse(30, 30))
        self.press_key(Qt.Key.Key_Z)
        self.assertEqual(module.boxes, [])
        # 拖得太小 -> 忽略
        module.on_mouse_move(FakeMouse(11, 11))
        module.on_mouse_release(FakeMouse(11, 11))
        self.assertEqual(module.boxes, [])
        self.assertIn('框太小', module.status_label.text())
        self.assertTrue(module.drawing)  # 仍在绘制模式，可以继续拖

    def test_undo_covers_draw_rotate_move_delete_class_clear_and_ctrl_z(self):
        existing = [self.cat_box()]
        folder = self.make_dataset(obb_boxes=existing)
        module = self.module
        self.assertEqual(len(module.boxes), 1)
        self.assertAlmostEqual(module.boxes[0]['cx'], 50)
        self.assertFalse(module.is_modified)

        # 绘制 -> Ctrl+Z 回到磁盘一致状态
        module.set_active_class('dog')
        self.drag_draw(5, 5, 25, 25)
        self.assertEqual(len(module.boxes), 2)
        self.assertTrue(module.is_modified)
        self.press_key(Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(len(module.boxes), 1)
        self.assertFalse(module.is_modified)
        self.assertEqual(module.image_list_data[0]['annot_count'], 1)

        # 旋转 2 步 -> 撤销 2 步回到 0°，并恢复未修改
        module.selected_box_index = 0
        self.press_key(Qt.Key.Key_Z)
        self.assertAlmostEqual(module.boxes[0]['angle'], -5)
        self.press_key(Qt.Key.Key_Z)
        self.assertAlmostEqual(module.boxes[0]['angle'], -10)
        self.assertTrue(module.undo())
        self.assertAlmostEqual(module.boxes[0]['angle'], -5)
        self.assertTrue(module.undo())
        self.assertAlmostEqual(module.boxes[0]['angle'], 0)
        self.assertFalse(module.is_modified)

        # 删除 -> 撤销恢复
        module.selected_box_index = 0
        module.delete_selected_box()
        self.assertEqual(module.boxes, [])
        self.assertTrue(module.undo())
        self.assertEqual(len(module.boxes), 1)
        self.assertEqual(module.boxes[0]['class_name'], 'cat')

        # 改类别 -> 撤销恢复
        self.assertTrue(module._change_box_class(0, 'dog'))
        self.assertEqual(module.boxes[0]['class_name'], 'dog')
        self.assertEqual(module.boxes[0]['class_id'], 1)
        self.assertTrue(module.undo())
        self.assertEqual(module.boxes[0]['class_name'], 'cat')
        self.assertEqual(module.boxes[0]['class_id'], 0)

        # 清空 -> 撤销恢复
        self.question.return_value = QMessageBox.StandardButton.Yes
        module.clear_all_boxes()
        self.assertEqual(module.boxes, [])
        self.assertTrue(module.undo())
        self.assertEqual(len(module.boxes), 1)

        # 鼠标拖动移动 -> 撤销恢复（有变化才入栈）
        self.screen(0, 0)
        module.on_mouse_press(FakeMouse(50, 50))
        self.assertEqual(module.selected_box_index, 0)
        module.on_mouse_move(FakeMouse(60, 60))
        module.on_mouse_release(FakeMouse(60, 60))
        self.assertAlmostEqual(module.boxes[0]['cx'], 60)
        self.assertTrue(module.undo())
        self.assertAlmostEqual(module.boxes[0]['cx'], 50)
        self.assertFalse(module.is_modified)

        # 历史清空后再撤销只提示
        module._undo.clear()
        self.assertFalse(module.undo())
        self.assertIn('没有可撤销', module.status_label.text())

    def test_move_without_change_does_not_push_undo(self):
        existing = [self.cat_box()]
        self.make_dataset(obb_boxes=existing)
        module = self.module
        self.screen(0, 0)
        module.on_mouse_press(FakeMouse(50, 50))
        module.on_mouse_release(FakeMouse(50, 50))
        self.assertEqual(len(module._undo), 0)
        self.assertFalse(module.is_modified)

    def test_save_roundtrip_and_ultralytics_layout(self):
        folder = self.make_dataset(layout='ultralytics')
        module = self.module
        module.set_active_class('cat')
        self.drag_draw(10, 20, 50, 60)
        module.selected_box_index = 0
        module.rotate_selected(30)
        self.assertTrue(module.save_annotation())
        self.assertFalse(module.is_modified)
        label_path = folder / 'labels' / 'train' / '001.json'
        self.assertTrue(label_path.is_file())
        self.assertFalse((folder / 'images' / 'train' / '001.json').exists())
        payload = json.loads(label_path.read_text(encoding='utf-8'))
        self.assertEqual(payload['imagePath'], '../../images/train/001.png')
        self.assertEqual(payload['imageWidth'], 100)
        self.assertEqual(payload['imageHeight'], 100)
        self.assertEqual(len(payload['shapes']), 1)
        shape = payload['shapes'][0]
        self.assertEqual(shape['shape_type'], 'rotation')
        self.assertEqual(shape['label'], 'cat')
        self.assertEqual(len(shape['points']), 4)
        reloaded = read_obb_objects(label_path, 100, 100, ['cat', 'dog'])[0]
        self.assertAlmostEqual(reloaded['angle'], 30, places=2)
        self.assertAlmostEqual(reloaded['cx'], 30, places=2)
        self.assertAlmostEqual(reloaded['cy'], 40, places=2)
        self.assertEqual(reloaded['class_name'], 'cat')
        # 保存后列表计数同步
        self.assertEqual(module.image_list_data[0]['annot_count'], 1)
        self.assertTrue(module.image_list_data[0]['has_annotation'])

    def test_change_class_via_double_click(self):
        existing = [self.cat_box()]
        self.make_dataset(obb_boxes=existing)
        module = self.module
        self.screen(0, 0)
        with patch.object(QInputDialog, 'getItem', return_value=('dog', True)) as dialog:
            module.on_mouse_double_click(FakeMouse(50, 50))
        dialog.assert_called_once()
        self.assertEqual(module.boxes[0]['class_name'], 'dog')
        self.assertEqual(module.boxes[0]['class_id'], 1)
        self.assertTrue(module.undo())
        self.assertEqual(module.boxes[0]['class_name'], 'cat')

    def test_bad_label_file_blocks_save_and_keeps_original(self):
        bad = json.dumps({'shapes': [{'label': 'cat', 'shape_type': 'polygon',
                                      'points': [[10, 10], [30, 10], [30, 30]]}]})
        folder = self.make_dataset(obb_raw=bad)
        module = self.module
        self.assertIsNotNone(module._label_load_error)
        self.assertIn('rotation', module._label_load_error)
        self.assertEqual(module.boxes, [])
        self.assertFalse(module.btn_save_annot.isEnabled())
        # 即使外部强行调用保存也会被拒绝，文件内容保持原样
        self.assertFalse(module.save_annotation())
        self.assertEqual((folder / '001.json').read_text(encoding='utf-8'), bad)
        self.warning.assert_called()

    def test_json_labels_populate_classes_without_classes_file(self):
        folder = self.make_dataset(obb_boxes=[self.cat_box(), self.cat_box(20, 20, 10, 10, 0, 'dog')],
                                   classes=None)
        module = self.module
        self.assertIn('cat', module.classes)
        self.assertIn('dog', module.classes)
        self.assertEqual([b['class_name'] for b in module.boxes], ['cat', 'dog'])
        self.assertEqual(module.boxes[1]['class_id'], module.classes.index('dog'))
        self.assertTrue(all(b['class_id'] >= 0 for b in module.boxes))
        # 无类别文件也能直接保存 JSON
        module.selected_box_index = 0
        module.rotate_selected(10)
        self.assertTrue(module.save_annotation())
        payload = json.loads((folder / '001.json').read_text(encoding='utf-8'))
        self.assertEqual([s['label'] for s in payload['shapes']], ['cat', 'dog'])
        self.assertAlmostEqual(payload['shapes'][0]['direction'], math.radians(10), places=4)


if __name__ == '__main__':
    unittest.main()
