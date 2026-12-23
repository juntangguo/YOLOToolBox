import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.support import isolated_settings

import numpy as np

from core.predict import (
    DEFAULT_CONF, DEFAULT_IOU, PredictionError, _to_plain, load_model,
    predict_boxes, predict_polygons,
)


def fake_result(boxes=(), masks_xy=None, names=None):
    """最小 Results 替身：boxes=[(cls, conf, x1, y1, x2, y2), ...]。"""
    result = SimpleNamespace(
        names={0: 'cat', 1: 'dog'} if names is None else names,
        boxes=SimpleNamespace(
            xyxy=[[b[2], b[3], b[4], b[5]] for b in boxes],
            conf=[b[1] for b in boxes],
            cls=[b[0] for b in boxes],
        ),
        masks=None if masks_xy is None else SimpleNamespace(xy=masks_xy),
    )
    return result


class FakeModel:
    def __init__(self, results, names=None):
        self.results = results
        self.names = names
        self.calls = []

    def __call__(self, image, **kwargs):
        self.calls.append((image, kwargs))
        return self.results


class TensorLike:
    """带 detach/cpu/numpy/tolist 链式方法的张量替身。"""

    def __init__(self, values):
        self.values = values
        self.chained = []

    def detach(self):
        self.chained.append('detach')
        return self

    def cpu(self):
        self.chained.append('cpu')
        return self

    def numpy(self):
        self.chained.append('numpy')
        return self

    def tolist(self):
        self.chained.append('tolist')
        return self.values


class PredictHelperTests(unittest.TestCase):
    def test_to_plain_handles_none_list_and_tensor_like(self):
        self.assertEqual(_to_plain(None), [])
        self.assertEqual(_to_plain([1, 2]), [1, 2])
        tensor = TensorLike([[1, 2]])
        self.assertEqual(_to_plain(tensor), [[1, 2]])
        self.assertEqual(tensor.chained, ['detach', 'cpu', 'numpy', 'tolist'])

    def test_load_model_validates_path_and_wraps_factory(self):
        with isolated_settings() as root:
            with self.assertRaises(PredictionError):
                load_model('')
            with self.assertRaises(PredictionError):
                load_model(str(root / 'missing.pt'))
            model_file = root / 'best.pt'
            model_file.write_bytes(b'fake')
            fake_cls = Mock(return_value='loaded-model')
            with patch.dict(sys.modules, {'ultralytics': SimpleNamespace(YOLO=fake_cls)}):
                self.assertEqual(load_model(str(model_file)), 'loaded-model')
            fake_cls.assert_called_once_with(str(model_file))

            failing = Mock(side_effect=RuntimeError('boom'))
            with patch.dict(sys.modules, {'ultralytics': SimpleNamespace(YOLO=failing)}):
                with self.assertRaises(PredictionError) as ctx:
                    load_model(str(model_file))
            self.assertIn('模型加载失败', str(ctx.exception))


class PredictBoxesTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((100, 200, 3), np.uint8)

    def test_predict_boxes_converts_clips_and_filters(self):
        result = fake_result([
            (0, 0.9, 10, 20, 40, 60),        # 正常
            (1, 0.8, -10, -5, 30, 120),      # 越界 -> 裁剪到图内
            (0, 0.7, 50, 50, 50, 80),        # 宽为 0 -> 跳过
            (1, 0.6, 10, 10, 10.0000001, 20),  # 退化 -> 跳过
        ])
        model = FakeModel([result])
        preds = predict_boxes(model, self.image, conf=0.3, iou=0.5)
        self.assertEqual(len(model.calls), 1)
        image_arg, kwargs = model.calls[0]
        self.assertIs(image_arg, self.image)
        self.assertEqual(kwargs, {'conf': 0.3, 'iou': 0.5, 'verbose': False})
        self.assertEqual(len(preds), 2)
        first, second = preds
        self.assertEqual(first['class_name'], 'cat')
        self.assertEqual(first['class_id'], 0)
        self.assertAlmostEqual(first['confidence'], 0.9)
        self.assertEqual((first['x1'], first['y1'], first['x2'], first['y2']),
                         (10.0, 20.0, 40.0, 60.0))
        self.assertEqual(second['class_name'], 'dog')
        self.assertEqual((second['x1'], second['y1'], second['x2'], second['y2']),
                         (0.0, 0.0, 30.0, 100.0))

    def test_names_fallbacks_and_tensor_like_values(self):
        result = fake_result(names=None)
        result.names = None
        boxes = SimpleNamespace(
            xyxy=TensorLike([[5, 5, 25, 25]]),
            conf=TensorLike([0.5]),
            cls=TensorLike([7]),
        )
        result.boxes = boxes
        model = FakeModel([result], names=['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'])
        preds = predict_boxes(model, self.image)
        self.assertEqual(len(preds), 1)
        self.assertEqual(preds[0]['class_name'], 'h')
        self.assertEqual(preds[0]['class_id'], 7)

        # 模型与结果都没有类别名 -> 类#id
        result.names = None
        model = FakeModel([result])
        self.assertEqual(predict_boxes(model, self.image)[0]['class_name'], '类#7')

        # names 为列表也可用
        result.names = ['x', 'y']
        result.boxes = SimpleNamespace(xyxy=[[5, 5, 25, 25]], conf=[0.5], cls=[1])
        self.assertEqual(predict_boxes(FakeModel([result]), self.image)[0]['class_name'], 'y')

    def test_multiple_results_and_empty_boxes(self):
        image = np.zeros((100, 100, 3), np.uint8)
        model = FakeModel([fake_result([(0, 0.9, 1, 1, 10, 10)]),
                           fake_result([])])
        self.assertEqual(len(predict_boxes(model, image)), 1)
        empty = SimpleNamespace(names={}, boxes=None)
        self.assertEqual(predict_boxes(FakeModel([empty]), image), [])

    def test_errors_are_wrapped(self):
        with self.assertRaises(PredictionError):
            predict_boxes(None, self.image)
        with self.assertRaises(PredictionError):
            predict_boxes(FakeModel([]), None)

        def boom(image, **kwargs):
            raise RuntimeError('inference failed')

        with self.assertRaises(PredictionError) as ctx:
            predict_boxes(boom, self.image)
        self.assertIn('模型预测失败', str(ctx.exception))

    def test_defaults(self):
        self.assertEqual(DEFAULT_CONF, 0.25)
        self.assertEqual(DEFAULT_IOU, 0.45)


class PredictPolygonsTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((100, 100, 3), np.uint8)

    def test_uses_mask_contours_when_present(self):
        contours = [
            [[10, 10], [50, 10], [50, 50], [10, 50], [10, 10]],   # 闭合重复点被移除
            [[0, 0], [10, 0], [0, 0]],                            # 面积 0 -> 跳过
            [[1, 1], [2, 1]],                                     # 不足 3 点 -> 跳过
            [[-5, -5], [20, -5], [20, 20], [20, 20], [0, 20]],    # 越界裁剪 + 连续重复点
        ]
        result = fake_result([(0, 0.9, 0, 0, 1, 1), (0, 0.8, 0, 0, 1, 1),
                              (1, 0.7, 0, 0, 1, 1), (1, 0.6, 0, 0, 1, 1)],
                             masks_xy=contours)
        preds = predict_polygons(FakeModel([result]), self.image)
        self.assertEqual(len(preds), 2)
        first, second = preds
        self.assertEqual(first['label'], 'cat')
        self.assertEqual(first['points'], [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0],
                                          [10.0, 50.0]])
        self.assertAlmostEqual(first['confidence'], 0.9)
        self.assertEqual(second['label'], 'dog')
        self.assertEqual(second['points'], [[0.0, 0.0], [20.0, 0.0], [20.0, 20.0],
                                            [0.0, 20.0]])
        self.assertEqual(len(second['points']), 4)

    def test_detection_model_boxes_become_rectangles(self):
        result = fake_result([(0, 0.9, 10, 20, 40, 60), (1, 0.5, 50, 50, 90, 80)])
        preds = predict_polygons(FakeModel([result]), self.image)
        self.assertEqual(len(preds), 2)
        self.assertEqual(preds[0]['label'], 'cat')
        self.assertEqual(preds[0]['points'],
                         [[10.0, 20.0], [40.0, 20.0], [40.0, 60.0], [10.0, 60.0]])
        self.assertEqual(preds[1]['label'], 'dog')
        self.assertAlmostEqual(preds[1]['confidence'], 0.5)

    def test_predict_polygons_errors(self):
        with self.assertRaises(PredictionError):
            predict_polygons(None, self.image)
        with self.assertRaises(PredictionError):
            predict_polygons(FakeModel([]), None)


if __name__ == '__main__':
    unittest.main()
