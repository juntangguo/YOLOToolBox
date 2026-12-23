# -*- coding: utf-8 -*-
"""模型预测小模块（数据集标注 / 分割标注共用）

流程：标注页左侧「模型预测」→ 点击「加载模型」选择 .pt →
对当前图片推理 → 返回预测结果供标注页加到图上并写入对应标签文件。

- ``predict_boxes``   ：检测 / 分割模型都读取 boxes，返回像素坐标检测框；
- ``predict_polygons``：分割模型优先读取 ``masks.xy`` 多边形轮廓，
  检测模型没有掩码时把预测框转成四点多边形（矩形），供 Labelme JSON 使用。

本模块只做「模型 -> 普通 Python 数据」的转换，不碰任何文件；写盘与
未保存保护仍由各标注页原有逻辑负责。
"""
import math
from pathlib import Path

DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45


class PredictionError(RuntimeError):
    """模型加载或推理失败（消息可直接展示给用户）。"""


def load_model(model_path):
    """加载 YOLO 模型（延迟导入 ultralytics，避免未装依赖时影响启动）。"""
    text = str(model_path or '').strip()
    if not text:
        raise PredictionError("尚未选择模型文件")
    path = Path(text).expanduser()
    if not path.is_file():
        raise PredictionError(f"模型文件不存在：{path}")
    try:
        from ultralytics import YOLO
        return YOLO(str(path))
    except Exception as exc:  # ultralytics / torch 的加载异常类型很杂
        raise PredictionError(f"模型加载失败：{exc}") from exc


def _to_plain(value):
    """把 torch.Tensor / numpy 数组统一转成 Python 列表（兼容测试用的列表）。"""
    if value is None:
        return []
    for name in ('detach', 'cpu', 'numpy', 'tolist'):
        fn = getattr(value, name, None)
        if callable(fn):
            try:
                value = fn()
            except Exception:
                continue
    return value


def _result_names(result, model):
    """取模型的 {类别 id: 类别名}（优先取当前 result 自带的 names）。"""
    names = getattr(result, 'names', None)
    if not names:
        names = getattr(model, 'names', None)
    if isinstance(names, dict):
        out = {}
        for key, value in names.items():
            try:
                out[int(key)] = str(value)
            except (TypeError, ValueError):
                continue
        return out
    if isinstance(names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(names)}
    return {}


def _run_model(model, image, conf, iou):
    """调用模型并统一返回 Results 列表。"""
    if model is None:
        raise PredictionError("尚未加载模型")
    if image is None:
        raise PredictionError("当前没有可预测的图片")
    try:
        results = model(image, conf=float(conf), iou=float(iou), verbose=False)
    except Exception as exc:
        raise PredictionError(f"模型预测失败：{exc}") from exc
    if results is None:
        return []
    if isinstance(results, (list, tuple)):
        return list(results)
    return [results]


def _boxes_from_result(result, names, width, height):
    """把单个 Results 的 boxes 转成像素坐标检测框列表。"""
    boxes = getattr(result, 'boxes', None)
    if boxes is None:
        return []
    xyxy = _to_plain(getattr(boxes, 'xyxy', None))
    confs = _to_plain(getattr(boxes, 'conf', None))
    clss = _to_plain(getattr(boxes, 'cls', None))
    if not isinstance(xyxy, (list, tuple)) or not xyxy:
        return []

    predictions = []
    for i, row in enumerate(xyxy):
        try:
            x1, y1, x2, y2 = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
        except (TypeError, ValueError, IndexError):
            continue
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            continue
        x1 = max(0.0, min(x1, float(width)))
        x2 = max(0.0, min(x2, float(width)))
        y1 = max(0.0, min(y1, float(height)))
        y2 = max(0.0, min(y2, float(height)))
        if x2 - x1 <= 1e-6 or y2 - y1 <= 1e-6:
            continue
        try:
            cid = int(round(float(clss[i])))
        except (TypeError, ValueError, IndexError):
            cid = -1
        confidence = 0.0
        try:
            confidence = float(confs[i])
        except (TypeError, ValueError, IndexError):
            pass
        name = names.get(cid) or (f"类#{cid}" if cid >= 0 else "目标")
        predictions.append({
            'class_id': cid,
            'class_name': name,
            'confidence': confidence,
            'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
        })
    return predictions


def predict_boxes(model, image, conf=DEFAULT_CONF, iou=DEFAULT_IOU):
    """对一张 BGR 图像推理，返回像素坐标检测框列表。

    每项：``{'class_id', 'class_name', 'confidence', 'x1', 'y1', 'x2', 'y2'}``。
    """
    if image is None:
        raise PredictionError("当前没有可预测的图片")
    height, width = image.shape[:2]
    predictions = []
    for result in _run_model(model, image, conf, iou):
        predictions.extend(_boxes_from_result(result, _result_names(result, model),
                                              width, height))
    return predictions


def _clean_contour(raw_points, width, height):
    """清理掩码轮廓点：转 float、限制在图内、去掉连续重复点与末尾闭合点。"""
    cleaned = []
    for pt in raw_points or []:
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError, IndexError):
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        x = max(0.0, min(x, float(width)))
        y = max(0.0, min(y, float(height)))
        if cleaned and abs(cleaned[-1][0] - x) <= 1e-6 and abs(cleaned[-1][1] - y) <= 1e-6:
            continue
        cleaned.append([x, y])
    while len(cleaned) > 1 and abs(cleaned[0][0] - cleaned[-1][0]) <= 1e-6 \
            and abs(cleaned[0][1] - cleaned[-1][1]) <= 1e-6:
        cleaned.pop()
    return cleaned


def _polygon_area(points):
    total = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def predict_polygons(model, image, conf=DEFAULT_CONF, iou=DEFAULT_IOU):
    """对一张 BGR 图像推理，返回像素坐标多边形列表（Labelme polygon）。

    每项：``{'label', 'points': [[x, y], ...], 'confidence'}``。
    分割模型优先使用 ``masks.xy`` 轮廓；检测模型没有掩码时把预测框
    转为四点多边形（矩形），可直接写进 Labelme JSON。
    """
    if image is None:
        raise PredictionError("当前没有可预测的图片")
    height, width = image.shape[:2]
    polygons = []
    for result in _run_model(model, image, conf, iou):
        names = _result_names(result, model)
        masks = getattr(result, 'masks', None)
        mask_xy = _to_plain(getattr(masks, 'xy', None)) if masks is not None else []
        boxes = getattr(result, 'boxes', None)
        clss = _to_plain(getattr(boxes, 'cls', None)) if boxes is not None else []
        confs = _to_plain(getattr(boxes, 'conf', None)) if boxes is not None else []

        if isinstance(mask_xy, (list, tuple)) and mask_xy:
            for i, raw in enumerate(mask_xy):
                points = _clean_contour(_to_plain(raw), width, height)
                if len(points) < 3 or _polygon_area(points) <= 1e-6:
                    continue
                try:
                    cid = int(round(float(clss[i])))
                except (TypeError, ValueError, IndexError):
                    cid = -1
                confidence = 0.0
                try:
                    confidence = float(confs[i])
                except (TypeError, ValueError, IndexError):
                    pass
                polygons.append({
                    'label': names.get(cid) or (f"类#{cid}" if cid >= 0 else "目标"),
                    'points': points,
                    'confidence': confidence,
                })
            continue

        # 检测模型：预测框 -> 四点多边形
        for box in _boxes_from_result(result, names, width, height):
            polygons.append({
                'label': box['class_name'],
                'points': [
                    [box['x1'], box['y1']],
                    [box['x2'], box['y1']],
                    [box['x2'], box['y2']],
                    [box['x1'], box['y2']],
                ],
                'confidence': box['confidence'],
            })
    return polygons
