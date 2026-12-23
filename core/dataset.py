# -*- coding: utf-8 -*-
"""标注解析与类别色工具（数据集标注 / 分割标注 / 旋转框标注共用）

原「数据集管理」页面已移除，这里只保留各标注页需要的只读工具：
- ``class_color``：按类别名取深色画布上的叠加框颜色；
- ``read_xml_objects``：VOC XML 检测框解析（像素坐标）；
- ``read_txt_annotations`` / ``read_txt_objects``：YOLO 检测 TXT 解析（归一化 -> 像素）；
- ``read_class_names``：读取类别文件（.txt 每行一个类别 / .yaml names）。

解析函数只读取、不修改源文件；遇到无法完整解析的文件统一抛出
``LabelFormatError``，由调用方禁止覆盖保存，保护原始标注。
"""
import math
import xml.etree.ElementTree as ET
from pathlib import Path

from . import theme

# 类别色盘：叠加在深色画布上的框线（要亮、要分得开）
PALETTE = theme.PALETTE


def class_color(name):
    """预览框取色（深色画布用）"""
    return PALETTE[sum(ord(c) for c in str(name)) % len(PALETTE)]


def _name_from_id(cid, class_names=None):
    """txt class id -> 显示名"""
    if class_names is not None and 0 <= cid < len(class_names):
        return class_names[cid]
    return f"类#{cid}"


def _resolve_name(raw, class_names=None):
    """XML name 归一化：纯数字且已加载类别列表时回译为中文；否则保留原样"""
    s = (raw or '').strip()
    if not s:
        return None
    if s.isdigit() and class_names is not None:
        i = int(s)
        return class_names[i] if i < len(class_names) else f"类#{s}"
    return s


def read_class_names(file_path):
    """读取类别文件 -> [类别名]。

    - ``.txt``：每行一个类别名（第一个类别为 class_id 0）；
    - ``.yaml/.yml``：读取 ``names``（列表或从 0 开始的连续整数键字典）。
    空表、空类别名、重复类别名或非法结构抛出 ``ValueError``。
    """
    file_path = Path(file_path)
    if file_path.suffix.lower() in ('.yaml', '.yml'):
        import yaml
        try:
            data = yaml.safe_load(file_path.read_text(encoding='utf-8-sig'))
        except yaml.YAMLError as exc:
            raise ValueError(f"类别 YAML 无法解析: {exc}") from exc
        names = data.get('names') if isinstance(data, dict) else None
        if isinstance(names, dict):
            try:
                indexed = {int(k): str(v) for k, v in names.items()}
            except (TypeError, ValueError) as exc:
                raise ValueError("names 的键必须是从 0 开始的连续整数") from exc
            if len(indexed) != len(names) or sorted(indexed) != list(range(len(indexed))):
                raise ValueError("names 的键必须是从 0 开始的连续整数")
            names = [indexed[k] for k in range(len(indexed))]
        elif isinstance(names, list):
            names = [str(n) for n in names]
        else:
            raise ValueError("类别 YAML 必须包含 names 列表或字典")
    else:
        names = [line.strip() for line in file_path.read_text(encoding='utf-8-sig').splitlines()
                 if line.strip()]
    names = [name.strip() for name in names]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("类别表不能为空，类别名必须非空且不能重复")
    return names


class LabelFormatError(ValueError):
    """标注无法完整解析；调用方不能把不完整结果写回源文件。"""


def read_xml_objects(xml_path, class_names=None):
    """解析 VOC XML -> [{cls_id, name, x1,y1,x2,y2}]（像素坐标）"""
    objs = []
    try:
        root = ET.parse(str(xml_path)).getroot()
        if root.tag != 'annotation':
            raise ValueError("缺少 VOC annotation 根节点")
        # 读取 XML 内声明尺寸（若存在，供 txt 归一化）
        w_el, h_el = root.find('size/width'), root.find('size/height')
        img_w = int(w_el.text) if (w_el is not None and w_el.text) else None
        img_h = int(h_el.text) if (h_el is not None and h_el.text) else None
        for obj in root.findall('object'):
            name_el = obj.find('name')
            bnd = obj.find('bndbox')
            if name_el is None or bnd is None:
                raise ValueError("object 缺少 name 或 bndbox")
            raw = (name_el.text or '').strip()
            name = _resolve_name(raw, class_names)
            if not name:
                raise ValueError("object 类别名为空")
            x1, x2 = sorted((int(float(bnd.findtext('xmin'))),
                             int(float(bnd.findtext('xmax')))))
            y1, y2 = sorted((int(float(bnd.findtext('ymin'))),
                             int(float(bnd.findtext('ymax')))))
            if x2 <= x1 or y2 <= y1:
                raise ValueError("object 检测框宽高必须大于 0")
            # 类别索引：有类别表时按名称查；无类别表且为纯数字名时原样当索引（历史遗留）
            if class_names is not None:
                cid = class_names.index(name) if name in class_names else -1
            else:
                cid = int(raw) if raw.isdigit() else -1
            objs.append({'cls_id': cid, 'name': name, 'raw': raw,
                         'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'w': img_w, 'h': img_h})
    except (OSError, ET.ParseError, ValueError, TypeError, OverflowError) as exc:
        raise LabelFormatError(f"{Path(xml_path).name} 不是有效的 VOC 检测标注: {exc}") from exc
    return objs


def read_txt_annotations(txt_path):
    """读取检测框 TXT，先验证整文件，拒绝其他任务格式与非法坐标。"""
    txt_path = Path(txt_path)
    try:
        text = txt_path.read_text(encoding='utf-8-sig')
    except (OSError, UnicodeError) as exc:
        raise LabelFormatError(f"无法读取 {txt_path.name}: {exc}") from exc
    rows = []
    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        reason = None
        if len(parts) != 5:
            reason = "检测标注必须恰好为 5 列：class_id cx cy width height"
        else:
            try:
                if not parts[0].isascii() or not parts[0].isdigit():
                    raise ValueError("类别 ID 必须是十进制非负整数")
                cid = int(parts[0])
                cx, cy, bw, bh = (float(v) for v in parts[1:])
                if cid < 0:
                    reason = "class_id 必须是非负整数"
                elif not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
                    reason = "坐标必须为有限数值"
                elif not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                    reason = "中心坐标须在 0～1，宽高须大于 0 且不超过 1"
                # 六位小数保存会产生至多约 1e-6 的边界误差。
                elif (cx - bw / 2 < -1e-6 or cy - bh / 2 < -1e-6
                      or cx + bw / 2 > 1 + 1e-6 or cy + bh / 2 > 1 + 1e-6):
                    reason = "检测框超出图片边界"
            except (ValueError, OverflowError):
                reason = "class_id 必须是整数，坐标必须是数值"
        if reason:
            raise LabelFormatError(f"{txt_path.name} 第 {line_no} 行：{reason}")
        rows.append((cid, cx, cy, bw, bh))
    return rows


def read_txt_objects(txt_path, img_w, img_h, class_names=None):
    """完整验证检测 TXT 后换算为像素；无效文件抛出 LabelFormatError。"""
    objs = []
    for cid, cx, cy, bw, bh in read_txt_annotations(txt_path):
        # 用 round 而非 int()：1/480 这类归一化值有浮点噪声，截断会造成 1px 系统性偏移，
        # 导致 XML->TXT->XML 往返坐标漂移。
        x1 = int(round(max(0.0, (cx - bw / 2.0) * img_w)))
        y1 = int(round(max(0.0, (cy - bh / 2.0) * img_h)))
        x2 = int(round(min(float(img_w), (cx + bw / 2.0) * img_w)))
        y2 = int(round(min(float(img_h), (cy + bh / 2.0) * img_h)))
        objs.append({'cls_id': cid, 'name': _name_from_id(cid, class_names),
                     'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'w': img_w, 'h': img_h})
    return objs

