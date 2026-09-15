import os
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

def convert_voc_to_yolo(input_dir, output_dir, class_file=None, skip_unknown=True):
    """
    将 input_dir 下所有 VOC 格式的 XML 标注文件转换为 YOLO 格式的 TXT 文件，
    输出到 output_dir，每个 XML 对应一个同名 .txt 文件。
    
    参数:
        input_dir: 包含 XML 文件的目录
        output_dir: 输出 TXT 文件的目录（自动创建）
        class_file: 可选，类别映射文件（每行一个类别，序号从0开始）。若不提供，则 XML 中的 <name> 必须已经是数字ID。
        skip_unknown: 是否跳过未知类别（如 '-1'），若为 False 则抛出异常或写入 -1（不推荐）
    """
    # 1. 建立类别映射（如果提供了 class_file）
    if class_file:
        with open(class_file, 'r', encoding='utf-8') as f:
            classes = [line.strip() for line in f if line.strip()]
        name_to_id = {name: idx for idx, name in enumerate(classes)}
    else:
        name_to_id = None

    # 2. 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 3. 查找所有 XML 文件
    xml_files = list(Path(input_dir).glob('*.xml'))
    if not xml_files:
        print(f'警告: 在 {input_dir} 中未找到任何 .xml 文件')
        return

    total_objects = 0
    skipped_objects = 0

    for xml_file in xml_files:
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
        except Exception as e:
            print(f'跳过 {xml_file.name}，解析失败: {e}')
            continue

        # 读取图像尺寸
        size = root.find('size')
        if size is None:
            print(f'跳过 {xml_file.name}，缺少 <size> 元素')
            continue
        width = int(size.find('width').text)
        height = int(size.find('height').text)
        if width == 0 or height == 0:
            print(f'跳过 {xml_file.name}，图像尺寸无效 (w={width}, h={height})')
            continue

        # 收集所有 object 的标注
        yolo_lines = []
        for obj in root.findall('object'):
            name_elem = obj.find('name')
            bndbox = obj.find('bndbox')
            if name_elem is None or bndbox is None:
                continue

            # 获取类别 ID
            label_str = name_elem.text.strip()
            if name_to_id is not None:
                # 使用映射文件转换
                if label_str not in name_to_id:
                    if skip_unknown:
                        print(f'  跳过未知类别 "{label_str}" 于 {xml_file.name}')
                        skipped_objects += 1
                        continue
                    else:
                        raise ValueError(f'未知类别名称: {label_str} 于 {xml_file.name}')
                class_id = name_to_id[label_str]
            else:
                # 直接使用数字（假设已经是整数）
                try:
                    class_id = int(label_str)
                except ValueError:
                    if skip_unknown:
                        print(f'  跳过非数字类别 "{label_str}" 于 {xml_file.name}')
                        skipped_objects += 1
                        continue
                    else:
                        raise ValueError(f'类别不是数字: {label_str} 于 {xml_file.name}')
                # 若 class_id 为 -1，通常表示未知，跳过
                if class_id == -1:
                    if skip_unknown:
                        print(f'  跳过类别 -1 于 {xml_file.name}')
                        skipped_objects += 1
                        continue
                    else:
                        # 允许写入 -1？YOLO 不支持负数，所以最好跳过
                        print(f'  警告: 类别 -1 将被写入，但 YOLO 不支持，建议检查。于 {xml_file.name}')

            # 读取 bndbox
            xmin = int(bndbox.find('xmin').text)
            ymin = int(bndbox.find('ymin').text)
            xmax = int(bndbox.find('xmax').text)
            ymax = int(bndbox.find('ymax').text)

            # 计算归一化的中心坐标和宽高
            x_center = (xmin + xmax) / 2.0 / width
            y_center = (ymin + ymax) / 2.0 / height
            box_width = (xmax - xmin) / width
            box_height = (ymax - ymin) / height

            # 限制范围（防止浮点误差导致超出 [0,1]）
            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            box_width = max(0.0, min(1.0, box_width))
            box_height = max(0.0, min(1.0, box_height))

            yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}")
            total_objects += 1

        # 写入输出文件（与 XML 同名，扩展名为 .txt）
        out_path = os.path.join(output_dir, xml_file.stem + '.txt')
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(yolo_lines))
            if yolo_lines:
                f.write('\n')   # 末尾换行（可选）
        print(f'已转换: {xml_file.name} -> {out_path} (共 {len(yolo_lines)} 个目标)')

    print(f'\n转换完成！总计处理 {len(xml_files)} 个文件，共 {total_objects} 个目标。')
    if skipped_objects > 0:
        print(f'已跳过 {skipped_objects} 个未知/无效目标。')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='将 VOC 格式 XML 标注转换为 YOLO 格式 TXT')
    parser.add_argument('-i', '--input_dir', default=r'C:\Users\14627\Desktop\baipai\labels_xml',
                        help='包含 VOC XML 文件的输入目录')
    parser.add_argument('-o', '--output_dir', default=r'C:\Users\14627\Desktop\baipai\labels',
                        help='输出 YOLO TXT 文件的目录（自动创建）')
    parser.add_argument('-c', '--class_file', default=None,
                        help='可选：类别映射文件（每行一个类别名称，序号从0开始）。不提供则直接读取 XML 中已转换的数字ID')
    parser.add_argument('--no_skip_unknown', action='store_true',
                        help='默认跳过未知类别（如 -1 或未映射名称）并继续；开启此选项将引发错误')
    args = parser.parse_args()

    convert_voc_to_yolo(args.input_dir, args.output_dir, args.class_file,
                        skip_unknown=not args.no_skip_unknown)