#!/usr/bin/env python3
"""
XML标注修改脚本：根据 classes.txt 将出现在列表中的 <name> 替换为索引编号（0开始），
未出现的保留原名称。所有修改后的文件输出到指定目录（默认输入目录下的 output_modified），
原文件保持不动。
"""

import os
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET


def load_classes(filepath):
    """读取 classes.txt，返回有序类别列表（忽略空行和#行）"""
    classes = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                classes.append(line)
    # 去重但保持顺序
    seen = set()
    unique = []
    for c in classes:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


def modify_xml(xml_path, class_list, output_dir):
    """
    修改单个 XML：将出现在 class_list 中的 <name> 替换为索引编号，不删除任何目标。
    返回被修改的目标数量。
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    modified_count = 0

    for obj in root.findall('object'):
        name_elem = obj.find('name')
        if name_elem is None or name_elem.text is None:
            continue

        orig_name = name_elem.text.strip()
        if orig_name in class_list:
            idx = class_list.index(orig_name)
            name_elem.text = str(idx)
            modified_count += 1
        # 不在列表中则保留原名称

    # 确定输出路径
    out_path = Path(output_dir) / xml_path.name
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 保存修改后的 XML
    tree.write(out_path, encoding='utf-8', xml_declaration=True)
    return modified_count


def main():
    parser = argparse.ArgumentParser(
        description='修改 VOC XML 标注：将出现在 classes.txt 中的 <name> 替换为类别索引（0开始），未出现则保留原名称。'
                    '默认输出至输入目录下的 output_modified 文件夹，原文件不变。')
    parser.add_argument('-i', '--input', default=r"C:\Users\14627\Desktop\yunnan_baipai\labels", help='XML文件夹路径（默认当前目录）')
    parser.add_argument('-c', '--classes', default=r"C:\Users\14627\Desktop\classes.txt", help='类别列表文件 (classes.txt)')
    parser.add_argument('-o', '--output',default=r"C:\Users\14627\Desktop\yunnan_baipai\labels_xml_num", help='输出文件夹（默认：输入目录下的 output_modified）')
    args = parser.parse_args()

    # 加载类别列表
    class_list = load_classes(args.classes)
    if not class_list:
        print("错误：类别列表为空或无有效行")
        return
    print(f"加载类别列表（共 {len(class_list)} 个）：")
    for i, c in enumerate(class_list):
        print(f"  {i}: {c}")

    # 扫描 XML 文件
    input_dir = Path(args.input)
    xml_files = list(input_dir.glob('*.xml'))
    if not xml_files:
        print(f"未找到 .xml 文件：{input_dir}")
        return
    print(f"\n找到 {len(xml_files)} 个 XML 文件，开始处理...")

    # 确定输出目录
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = input_dir / "output_modified"
        print(f"⚠️ 未指定输出目录，默认输出至：{output_dir.resolve()}")

    total_modified = 0
    for xml_file in xml_files:
        try:
            modified = modify_xml(xml_file, class_list, output_dir)
            total_modified += modified
            status = f"[已处理] {xml_file.name}" + (f" (修改 {modified} 个目标)" if modified else " (无变化)")
            print(status)
        except Exception as e:
            print(f"[失败] {xml_file.name}: {e}")

    print(f"\n完成！共处理 {len(xml_files)} 个文件，修改 {total_modified} 个目标。")
    print(f"所有修改后的文件保存至：{output_dir.resolve()}")


if __name__ == "__main__":
    main()