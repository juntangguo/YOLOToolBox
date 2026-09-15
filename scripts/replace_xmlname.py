#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
批量替换 XML 标注文件中的类别名称（Pascal VOC格式）
支持两种使用方式：
  1. 直接编辑本脚本顶部的配置变量（INPUT_DIR 和 MAPPING），然后运行。
  2. 使用命令行参数覆盖配置（-i 指定路径，-r 指定替换规则）。
"""

import os
import shutil
import argparse
import xml.etree.ElementTree as ET

# ======================== 用户配置区域 ============================
# 请在此处设置您的输入目录（包含 XML 文件，可递归子目录）
INPUT_DIR = r"C:\Users\14627\Desktop\baipai\labels_xml"

# 替换规则：{"旧类别名": "新类别名"}
MAPPING = {
    "HeDe0002": "白背飞虱",
    "HeCi0003": "茶小绿叶蝉",
    "HeCi0002": "黑尾叶蝉",
    "HeDe0003": "褐飞虱",
    "LeNo0005": "东方粘虫"
    # 请按需添加更多规则
}

# 是否创建 .bak 备份文件（True=创建，False=不创建）
BACKUP = False
# ================================================================

def process_xml_file(xml_path, mapping, backup=True):
    """处理单个 XML 文件，替换 <name> 标签内容，返回是否修改"""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        modified = False

        for obj in root.findall('object'):
            name_elem = obj.find('name')
            if name_elem is None:
                continue
            old_name = name_elem.text
            if old_name in mapping:
                new_name = mapping[old_name]
                if old_name != new_name:
                    name_elem.text = new_name
                    modified = True
                    print(f"  {os.path.basename(xml_path)}: '{old_name}' -> '{new_name}'")

        if modified:
            if backup:
                shutil.copy2(xml_path, xml_path + '.bak')
                print(f"  已备份至: {xml_path}.bak")
            tree.write(xml_path, encoding='utf-8', xml_declaration=True)
            return True
        return False
    except Exception as e:
        print(f"错误: 处理 {xml_path} 失败 - {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="批量替换XML中的类别名称（支持路径和映射配置）")
    parser.add_argument("-i", "--input", default=INPUT_DIR,
                        help=f"XML文件或目录路径（默认: {INPUT_DIR}）")
    parser.add_argument("-r", "--replace", nargs="+",
                        help="替换规则，成对出现，例如: -r 猫 cat 狗 dog")
    parser.add_argument("--no-backup", action="store_true",
                        help="不创建 .bak 备份文件")
    args = parser.parse_args()

    # 合并映射规则：命令行优先
    mapping = dict(MAPPING)
    if args.replace:
        if len(args.replace) % 2 != 0:
            print("错误: -r 参数必须成对出现（旧名 新名）")
            return
        for i in range(0, len(args.replace), 2):
            mapping[args.replace[i]] = args.replace[i+1]

    if not mapping:
        print("错误: 未提供任何替换规则，请在脚本中配置 MAPPING 或使用 -r 参数。")
        return

    print("当前替换规则:")
    for old, new in mapping.items():
        print(f"  {old} -> {new}")

    # 收集XML文件
    input_path = args.input
    if os.path.isfile(input_path):
        xml_files = [input_path]
    elif os.path.isdir(input_path):
        xml_files = []
        for root, _, files in os.walk(input_path):
            for f in files:
                if f.lower().endswith('.xml'):
                    xml_files.append(os.path.join(root, f))
        print(f"在目录 '{input_path}' 中找到 {len(xml_files)} 个 XML 文件")
    else:
        print(f"错误: 路径 '{input_path}' 不存在")
        return

    if not xml_files:
        print("没有找到任何 XML 文件，退出。")
        return

    backup = not args.no_backup
    modified_count = 0
    for xml_path in xml_files:
        if process_xml_file(xml_path, mapping, backup):
            modified_count += 1

    print(f"\n处理完成！共修改了 {modified_count} 个文件。")

if __name__ == "__main__":
    main()