#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import shutil
import argparse

def get_unique_filename(dest_dir, filename):
    """
    在 dest_dir 中检查 filename 是否存在，
    若存在则在主名后添加序号（_1, _2, ...），直到不冲突。
    返回可用的新文件名。
    """
    name, ext = os.path.splitext(filename)
    counter = 1
    new_name = filename
    while os.path.exists(os.path.join(dest_dir, new_name)):
        new_name = f"{name}_{counter}{ext}"
        counter += 1
    return new_name

def collect_files(src_dir, dest_jpg, dest_xml, overwrite=True):
    """
    递归遍历 src_dir，将所有 .jpg/.jpeg 和 .xml 文件分别移动到 dest_jpg 和 dest_xml。
    如果目标已存在同名文件，则自动重命名（添加 _1, _2...），不会覆盖。
    overwrite 参数已弃用（保留仅为兼容），实际总是避免冲突。
    """
    os.makedirs(dest_jpg, exist_ok=True)
    os.makedirs(dest_xml, exist_ok=True)

    for root, dirs, files in os.walk(src_dir):
        for filename in files:
            src_path = os.path.join(root, filename)
            ext = os.path.splitext(filename)[1].lower()

            if ext in ('.jpg', '.jpeg'):
                dest_dir = dest_jpg
            elif ext == '.xml':
                dest_dir = dest_xml
            else:
                continue  # 其他文件忽略

            # 生成不重复的目标文件名
            dest_filename = get_unique_filename(dest_dir, filename)
            dest_path = os.path.join(dest_dir, dest_filename)

            shutil.move(src_path, dest_path)
            print(f"移动: {src_path} -> {dest_path}")

    print("文件分离完成！")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="递归移动 JPG 和 XML 文件到不同文件夹（自动重名处理）")
    parser.add_argument("--src", default=r"C:\Users\14627\Desktop\yunnan_baipai", help="源目录路径")
    parser.add_argument("--jpg-dir", default=r"C:\Users\14627\Desktop\yunnan_baipai\images", help="JPG 目标文件夹")
    parser.add_argument("--xml-dir", default=r"C:\Users\14627\Desktop\yunnan_baipai\labels_xml_chinese", help="XML 目标文件夹")
    parser.add_argument("--no-overwrite", action="store_true", help="已弃用，现总会自动重名避免覆盖")
    args = parser.parse_args()

    collect_files(args.src, args.jpg_dir, args.xml_dir, overwrite=not args.no_overwrite)