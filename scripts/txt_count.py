#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import argparse
from pathlib import Path
import pandas as pd

# ---------- 配置（可直接修改，优先级低于命令行参数） ----------
CONFIG = {
    "root_dir": "./data",           # 根目录路径
    "classes_file": "./classes.txt", # 类别文件路径
    "output_excel": "./stats.xlsx",  # 输出Excel路径
    "recursive": False,              # 是否递归遍历所有子文件夹
}
# -------------------------------------------------------------

def parse_txt(file_path, class_names):
    """统计单个txt文件中各类别出现次数"""
    counts = {name: 0 for name in class_names}
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if not parts:
                    continue
                try:
                    cls_id = int(parts[0])
                except ValueError:
                    continue
                if 0 <= cls_id < len(class_names):
                    counts[class_names[cls_id]] += 1
    except Exception as e:
        print(f"Warning: Failed to read {file_path}: {e}")
    return counts

def main(root_dir, classes_file, output_excel, recursive=False):
    # 读取类别列表
    try:
        with open(classes_file, 'r', encoding='utf-8') as f:
            class_names = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Error: classes file '{classes_file}' not found.")
        sys.exit(1)

    if not class_names:
        print("Error: classes.txt is empty.")
        sys.exit(1)

    root = Path(root_dir)
    if not root.is_dir():
        print(f"Error: '{root_dir}' is not a valid directory.")
        sys.exit(1)

    # 收集所有需要处理的 txt 文件
    txt_files = []
    if recursive:
        # 递归遍历所有子文件夹（包括根目录本身）
        txt_files = list(root.rglob("*.txt"))
    else:
        # 只遍历一级子文件夹（不包含根目录本身）
        subdirs = [d for d in root.iterdir() if d.is_dir()]
        for subdir in subdirs:
            txt_files.extend(subdir.glob("*.txt"))

    if not txt_files:
        print("No .txt files found.")
        return

    data_rows = []
    for txt_file in txt_files:
        counts = parse_txt(txt_file, class_names)
        # 使用绝对路径（也可改为相对路径，见注释）
        row = {'File': str(txt_file.resolve())}
        row.update(counts)
        data_rows.append(row)

    # 构建 DataFrame
    df = pd.DataFrame(data_rows)
    columns = ['File'] + class_names
    for col in class_names:
        if col not in df.columns:
            df[col] = 0
    df = df[columns]
    df.fillna(0, inplace=True)

    # 添加总计行
    total_row = {'File': 'TOTAL'}
    for col in class_names:
        total_row[col] = df[col].sum()
    df_total = pd.DataFrame([total_row])
    df = pd.concat([df, df_total], ignore_index=True)

    # 导出 Excel
    try:
        df.to_excel(output_excel, index=False)
        print(f"Successfully saved to {output_excel}")
    except Exception as e:
        print(f"Error saving Excel file: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="统计YOLO标注文件中各类别数量，输出Excel")
    parser.add_argument("--root", default=r"C:\Users\14627\Desktop\pests_detection\ocas_960\labels",
                        help="根目录路径（默认: %(default)s）")
    parser.add_argument("--classes", default=r"C:\Users\14627\Desktop\classes.txt",
                        help="classes.txt 文件路径（默认: %(default)s）")
    parser.add_argument("--output", default=r"C:\Users\14627\Desktop\output.xlsx",
                        help="输出 Excel 文件路径（默认: %(default)s）")
    parser.add_argument("--recursive", action="store_true",
                        help="递归遍历所有子文件夹（默认只遍历一级子文件夹）")
    args = parser.parse_args()

    main(args.root, args.classes, args.output, args.recursive)