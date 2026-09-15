#!/usr/bin/env python3
"""
删除内容完全相同的 XML 文件，优先保留不带数字后缀（_1, _2, _3 等）的文件。
用法：
    python dedup_xml.py [根目录路径] [--dry-run]
示例：
    python dedup_xml.py /path/to/your/data          # 实际删除
    python dedup_xml.py /path/to/your/data --dry-run  # 预览
"""

import os
import sys
import hashlib
import re
import argparse
from collections import defaultdict

def get_md5(filepath):
    """计算文件的 MD5 哈希值"""
    hash_md5 = hashlib.md5()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
    except Exception as e:
        print(f"  [错误] 无法读取文件 {filepath}: {e}", file=sys.stderr)
        return None
    return hash_md5.hexdigest()

def has_digit_suffix(filename):
    """检查文件名（不含扩展名）是否以 _数字 结尾"""
    base, _ = os.path.splitext(filename)
    return bool(re.search(r'_\d+$', base))

def main():
    parser = argparse.ArgumentParser(
        description="删除内容重复的 XML 文件，优先保留不含数字后缀的文件。"
    )
    parser.add_argument(
        "root_dir",
        nargs="?",
        default=r"C:\Users\14627\Desktop\baipai\labels_xml",
        help="要扫描的根目录（默认当前目录）"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅预览操作，不实际删除文件"
    )
    args = parser.parse_args()

    root_dir = os.path.abspath(args.root_dir)
    if not os.path.isdir(root_dir):
        print(f"错误：目录不存在或不是文件夹：{root_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"扫描目录：{root_dir}")

    # 收集所有 XML 文件
    xml_files = []
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f.lower().endswith('.xml'):
                xml_files.append(os.path.join(dirpath, f))

    print(f"找到 {len(xml_files)} 个 XML 文件。")

    if not xml_files:
        print("没有 XML 文件需要处理。")
        return

    # 按 MD5 分组
    hash_map = defaultdict(list)
    for filepath in xml_files:
        md5 = get_md5(filepath)
        if md5 is not None:
            hash_map[md5].append(filepath)

    total_deleted = 0
    duplicate_groups = 0

    for md5, paths in hash_map.items():
        if len(paths) <= 1:
            continue
        duplicate_groups += 1

        # 按路径排序，保证可复现性
        paths.sort()
        without_suffix = [p for p in paths if not has_digit_suffix(os.path.basename(p))]
        with_suffix = [p for p in paths if has_digit_suffix(os.path.basename(p))]

        # 决定保留的文件
        if without_suffix:
            keep = without_suffix[0]          # 优先保留不含后缀的
            to_delete = [p for p in paths if p != keep]
        else:
            keep = paths[0]                   # 全部带后缀，保留第一个
            to_delete = paths[1:]

        print(f"\n重复组 (MD5: {md5[:8]}...) : {len(paths)} 个文件")
        print(f"  保留: {keep}")
        for p in to_delete:
            print(f"  删除: {p}")
            if not args.dry_run:
                try:
                    os.remove(p)
                    total_deleted += 1
                except Exception as e:
                    print(f"    删除失败: {e}")

    if args.dry_run:
        print(f"\n[预览模式] 共发现 {duplicate_groups} 组重复，将删除 {total_deleted} 个文件（未实际执行）。")
    else:
        print(f"\n操作完成，共删除 {total_deleted} 个重复文件。")

if __name__ == "__main__":
    main()