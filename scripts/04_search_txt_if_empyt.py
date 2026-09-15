#!/usr/bin/env python3
import os
import sys

# ========== 配置区域 ==========
# 如果你想固定扫描某个目录，可以在这里修改，留空则使用命令行参数或交互输入
DEFAULT_ROOT = r"D:\全部数据集\灯下\yunnan\labels_xml"  # 例如: "/home/user/data" 或 "D:/my_files"
# =============================

def is_empty_file(filepath):
    """判断文件内容是否为空或仅含空白字符"""
    if os.path.getsize(filepath) == 0:
        return True
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            return len(content.strip()) == 0
    except Exception:
        return False  # 读取失败则跳过，避免误删

def get_root_directory():
    """根据配置或参数获取要扫描的根目录"""
    # 1. 优先使用命令行参数
    if len(sys.argv) > 1:
        return sys.argv[1]
    # 2. 其次使用脚本内预设
    if DEFAULT_ROOT.strip():
        return DEFAULT_ROOT.strip()
    # 3. 最后交互询问
    while True:
        path = input("请输入要扫描的目录路径（留空表示当前目录）：").strip()
        if not path:
            return '.'
        if os.path.isdir(path):
            return path
        print(f"❌ 路径不存在或不是目录：{path}，请重新输入。")

def main():
    root_dir = get_root_directory()
    print(f"🔍 开始扫描目录：{os.path.abspath(root_dir)}")

    deleted_count = 0
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.lower().endswith('.txt'):
                filepath = os.path.join(dirpath, filename)
                try:
                    if is_empty_file(filepath):
                        os.remove(filepath)
                        print(f"🗑️  已删除空文件：{filepath}")
                        deleted_count += 1
                except Exception as e:
                    print(f"⚠️  处理文件 {filepath} 时出错：{e}")

    print(f"\n✅ 完成，共删除 {deleted_count} 个空文件。")

if __name__ == '__main__':
    main()