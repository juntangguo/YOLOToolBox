"""
批量图片压缩脚本（多线程版）
功能：自动调节JPEG质量，将目录下所有图片压缩到指定目标体积
      对于已小于目标大小的文件，直接保留原文件（不压缩）
使用：修改下方配置后直接运行 python batch_compress.py
"""

import os
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image

# ===================== 配置区（修改这里即可） =====================
INPUT_DIR = r"D:\全部数据集\灯下\新增稻螟蛉\images_unzip"          # 输入文件夹路径
OUTPUT_DIR = r"D:\全部数据集\灯下\新增稻螟蛉\images"     # 输出文件夹路径
TARGET_KB = 3072                        # 目标文件大小（KB），示例 3072 = 3MB
MAX_WORKERS = None                      # 并发线程数，None 表示自动（CPU核心数×2）
# =================================================================

print_lock = threading.Lock()


def safe_print(msg):
    """线程安全打印"""
    with print_lock:
        print(msg)


def compress_to_target_size(input_path, output_path, target_kb, min_quality=10, max_quality=95):
    """将单张图片压缩到接近目标大小（二分法查找最佳质量参数）"""
    target_bytes = target_kb * 1024
    img = Image.open(input_path)

    # 统一转为RGB模式（避免PNG透明通道报错）
    if img.mode in ("RGBA", "P", "LA"):
        img = img.convert("RGB")

    low, high = min_quality, max_quality
    best_quality = min_quality

    # 二分查找：找到不超过目标大小的最高质量
    while low <= high:
        mid = (low + high) // 2
        tmp_path = output_path + ".tmp.jpg"
        img.save(tmp_path, "JPEG", quality=mid, optimize=True)
        size = os.path.getsize(tmp_path)

        if size <= target_bytes:
            best_quality = mid
            low = mid + 1
        else:
            high = mid - 1

    # 用最佳质量保存最终结果
    img.save(output_path, "JPEG", quality=best_quality, optimize=True)
    tmp_file = output_path + ".tmp.jpg"
    if os.path.exists(tmp_file):
        os.remove(tmp_file)

    original_size = os.path.getsize(input_path)
    final_size = os.path.getsize(output_path)
    ratio = (1 - final_size / original_size) * 100

    safe_print(f"  原始: {original_size/1024:>7.1f} KB → 压缩后: {final_size/1024:>7.1f} KB"
               f"  (质量={best_quality:>2}, 压缩率 {ratio:>5.1f}%)")
    return final_size


def batch_compress(input_dir, output_dir, target_kb, max_workers=None):
    """批量压缩目录下所有图片（多线程并发），小于目标大小的文件直接保留"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    target_bytes = target_kb * 1024

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    files = sorted([f for f in input_dir.iterdir() if f.is_file() and f.suffix.lower() in exts])

    if not files:
        safe_print(f"[!] 输入目录 {input_dir} 中未找到图片")
        return

    safe_print(f"输入目录: {input_dir.resolve()}")
    safe_print(f"输出目录: {output_dir.resolve()}")
    safe_print(f"目标大小: {target_kb} KB ({target_kb/1024:.1f} MB)")
    safe_print(f"图片数量: {len(files)} 张")
    safe_print(f"并发线程: {max_workers or '自动'}\n")

    total_original = 0
    total_final = 0
    completed = 0

    def process_one_file(f):
        """处理单个文件：如果已经小于目标大小则直接复制，否则压缩"""
        original_size = f.stat().st_size
        if original_size < target_bytes:
            # 直接复制原文件（保持原文件名和格式）
            out_path = output_dir / f.name
            out_path.write_bytes(f.read_bytes())
            safe_print(f"  原始: {original_size/1024:>7.1f} KB （已小于目标，直接保留）")
            return original_size  # 视为输出大小不变
        else:
            out_path = output_dir / (f.stem + ".jpg")
            compress_to_target_size(str(f), str(out_path), target_kb)
            return os.path.getsize(str(out_path))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_file = {}
        for f in files:
            future = executor.submit(process_one_file, f)
            future_to_file[future] = f

        for future in as_completed(future_to_file):
            f = future_to_file[future]
            completed += 1
            try:
                final_size = future.result()
                total_original += f.stat().st_size
                total_final += final_size
                safe_print(f"[{completed:>2}/{len(files)}] {f.name} 完成")
            except Exception as e:
                safe_print(f"[{completed:>2}/{len(files)}] {f.name} 处理失败: {e}")

    safe_print(f"\n{'='*55}")
    safe_print(f"全部完成！总计: {total_original/1024:.1f} KB → {total_final/1024:.1f} KB"
               f"  (整体压缩率 {(1-total_final/total_original)*100:.1f}%)")


if __name__ == "__main__":
    batch_compress(INPUT_DIR, OUTPUT_DIR, TARGET_KB, MAX_WORKERS)