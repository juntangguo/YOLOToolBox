# -*- coding=utf-8 -*-
"""
高速滑动窗口切片器 优化版
优化点：坐标缓存、去重逻辑重构、numpy掩码加速、多进程并行、减少重复计算、IO优化
"""
import os
import cv2
import shutil
import glob
import numpy as np
from pathlib import Path
from tqdm import tqdm
import datetime
from multiprocessing import Pool, cpu_count

# ===========================================
# 配置参数
# ===========================================
IMAGES_DIR = "/home/inspur/henan/images/train"
LABELS_DIR = "/home/inspur/henan/labels/train"
OUTPUT_DIR = "/home/inspur/henan/henan_cut_train"

TILE_SIZE = 1280
STEP_SIZE = 320
PADDING_COLOR = (255, 255, 255)
EPSILON = 1e-9
DEBUG = False
JPG_QUALITY = 90
# 多进程配置：自动取CPU核心数一半，避免占满机器
WORKER_NUM = max(2, cpu_count() // 2)

# ===========================================
# 工具函数（无状态，给多进程调用）
# ===========================================
def get_sliding_windows(img_w, img_h, tile_size, step_size):
    windows = []
    if img_w <= tile_size:
        x_list = [0]
    else:
        x_steps = (img_w - tile_size + step_size - 1) // step_size
        x_list = [i * step_size for i in range(x_steps + 1)]
        x_list[-1] = max(0, img_w - tile_size)

    if img_h <= tile_size:
        y_list = [0]
    else:
        y_steps = (img_h - tile_size + step_size - 1) // step_size
        y_list = [i * step_size for i in range(y_steps + 1)]
        y_list[-1] = max(0, img_h - tile_size)

    for x1 in x_list:
        x2 = x1 + tile_size
        for y1 in y_list:
            y2 = y1 + tile_size
            pad_left = max(0, -x1)
            pad_right = max(0, x2 - img_w)
            pad_top = max(0, -y1)
            pad_bottom = max(0, y2 - img_h)
            crop_x1 = max(0, x1)
            crop_y1 = max(0, y1)
            crop_x2 = min(img_w, x2)
            crop_y2 = min(img_h, y2)
            windows.append((crop_x1, crop_y1, crop_x2, crop_y2, pad_left, pad_right, pad_top, pad_bottom))
    return windows

def ann_is_complete(label_abs, window):
    ax1, ay1, ax2, ay2 = label_abs
    cx1, cy1, cx2, cy2, _, _, _, _ = window
    in_x = (ax1 >= cx1 - EPSILON) and (ax2 <= cx2 + EPSILON)
    in_y = (ay1 >= cy1 - EPSILON) and (ay2 <= cy2 + EPSILON)
    return in_x and in_y

def convert_ann(label_abs, cls, window, tile_size):
    ax1, ay1, ax2, ay2 = label_abs
    cx1, cy1, _, _, _, _, _, _ = window
    cx = (ax1 + ax2) / 2
    cy = (ay1 + ay2) / 2
    w = ax2 - ax1
    h = ay2 - ay1
    nx = (cx - cx1) / tile_size
    ny = (cy - cy1) / tile_size
    nw = w / tile_size
    nh = h / tile_size
    nx = max(EPSILON, min(1 - EPSILON, nx))
    ny = max(EPSILON, min(1 - EPSILON, ny))
    nw = max(EPSILON, min(1 - EPSILON, nw))
    nh = max(EPSILON, min(1 - EPSILON, nh))
    return [cls, nx, ny, nw, nh]

def get_ann_key(cls, abs_coords):
    ax1, ay1, ax2, ay2 = abs_coords
    return f"{cls}_{ax1:.6f}_{ay1:.6f}_{ax2:.6f}_{ay2:.6f}"

def single_image_task(img_path):
    """单张图像处理任务，独立进程执行"""
    tile_size = TILE_SIZE
    step_size = STEP_SIZE
    out_img_root = os.path.join(OUTPUT_DIR, "images")
    out_lab_root = os.path.join(OUTPUT_DIR, "labels")
    base_name = Path(img_path).stem
    label_path = os.path.join(LABELS_DIR, f"{base_name}.txt")

    img = cv2.imread(img_path)
    if img is None:
        return {"img": base_name, "status": "fail_load", "discard_num": 0, "total_ann": 0, "preserve_ann": 0}
    img_h, img_w = img.shape[:2]

    # 1. 加载标注 + 一次性预计算绝对坐标（核心提速点）
    raw_labels = []
    ann_abs_list = []
    cls_list = []
    if os.path.exists(label_path):
        with open(label_path, 'r', encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:])
                    xc = max(0.0, min(1.0, xc))
                    yc = max(0.0, min(1.0, yc))
                    w = max(0.0, min(1.0, w))
                    h = max(0.0, min(1.0, h))
                    # 绝对坐标只算一次
                    ax1 = (xc - w / 2) * img_w
                    ay1 = (yc - h / 2) * img_h
                    ax2 = (xc + w / 2) * img_w
                    ay2 = (yc + h / 2) * img_h
                    ax1 = max(0, ax1)
                    ay1 = max(0, ay1)
                    ax2 = min(img_w, ax2)
                    ay2 = min(img_h, ay2)
                    raw_labels.append((cid, xc, yc, w, h))
                    ann_abs_list.append((ax1, ay1, ax2, ay2))
                    cls_list.append(cid)
                except ValueError:
                    continue
    total_ann = len(raw_labels)
    if total_ann == 0:
        return {"img": base_name, "status": "empty_label", "discard_num": 0, "total_ann": 0, "preserve_ann": 0}

    # 2. 生成窗口
    windows = get_sliding_windows(img_w, img_h, tile_size, step_size)
    win_tile_cache = {}
    ann_in_win_map = {}  # key:win_idx, value:[(ann_idx, converted_label)]

    # 预计算每个标注是否存在任意窗口
    ann_can_save = [False] * total_ann
    for aidx, abs_box in enumerate(ann_abs_list):
        for widx, win in enumerate(windows):
            if ann_is_complete(abs_box, win):
                ann_can_save[aidx] = True
                break
    preserve_ann_count = sum(ann_can_save)
    discard_num = total_ann - preserve_ann_count

    # 3. 遍历窗口生成切片缓存
    for widx, win in enumerate(windows):
        cx1, cy1, cx2, cy2, pl, pr, pt, pb = win
        crop_img = img[cy1:cy2, cx1:cx2]
        tile_img = cv2.copyMakeBorder(crop_img, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=PADDING_COLOR)
        if tile_img.shape[:2] != (tile_size, tile_size):
            tile_img = cv2.resize(tile_img, (tile_size, tile_size))
        # 收集当前窗口完整标注，绑定原图下标
        win_anns = []
        for aidx in range(total_ann):
            if not ann_can_save[aidx]:
                continue
            abs_box = ann_abs_list[aidx]
            if ann_is_complete(abs_box, win):
                conv = convert_ann(abs_box, cls_list[aidx], win, tile_size)
                win_anns.append((aidx, conv))
        win_tile_cache[widx] = {"img": tile_img, "anns": win_anns, "win": win}
        ann_in_win_map[widx] = win_anns

    # 4. 标注去重逻辑重构（无双重循环，直接用原图下标）
    ann_to_windows = {}
    for widx, win_data in win_tile_cache.items():
        for aidx, conv_lab in win_data["anns"]:
            key = get_ann_key(cls_list[aidx], ann_abs_list[aidx])
            if key not in ann_to_windows:
                ann_to_windows[key] = []
            ann_to_windows[key].append(widx)
    # 每个标注选最优窗口
    ann_keep_win = {}
    for k, widxs in ann_to_windows.items():
        if len(widxs) == 1:
            ann_keep_win[k] = widxs[0]
            continue
        # 按窗口标注数量排序
        count_dict = {wi: len(win_tile_cache[wi]["anns"]) for wi in widxs}
        sort_wins = sorted(widxs, key=lambda x: (-count_dict[x], x))
        ann_keep_win[k] = sort_wins[0]

    # 5. 遍历窗口输出图片+标注，空切片直接跳过保存
    for widx, tile_data in win_tile_cache.items():
        tile_img = tile_data["img"].copy()
        origin_anns = tile_data["anns"]
        final_lines = []
        mask_zeros = np.zeros((tile_size, tile_size), dtype=np.uint8)
        for aidx, conv_lab in origin_anns:
            k = get_ann_key(cls_list[aidx], ann_abs_list[aidx])
            if ann_keep_win.get(k, -1) == widx:
                final_lines.append(f"{int(conv_lab[0])} {conv_lab[1]:.6f} {conv_lab[2]:.6f} {conv_lab[3]:.6f} {conv_lab[4]:.6f}\n")
                # 保留区域掩码涂黑
                xc = int(conv_lab[1] * tile_size)
                yc = int(conv_lab[2] * tile_size)
                w = int(conv_lab[3] * tile_size)
                h = int(conv_lab[4] * tile_size)
                x1 = max(0, xc - w // 2)
                y1 = max(0, yc - h // 2)
                x2 = min(tile_size, xc + w // 2)
                y2 = min(tile_size, yc + h // 2)
                mask_zeros[y1:y2, x1:x2] = 255
        # numpy快速置白（替代慢速bitwise运算）
        white_mask = mask_zeros == 0
        tile_img[white_mask] = PADDING_COLOR
        # 文件名
        tile_name = f"{base_name}_win_{widx}"
        img_out = os.path.join(out_img_root, f"{tile_name}.jpg")
        lab_out = os.path.join(out_lab_root, f"{tile_name}.txt")
        # 无标注直接跳过写入
        if not final_lines:
            continue
        cv2.imwrite(img_out, tile_img, [cv2.IMWRITE_JPEG_QUALITY, JPG_QUALITY])
        with open(lab_out, "w", encoding="utf-8") as f:
            f.writelines(final_lines)
    return {
        "img": base_name,
        "status": "ok",
        "discard_num": discard_num,
        "total_ann": total_ann,
        "preserve_ann": preserve_ann_count
    }

def main():
    # 初始化文件夹
    for p in [
        os.path.join(OUTPUT_DIR, "images"),
        os.path.join(OUTPUT_DIR, "labels"),
        os.path.join(OUTPUT_DIR, "logs")
    ]:
        if os.path.exists(p):
            shutil.rmtree(p)
        os.makedirs(p, exist_ok=True)
    # 收集图片
    imgs = []
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    for ext in exts:
        imgs.extend(glob.glob(os.path.join(IMAGES_DIR, ext)))
    if not imgs:
        print("未找到图像文件")
        return
    print(f"总图像数量：{len(imgs)}，进程数：{WORKER_NUM}")
    # 多进程执行
    results = []
    with Pool(processes=WORKER_NUM) as pool:
        for res in tqdm(pool.imap_unordered(single_image_task, imgs), total=len(imgs), desc="并行处理图像"):
            results.append(res)
    # 统计日志
    total_img = len(results)
    total_all_ann = 0
    total_save_ann = 0
    total_discard_ann = 0
    fail_load = 0
    empty_lab_img = 0
    log_path = os.path.join(OUTPUT_DIR, "logs", "annotation_statistics.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("="*60 + "\n")
        f.write("高速切片统计报告\n")
        f.write(f"切片尺寸{TILE_SIZE} 步长{STEP_SIZE} 时间：{datetime.datetime.now()}\n")
        f.write("="*60 + "\n")
        for item in results:
            name = item["img"]
            status = item["status"]
            ta = item["total_ann"]
            sa = item["preserve_ann"]
            da = item["discard_num"]
            f.write(f"图像：{name} | 总标注{ta} 保留{sa} 丢弃{da}\n")
            total_all_ann += ta
            total_save_ann += sa
            total_discard_ann += da
            if status == "fail_load":
                fail_load += 1
            elif status == "empty_label":
                empty_lab_img += 1
        f.write("\n==================== 汇总 ====================\n")
        f.write(f"总处理图像：{total_img}\n")
        f.write(f"读取失败图像：{fail_load}\n")
        f.write(f"无标注图像：{empty_lab_img}\n")
        f.write(f"全部标注总数：{total_all_ann}\n")
        f.write(f"成功保留标注：{total_save_ann}\n")
        f.write(f"被截断丢弃标注：{total_discard_ann}\n")
        if total_all_ann > 0:
            f.write(f"标注保留率：{total_save_ann/total_all_ann*100:.2f}%\n")
    print(f"\n处理完成！统计日志输出至：{log_path}")
    print(f"总标注{total_all_ann}，成功保留{total_save_ann}，丢弃{total_discard_ann}")

if __name__ == "__main__":
    main()