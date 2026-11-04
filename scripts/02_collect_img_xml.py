#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import shutil
import argparse
from pathlib import Path

def collect_files(src_dir, dest_jpg, dest_xml, overwrite=True):
    """
    递归收集同一目录内主名一致的 JPG/JPEG 与 XML，成对移动。
    任一目标有重名时，两文件共用同一新主名；缺失或歧义配对不移动。
    输出目录不参与扫描，重复执行不会再次处理已收集的文件。
    overwrite 参数已弃用（保留仅为兼容），实际总是避免冲突。
    """
    source = Path(src_dir).resolve()
    outputs = (Path(dest_jpg).resolve(), Path(dest_xml).resolve())
    if not source.is_dir():
        raise ValueError(f"源目录不存在：{source}")
    if any(output == source or output in source.parents for output in outputs) or outputs[0] == outputs[1]:
        raise ValueError("图片与 XML 输出目录必须不同，且不能等于或包含源目录")
    for output in outputs:
        output.mkdir(parents=True, exist_ok=True)

    def in_output(path):
        return any(path == output or output in path.parents for output in outputs)

    # 先完成扫描再移动，避免遍历期间把刚生成的输出再次收集。
    pairs = []
    for root, dirs, files in os.walk(source):
        dirs[:] = sorted(d for d in dirs if not in_output((Path(root) / d).resolve()))
        if in_output(Path(root).resolve()):
            continue
        groups = {}
        for filename in sorted(files):
            path = Path(root) / filename
            extension = path.suffix.lower()
            if extension not in ('.jpg', '.jpeg', '.xml'):
                continue
            images, labels = groups.setdefault(path.stem.casefold(), ([], []))
            (labels if extension == '.xml' else images).append(path)
        for images, labels in groups.values():
            if len(images) == 1 and len(labels) == 1:
                pairs.append((images[0], labels[0]))
            else:
                print(f"跳过缺失或歧义配对：{', '.join(str(p) for p in images + labels)}")

    used_stems = {p.stem.casefold() for output in outputs for p in output.iterdir()}
    for image, label in pairs:
        stem = image.stem
        counter = 0
        while stem.casefold() in used_stems:
            counter += 1
            stem = f"{image.stem}_{counter}"
        used_stems.add(stem.casefold())
        image_out = outputs[0] / f"{stem}{image.suffix}"
        label_out = outputs[1] / f"{stem}{label.suffix}"
        shutil.move(str(image), str(image_out))
        try:
            shutil.move(str(label), str(label_out))
        except Exception:
            # 第二步失败时把图片放回，避免源数据只剩孤立标注。
            shutil.move(str(image_out), str(image))
            raise
        print(f"移动配对: {image} + {label} -> {image_out} + {label_out}")

    print("文件分离完成！")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="成对收集同目录同主名的 JPG/JPEG 与 XML（跳过缺失/歧义配对）")
    parser.add_argument("--src", default=r"C:\Users\14627\Desktop\yunnan_baipai", help="源目录路径")
    parser.add_argument("--jpg-dir", default=r"C:\Users\14627\Desktop\yunnan_baipai\images", help="JPG 目标文件夹")
    parser.add_argument("--xml-dir", default=r"C:\Users\14627\Desktop\yunnan_baipai\labels_xml_chinese", help="XML 目标文件夹")
    parser.add_argument("--no-overwrite", action="store_true", help="已弃用，现总会自动重名避免覆盖")
    args = parser.parse_args()

    collect_files(args.src, args.jpg_dir, args.xml_dir, overwrite=not args.no_overwrite)
