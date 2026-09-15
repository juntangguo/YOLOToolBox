# -*- coding: utf-8 -*-
"""
稻螟蛉测报灯数据集处理脚本
================================
功能：
1. 读取「嘉多标注编码.xlsx」映射表，把 VOC XML 中 <name> 的数字 id 回译为中文名；
2. 合并 3 个日期子目录（2026-08-13/14/16）到一个新目录；
3. 重名文件统一加日期前缀（日期_时间戳.jpg），彻底避免不同日期同名混淆；
4. id=0 回译为「空」保留为独立类别；
5. 输出到新目录（原数据只读，绝不改动）。

输出结构：
  双青村测报灯站点_processed/
    2026-08-13_00_24_00.jpg  + .xml
    2026-08-13_00_36_11.jpg  + .xml
    ...
    classes.txt              # 最终类别表（中文名，含「空」在末位）
"""
import os
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

import openpyxl

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
SRC_ROOT = Path(r"D:/BaiduNetdiskDownload/稻螟蛉/湖南省长沙市宁乡市双江口镇双青村测报灯站点")
MAPPING_XLSX = Path(r"D:/BaiduNetdiskDownload/稻螟蛉/嘉多标注编码.xlsx")
OUT_ROOT = Path(r"D:/BaiduNetdiskDownload/稻螟蛉/双青村测报灯站点_processed")

EMPTY_ID = 0
EMPTY_NAME = "空"   # id=0 回译名


def load_mapping(xlsx_path):
    """读取 嘉多标注编码.xlsx -> {id: 中文名}"""
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb["Sheet1"]
    id2name = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        name, cid = row[0], row[1]
        if cid is None:
            continue
        id2name[int(cid)] = str(name).strip()
    return id2name


def process_xml(src_xml, dst_xml, id2name, new_filename, new_folder):
    """回译 XML：<name>数字->中文，更新 filename/folder/path，写回 dst"""
    tree = ET.parse(src_xml)
    root = tree.getroot()

    # 更新 folder / filename
    for tag, val in (("folder", new_folder), ("filename", new_filename)):
        el = root.find(tag)
        if el is None:
            el = ET.SubElement(root, tag)
        el.text = val

    # path 更新为新输出路径
    path_el = root.find("path")
    if path_el is not None:
        path_el.text = str(dst_xml.resolve())

    # 回译每个 object 的 name
    for obj in root.findall("object"):
        name_el = obj.find("name")
        if name_el is None or name_el.text is None:
            continue
        raw = name_el.text.strip()
        try:
            cid = int(raw)
            name_el.text = id2name.get(cid, raw)  # 未知 id 保留原样
        except ValueError:
            pass  # 非数字名（理论不会出现）保留

    ET.indent(root, space="    ")
    dst_xml.write_text(
        '<?xml version="1.0" ?>\n' + ET.tostring(root, encoding="unicode") + "\n",
        encoding="utf-8",
    )


def main():
    id2name = load_mapping(MAPPING_XLSX)
    print(f"映射表加载：{len(id2name)} 条 (id 0~{max(id2name)})")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # 收集所有 jpg（保持目录内自然排序）
    date_dirs = sorted(d for d in SRC_ROOT.iterdir() if d.is_dir())
    all_imgs = []   # (日期目录名, jpg Path, xml Path)
    for d in date_dirs:
        for jpg in sorted(d.glob("*.jpg")):
            xml = jpg.with_suffix(".xml")
            if not xml.exists():
                print(f"  ⚠ 缺标注: {d.name}/{jpg.name}")
            all_imgs.append((d.name, jpg, xml))

    print(f"共发现 {len(all_imgs)} 张图片（{len(date_dirs)} 个日期目录）")

    # 新文件名 = 日期_时间戳（统一加日期前缀，彻底消除重名）
    used_names = set()
    n_copied = 0
    n_renamed = 0
    n_objs = 0
    problems = []

    for date, jpg, xml in all_imgs:
        stem = jpg.stem                       # 00_24_00
        new_stem = f"{date}_{stem}"           # 2026-08-13_00_24_00
        if new_stem in used_names:
            problems.append(f"冲突: {new_stem}")
            continue
        used_names.add(new_stem)

        new_jpg = OUT_ROOT / f"{new_stem}.jpg"
        new_xml = OUT_ROOT / f"{new_stem}.xml"

        # 复制图片（不重编码，保持原始 5472×3648）
        shutil.copy2(jpg, new_jpg)
        n_copied += 1
        n_renamed += 1  # 全部统一加前缀，视为重命名

        # 回译 XML
        if xml.exists():
            process_xml(xml, new_xml, id2name, f"{new_stem}.jpg", OUT_ROOT.name)
            n_objs += sum(1 for _ in ET.parse(new_xml).getroot().findall("object"))
        else:
            problems.append(f"无标注(只复制图): {new_stem}")

    # 生成最终类别表（classes.txt）：按原 id 升序，空放末位
    # 先收集回译后实际出现的类别 + 原 id
    from collections import OrderedDict
    class_id = OrderedDict()
    for new_xml in sorted(OUT_ROOT.glob("*.xml")):
        for o in ET.parse(new_xml).getroot().findall("object"):
            nm = o.find("name").text
            if nm not in class_id:
                # 回译名 -> 原 id（从映射表反查）
                orig_id = next((k for k, v in id2name.items() if v == nm), -1)
                class_id[nm] = orig_id

    # 排序：空放最后，其余按原 id 升序
    ordered = sorted(class_id.items(), key=lambda kv: (kv[0] == EMPTY_NAME, kv[1]))

    classes_txt = OUT_ROOT / "classes.txt"
    with open(classes_txt, "w", encoding="utf-8") as f:
        for nm, _oid in ordered:
            f.write(nm + "\n")
    print(f"类别表写入 classes.txt：{len(ordered)} 类")
    for i, (nm, oid) in enumerate(ordered):
        print(f"  {i:>3}  {nm}  (原id={oid})")

    # 汇总
    print("\n" + "=" * 50)
    print(f"处理完成：")
    print(f"  图片复制 {n_copied} 张，重命名 {n_renamed} 张（统一加日期前缀）")
    print(f"  标注回译实例数 {n_objs}")
    print(f"  类别数 {len(ordered)}")
    if problems:
        print(f"  问题 {len(problems)} 条：")
        for p in problems:
            print(f"    ⚠ {p}")
    else:
        print("  无问题 ✓")
    print(f"  输出目录：{OUT_ROOT.resolve()}")
    print(f"  原数据目录未做任何改动 ✓")


if __name__ == "__main__":
    main()
