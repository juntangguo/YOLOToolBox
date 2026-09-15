import os
import xml.etree.ElementTree as ET
from collections import defaultdict
from openpyxl import Workbook

# ----------------配置路径----------------
xml_root = r"D:\全部数据集\灯下\yunnan\labels_xml"          # XML 文件夹根目录
excel_out = r"C:\Users\root\Desktop\云南样本库.xlsx"    # 输出 Excel 路径
classes_txt = r"C:\Users\root\Desktop\classes.txt"    # 类别定义文件（每行一个中文名，行号即为 ID）
# ----------------------------------------

# 存储统计结果：key 为中文类别名，value 为框数量
cls_count = defaultdict(int)
total_box = 0
all_xml_paths = []

# 读取 classes.txt，获得 ID → 中文名称 的映射表
id_to_name = None
class_list = None  # 按顺序的中文名称列表
if os.path.isfile(classes_txt):
    try:
        with open(classes_txt, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]
        class_list = lines
        id_to_name = {idx: name for idx, name in enumerate(lines)}
        print(f"成功读取 classes.txt，共 {len(class_list)} 个类别")
    except UnicodeDecodeError:
        try:
            with open(classes_txt, 'r', encoding='gbk') as f:
                lines = [line.strip() for line in f if line.strip()]
            class_list = lines
            id_to_name = {idx: name for idx, name in enumerate(lines)}
            print(f"成功读取 classes.txt (GBK编码)，共 {len(class_list)} 个类别")
        except Exception as e:
            print(f"读取 classes.txt 失败：{e}")
            id_to_name = None
            class_list = None
else:
    print("未找到 classes.txt，将只统计实际出现的原始类别名称")

# 递归遍历所有子文件夹，统计所有 XML 中的标注
for cur_dir, subs, files in os.walk(xml_root):
    for fname in files:
        if fname.lower().endswith(".xml"):
            xml_path = os.path.join(cur_dir, fname)
            all_xml_paths.append(xml_path)
            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()
                for obj in root.findall("object"):
                    cls_raw = obj.find("name").text.strip()
                    # 尝试将原始名称转换为数字 ID
                    try:
                        cls_id = int(cls_raw)
                        # 检查是否在有效 ID 范围内
                        if id_to_name is not None and 0 <= cls_id < len(class_list):
                            cls_name = id_to_name[cls_id]   # 映射为中文名称
                        else:
                            cls_name = cls_raw   # 数字超出范围，保留原样
                    except ValueError:
                        # 不是纯数字，直接作为类别名（可能本身就是中文）
                        cls_name = cls_raw

                    cls_count[cls_name] += 1
                    total_box += 1
            except Exception as err:
                print(f"读取失败 {xml_path} 错误：{err}")

# 写入 Excel
wb = Workbook()
ws1 = wb.active
ws1.title = "类别统计"

# 如果成功读取了 classes.txt，按 ID 顺序输出
if class_list is not None:
    ws1["A1"] = "ID（序号）"
    ws1["B1"] = "昆虫种类（中文名）"
    ws1["C1"] = "框数量"
    row = 2
    for idx, name in enumerate(class_list):
        num = cls_count.get(name, 0)   # 使用中文名作为 key 查询
        ws1.cell(row=row, column=1, value=idx)
        ws1.cell(row=row, column=2, value=name)
        ws1.cell(row=row, column=3, value=num)
        row += 1

    # 额外出现但不在 classes.txt 中的类别（可能 XML 中是未定义的中文或无效 ID）
    defined_names = set(class_list)
    extra_names = set(cls_count.keys()) - defined_names
    if extra_names:
        ws1.cell(row=row, column=1, value="---")
        ws1.cell(row=row, column=2, value="额外出现（未定义）")
        row += 1
        for name in sorted(extra_names):
            ws1.cell(row=row, column=1, value="")
            ws1.cell(row=row, column=2, value=name)
            ws1.cell(row=row, column=3, value=cls_count[name])
            row += 1

    # 总计行
    ws1.cell(row=row, column=1, value="")
    ws1.cell(row=row, column=2, value="总计")
    ws1.cell(row=row, column=3, value=total_box)

else:
    # 没有 classes.txt，退化为原始统计
    ws1["A1"] = "类别名称"
    ws1["B1"] = "框数量"
    row = 2
    for name, num in cls_count.items():
        ws1.cell(row=row, column=1, value=name)
        ws1.cell(row=row, column=2, value=num)
        row += 1
    ws1.cell(row=row, column=1, value="总计")
    ws1.cell(row=row, column=2, value=total_box)

# 汇总信息工作表
ws2 = wb.create_sheet("汇总信息")
ws2["A1"] = "项目"
ws2["B1"] = "数值"
ws2["A2"] = "XML文件总数"
ws2["B2"] = len(all_xml_paths)
ws2["A3"] = "标注框总数量"
ws2["B3"] = total_box
if class_list is not None:
    ws2["A4"] = "昆虫种类总数（classes.txt定义）"
    ws2["B4"] = len(class_list)
    defined_names = set(class_list)
    extra_cnt = len(set(cls_count.keys()) - defined_names)
    ws2["A5"] = "实际出现种类数（含映射）"
    ws2["B5"] = len(cls_count)
    ws2["A6"] = "额外未定义种类数"
    ws2["B6"] = extra_cnt
else:
    ws2["A4"] = "实际出现类别数"
    ws2["B4"] = len(cls_count)

wb.save(excel_out)
print(f"统计完成！Excel保存至：{excel_out}")
print(f"共扫描到 {len(all_xml_paths)} 个xml文件，全部标注框 {total_box} 个")