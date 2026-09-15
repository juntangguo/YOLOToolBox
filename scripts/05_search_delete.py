import os

def delete_missing_txt_images(img_dir, txt_dir):
    img_suffix = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".PNG", ".JPEG", ".BMP")
    if not os.path.isdir(img_dir):
        print(f"图片目录不存在：{img_dir}")
        return
    if not os.path.isdir(txt_dir):
        print(f"TXT标签目录不存在：{txt_dir}")
        return

    txt_all = [f.lower() for f in os.listdir(txt_dir) if f.endswith(".txt")]
    total_img = 0
    deleted_count = 0

    for filename in os.listdir(img_dir):
        img_path = os.path.join(img_dir, filename)
        if os.path.isdir(img_path):
            continue
        if filename.endswith(img_suffix):
            total_img += 1
            base = os.path.splitext(filename)[0].lower()
            target_txt = f"{base}.txt"
            if target_txt not in txt_all:
                os.remove(img_path)
                deleted_count += 1
                print(f"🗑️  已删除：{filename}")

    print(f"\n✅ 完成，共删除 {deleted_count} 张缺少txt的图片（总图片 {total_img} 张）。")

if __name__ == "__main__":
    IMAGE_FOLDER = r"/home/inspur/henan_ocas_960/images/train"  # 替换为你的图片目录
    TXT_FOLDER = r"/home/inspur/henan_ocas_960/labels/train"    # 替换为你的TXT标签目录
    delete_missing_txt_images(IMAGE_FOLDER, TXT_FOLDER)