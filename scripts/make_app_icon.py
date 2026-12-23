# -*- coding: utf-8 -*-
"""生成软件图标 assets/app.png 与 assets/app.ico（YOLO 工作台）

设计：深蓝圆角底板 + 青色旋转检测框 + 琥珀色蛾类（虫情测报）剪影，
表达「昆虫检测 + 旋转框标注」。用 4 倍超采样绘制后缩小，保证小尺寸清晰。
用法：python scripts/make_app_icon.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

SIZE = 1024          # 最终输出尺寸
SUPERSAMPLE = 4      # 超采样倍数
ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"


def _rgba(hex_color, alpha=255):
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4)) + (alpha,)


def _vertical_gradient(size, top, bottom, radius):
    """圆角矩形内的垂直渐变底板。"""
    grad = Image.new("RGBA", (size, size))
    px = grad.load()
    for y in range(size):
        t = y / max(1, size - 1)
        color = tuple(round(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
        for x in range(size):
            px[x, y] = color + (255,)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, size - 1, size - 1), radius=radius, fill=255)
    grad.putalpha(mask)
    return grad


def _draw_wing(layer, cx, cy, w, h, angle, fill):
    """在独立图层画一个椭圆翅膀，再按角度旋转贴回。"""
    box = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(box)
    draw.ellipse((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), fill=fill)
    box = box.rotate(angle, resample=Image.Resampling.BICUBIC, center=(cx, cy))
    layer.alpha_composite(box)


def render_icon(size=SIZE):
    s = size * SUPERSAMPLE
    u = s / 1024.0  # 以 1024 为设计坐标

    # ---- 底板：深蓝渐变 + 圆角 + 亮蓝描边 ----
    margin = round(28 * u)
    radius = round(236 * u)
    tile_size = s - margin * 2
    tile = _vertical_gradient(tile_size, (38, 56, 92), (13, 19, 33), radius)
    canvas = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    canvas.alpha_composite(tile, (margin, margin))

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        (margin, margin, margin + tile_size - 1, margin + tile_size - 1),
        radius=radius, outline=_rgba("#3b82f6", 235), width=round(18 * u))

    # 左上角柔光
    glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((round(40 * u), round(-160 * u), round(700 * u), round(500 * u)),
               fill=_rgba("#60a5fa", 48))
    glow = glow.filter(ImageFilter.GaussianBlur(round(120 * u)))
    clip = Image.new("L", (s, s), 0)
    ImageDraw.Draw(clip).rounded_rectangle(
        (margin, margin, margin + tile_size - 1, margin + tile_size - 1),
        radius=radius, fill=255)
    glow.putalpha(Image.composite(glow.getchannel("A"), Image.new("L", (s, s), 0), clip))
    canvas.alpha_composite(glow)

    # ---- 旋转检测框：圆角描边框，逆时针倾斜 12° ----
    frame = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    fd = ImageDraw.Draw(frame)
    fx, fy = 512 * u, 512 * u
    fw, fh, fr = 688 * u, 612 * u, 108 * u
    fd.rounded_rectangle(
        (fx - fw / 2, fy - fh / 2, fx + fw / 2, fy + fh / 2),
        radius=fr, outline=_rgba("#22d3ee"), width=round(44 * u))
    # 四个圆角中点加手柄圆点（贴合圆角弧线，强调「框选 / 可拖拽」）
    corner_r = round(32 * u)
    inset = fr * (1 - 2 ** -0.5)   # 圆角弧线 45° 位置相对直边交点的内缩量
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        ccx = fx + sx * (fw / 2 - inset)
        ccy = fy + sy * (fh / 2 - inset)
        fd.ellipse((ccx - corner_r, ccy - corner_r, ccx + corner_r, ccy + corner_r),
                   fill=_rgba("#22d3ee"))
    frame = frame.rotate(12, resample=Image.Resampling.BICUBIC, center=(fx, fy))
    canvas.alpha_composite(frame)

    # ---- 蛾类剪影 ----
    moth = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    cx, cy = 512 * u, 524 * u

    # 上翅（前翅）
    _draw_wing(moth, cx - 156 * u, cy - 70 * u, 350 * u, 164 * u, 30, _rgba("#fbbf24"))
    _draw_wing(moth, cx + 156 * u, cy - 70 * u, 350 * u, 164 * u, -30, _rgba("#fbbf24"))
    # 下翅（后翅）
    _draw_wing(moth, cx - 108 * u, cy + 96 * u, 252 * u, 128 * u, -32, _rgba("#f59e0b"))
    _draw_wing(moth, cx + 108 * u, cy + 96 * u, 252 * u, 128 * u, 32, _rgba("#f59e0b"))

    md = ImageDraw.Draw(moth)
    # 身体：胸腹胶囊 + 头部圆
    body_color = _rgba("#f8fafc")
    body_w = 74 * u
    md.rounded_rectangle(
        (cx - body_w / 2, cy - 44 * u, cx + body_w / 2, cy + 156 * u),
        radius=body_w / 2, fill=body_color)
    head_r = 50 * u
    head_y = cy - 78 * u
    md.ellipse((cx - head_r, head_y - head_r, cx + head_r, head_y + head_r),
               fill=body_color)
    # 眼睛
    for sign in (-1, 1):
        eye_x = cx + sign * 19 * u
        eye_y = head_y - 6 * u
        md.ellipse((eye_x - 7 * u, eye_y - 7 * u, eye_x + 7 * u, eye_y + 7 * u),
                   fill=_rgba("#1e293b"))
    # 触角：两根向外上方弯曲的弧线 + 末端圆点
    for sign in (-1, 1):
        pts = []
        x0, y0 = cx + sign * 24 * u, head_y - 42 * u
        x1, y1 = cx + sign * 40 * u, head_y - 160 * u
        x2, y2 = cx + sign * 126 * u, head_y - 200 * u
        for i in range(25):
            t = i / 24.0
            x = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * x1 + t ** 2 * x2
            y = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * y1 + t ** 2 * y2
            pts.append((x, y))
        md.line(pts, fill=body_color, width=round(19 * u), joint="curve")
        ex, ey = pts[-1]
        md.ellipse((ex - 15 * u, ey - 15 * u, ex + 15 * u, ey + 15 * u), fill=body_color)
    # 身体节纹
    for i in range(3):
        yy = cy + (14 + i * 38) * u
        md.rounded_rectangle(
            (cx - body_w * 0.26, yy, cx + body_w * 0.26, yy + 11 * u),
            radius=6 * u, fill=_rgba("#cbd5e1", 220))

    # 柔和投影
    shadow = moth.getchannel("A").filter(ImageFilter.GaussianBlur(round(20 * u)))
    shadow_img = Image.new("RGBA", (s, s), (2, 6, 15, 150))
    shadow_img.putalpha(shadow.point(lambda a: int(a * 0.55)))
    canvas.alpha_composite(shadow_img, (round(8 * u), round(16 * u)))
    canvas.alpha_composite(moth)

    return canvas.resize((size, size), Image.Resampling.LANCZOS)


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    icon = render_icon(SIZE)
    png_path = ASSETS / "app.png"
    icon.save(png_path, "PNG")

    # 多尺寸 ICO（16~256），小尺寸由高分图缩小保持清晰
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    ico_images = [icon.resize(size, Image.Resampling.LANCZOS) for size in sizes]
    ico_path = ASSETS / "app.ico"
    ico_images[-1].save(ico_path, format="ICO", sizes=sizes,
                        append_images=ico_images[:-1])
    print(f"已生成 {png_path} 与 {ico_path}")


if __name__ == "__main__":
    main()
