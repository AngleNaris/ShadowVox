"""生成 ShadowVox 系列风格图标（无环刀刻仇杀 V · 解析几何严丝合缝精修版）：
- docs/icon.svg             1000×1000 矢量母版（与 ShadowBuster / ShadowEncoder / ShadowStage 同规格）
- assets/shadowvox.ico      多尺寸 Windows 图标（16..256px，小尺寸自动拓宽边框与平行黑缝防粘连）
- assets/shadowvox.png      512×512 PNG 图标
- assets/icon-preview.png   16..256px 实际渲染阶梯预览板
- src/shadowvox/ui/logo.png 256×256 桌面工作台顶栏（26px）与设置栏（20px）专用锐化版

用法：.venv\\Scripts\\python.exe tools/make_icon.py
"""
from io import BytesIO
import math
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ROOT = Path(__file__).resolve().parents[1]
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
FRAME_DARK = "#B84B7E"
FRAME_BRIGHT = "#FF88C2"


def _line_offset(p1, p2, d):
    """将有向直线 p1->p2 向法向内侧平移距离 d。"""
    vx, vy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(vx, vy)
    ox, oy = (vy / length) * d, (-vx / length) * d
    return (p1[0] + ox, p1[1] + oy), (p2[0] + ox, p2[1] + oy)


def _intersect(l1, l2):
    """求两条直线 l1=(p1,p2), l2=(p3,p4) 的精确解析交点。"""
    (x1, y1), (x2, y2) = l1
    (x3, y3), (x4, y4) = l2
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    return (px, py)


def _pt_at_y(line, y):
    (x1, y1), (x2, y2) = line
    t = (y - y1) / (y2 - y1)
    return (x1 + t * (x2 - x1), y)


def solve_v_emblem(*, compact=False):
    """解析求解所有共线脊线与等宽平行切缝，确保任意倍率放大下衔接处零错位。"""
    tip = (468.0, 834.0) if compact else (470.0, 824.0)
    a_out = (238.0, 304.0) if compact else (252.0, 306.0)
    dx_l, dy_l = tip[0] - a_out[0], tip[1] - a_out[1]

    # 1. 左外轮廓基准脊线 L_out（左外弦上段、左外弦下段、右主刃左下尖端 100% 严格共此直线！）
    l_out = (a_out, tip)

    # 2. 双弦平行边与微收内弦边
    w_outer = 54.0 if compact else 48.0
    gap_str = 28.0 if compact else 24.0
    l_outer_in = _line_offset(l_out[0], l_out[1], w_outer)
    l_inner_out = _line_offset(l_out[0], l_out[1], w_outer + gap_str)
    p_in_top = (l_inner_out[0][0] + (48.0 if compact else 42.0), l_inner_out[0][1] - 14.0)
    p_in_bot = (l_inner_out[1][0] + (24.0 if compact else 20.0), l_inner_out[1][1] - 8.0)
    l_inner_in = (p_in_top, p_in_bot)

    # 3. 右主刃内沿 R_in（精准交汇于 L_out 上的 J_apex）与严格等距平行切缝 C_cut
    j_apex = _pt_at_y(l_out, 696.0 if compact else 694.0)
    r_in_top = (628.0, 254.0) if compact else (632.0, 260.0)
    r_in = (r_in_top, j_apex)
    gap_main = 26.0 if compact else 21.0
    c_cut = _line_offset(r_in[0], r_in[1], -gap_main)

    b_outer_l = _intersect(l_out, c_cut)
    b_outer_r = _intersect(l_outer_in, c_cut)
    b_inner_l = _intersect(l_inner_out, c_cut)
    b_inner_r = _intersect(l_inner_in, c_cut)

    # 4. 左翼顶部贯通斜挑剑锷线 T_left（双弦顶刃跨缝严格共线）
    t_left = ((176.0, 274.0) if compact else (190.0, 276.0),
              (422.0, 185.0) if compact else (416.0, 194.0))
    top_outer_r = _intersect(l_outer_in, t_left)
    top_inner_l = _intersect(l_inner_out, t_left)

    # 5. 左外弦中段等距平行咬合 Z 型断口
    gap_tear_y = 32.0 if compact else 26.0
    u_l = _pt_at_y(l_out, 492.0)
    u_r = _pt_at_y(l_outer_in, 472.0)
    step_dx, step_dy = (dx_l / dy_l) * gap_tear_y, gap_tear_y
    mid1 = (u_l[0] * 0.60 + u_r[0] * 0.40 - step_dx * 0.35, u_l[1] * 0.60 + u_r[1] * 0.40 - step_dy * 0.35)
    mid2 = (u_l[0] * 0.34 + u_r[0] * 0.66 + step_dx * 0.45, u_l[1] * 0.34 + u_r[1] * 0.66 + step_dy * 0.45)
    d_l = (u_l[0] + step_dx, u_l[1] + step_dy)
    d_m1 = (mid1[0] + step_dx, mid1[1] + step_dy)
    d_m2 = (mid2[0] + step_dx, mid2[1] + step_dy)
    d_r = (u_r[0] + step_dx, u_r[1] + step_dy)

    # 6. 右主刃外脊共束阶梯与平行斜切刀刻顿挫（3 处刀刺斜率统一平行于 T_left）
    r_neck = (746.0, 248.0) if compact else (738.0, 252.0)
    r_base = (r_neck, tip)
    r_outer_0 = _line_offset(r_base[0], r_base[1], -22.0 if compact else -19.0)
    r_outer_1 = _line_offset(r_base[0], r_base[1], -13.0 if compact else -11.0)
    r_outer_2 = _line_offset(r_base[0], r_base[1], -6.5 if compact else -5.5)

    tx, ty = t_left[1][0] - t_left[0][0], t_left[1][1] - t_left[0][1]
    barb_cut = lambda pt: (pt, (pt[0] + tx, pt[1] + ty))

    n0_outer = _pt_at_y(r_outer_0, 252.0 if compact else 254.0)
    n0_inner = _intersect(r_outer_1, barb_cut(n0_outer))
    n1_outer = _pt_at_y(r_outer_1, 418.0)
    n1_inner = _intersect(r_outer_2, barb_cut(n1_outer))
    n2_outer = _pt_at_y(r_outer_2, 554.0)
    n2_inner = _intersect(r_base, barb_cut(n2_outer))

    right_top_tip = (822.0, 174.0) if compact else (814.0, 180.0)
    right_in_serif = (584.0, 212.0) if compact else (588.0, 218.0)
    f = lambda p: f"{p[0]:.1f},{p[1]:.1f}"

    return f'''  <g fill="#FFFFFF">
    <!-- 右翼：高挑飞刺剑锷 + 共束阶梯刀脊 + 与左外弦严格共线的匕首底尖 -->
    <path d="
      M {f(right_in_serif)}
      Q 704,204 {f(right_top_tip)}
      Q 782,212 {f(n0_outer)}
      L {f(n0_inner)}
      L {f(n1_outer)} L {f(n1_inner)}
      L {f(n2_outer)} L {f(n2_inner)}
      L {f(tip)}
      L {f(j_apex)}
      L {f(r_in_top)}
      Q 642,226 {f(right_in_serif)} Z
    "/>

    <!-- 左翼外弦·上段 -->
    <path d="
      M {f(t_left[0])}
      L {f(top_outer_r)}
      L {f(u_r)}
      L {f(mid2)} L {f(mid1)} L {f(u_l)}
      L {f(a_out)}
      Q {a_out[0] - 14:.1f},{a_out[1] - 24:.1f} {f(t_left[0])} Z
    "/>

    <!-- 左翼外弦·下段 -->
    <polygon points="{f(d_l)} {f(d_m1)} {f(d_m2)} {f(d_r)} {f(b_outer_r)} {f(b_outer_l)}"/>

    <!-- 左翼内弦 -->
    <path d="
      M {f(top_inner_l)}
      L {f(t_left[1])}
      Q {p_in_top[0] - 6:.1f},{p_in_top[1] - 32:.1f} {f(p_in_top)}
      L {f(b_inner_r)}
      L {f(b_inner_l)}
      Z
    "/>
  </g>'''


def build_svg(*, compact=False, dark=FRAME_DARK, bright=FRAME_BRIGHT):
    """1000×1000 系列统一画幅：45° 三段金属霓虹框 + 纯黑内场 + 解析精修仇杀 V。"""
    inset = 52.0 if compact else 36.1
    inner = round(1000.0 - 2 * inset, 2)
    emblem = solve_v_emblem(compact=compact)
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="1000" viewBox="0 0 1000 1000">
  <defs>
    <linearGradient id="shadowvox-frame" x1="10.67" y1="989.33" x2="982.78" y2="17.22" gradientUnits="userSpaceOnUse">
      <stop offset="0" stop-color="{dark}"/>
      <stop offset=".53" stop-color="{bright}"/>
      <stop offset="1" stop-color="{dark}"/>
    </linearGradient>
  </defs>
  <rect fill="url(#shadowvox-frame)" width="1000" height="1000"/>
  <rect fill="#000000" x="{inset}" y="{inset}" width="{inner}" height="{inner}"/>
{emblem}
</svg>
'''


def render_png(svg_text, size):
    supersample = max(size * 4, 256)
    renderer = QSvgRenderer(QByteArray(svg_text.encode("utf-8")))
    qimg = QImage(supersample, supersample, QImage.Format_RGBA8888)
    qimg.fill(Qt.transparent)
    painter = QPainter(qimg)
    painter.setRenderHint(QPainter.Antialiasing, True)
    renderer.render(painter, QRectF(0, 0, supersample, supersample))
    painter.end()
    raw = Image.frombytes("RGBA", (supersample, supersample), bytes(qimg.constBits()), "raw", "RGBA", qimg.bytesPerLine(), 1)
    return raw.resize((size, size), Image.LANCZOS) if supersample != size else raw


def main():
    _app = QGuiApplication.instance() or QGuiApplication([])
    assets_dir = ROOT / "assets"
    docs_dir = ROOT / "docs"
    ui_dir = ROOT / "src" / "shadowvox" / "ui"
    assets_dir.mkdir(exist_ok=True)
    docs_dir.mkdir(exist_ok=True)

    full_svg = build_svg(compact=False)
    compact_svg = build_svg(compact=True)
    (docs_dir / "icon.svg").write_text(full_svg, encoding="utf-8")

    frames = [render_png(compact_svg if s <= 24 else full_svg, s) for s in SIZES]
    ico_buf = BytesIO()
    frames[-1].save(ico_buf, format="ICO", sizes=[(s, s) for s in SIZES], append_images=frames[:-1])
    (assets_dir / "shadowvox.ico").write_bytes(ico_buf.getvalue())

    render_png(full_svg, 512).save(assets_dir / "shadowvox.png")
    render_png(compact_svg, 256).save(ui_dir / "logo.png")

    preview = Image.new("RGBA", (sum(SIZES) + 14 * (len(SIZES) + 1), 284), (24, 20, 28, 255))
    x = 14
    for frame in frames:
        preview.paste(frame, (x, 270 - frame.height), frame)
        x += frame.width + 14
    preview.save(assets_dir / "icon-preview.png")
    print("Generated:", docs_dir / "icon.svg", assets_dir / "shadowvox.ico", assets_dir / "shadowvox.png", ui_dir / "logo.png")


if __name__ == "__main__":
    main()
