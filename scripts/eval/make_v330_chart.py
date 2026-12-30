#!/usr/bin/env python3
"""돌쇠엔진 v3.3.0 성적표 생성기 (순우리말 조선 한지 서식).

- 신라문화체 Bold(Shilla_Culture(B).ttf) 단일 서체로 3200x2320 · 220 DPI 직출력.
- 모든 수치는 1차 실측치: RTX 3090 24GB(3.8bpw) vs RTX 3060 12GB(2.45bpw) + 2장 PP.
"""

import math
import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
FONT_DIR = Path(__file__).resolve().parent / "fonts"
SHILLA_B = str(FONT_DIR / "Shilla_Culture(B).ttf")
OUT_PATH = ROOT / "docs" / "BENCHMARK_MUSE_12G_PP_v3.3.0_2026-12-30.png"
TMP_CHART = Path(__file__).resolve().parent / "_tmp_chart_v330.png"

if not os.path.exists(SHILLA_B):
    raise FileNotFoundError(f"신라문화체 Bold TTF 누락: {FONT_DIR}")

font_manager.fontManager.addfont(SHILLA_B)
SHILLA_B_NAME = font_manager.FontProperties(fname=SHILLA_B).get_name()


def fp(size: float) -> font_manager.FontProperties:
    return font_manager.FontProperties(fname=SHILLA_B, size=size)


def fmt1(v: float) -> str:
    """반올림 반올림 통일 (261.45 -> 261.5)."""
    return str(Decimal(str(v)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def make_hanji_bg(w: int, h: int, seed: int = 20261230) -> Image.Image:
    """따뜻한 한지 질감 + 닥나무 섬유결 + 은은한 고서 바램 생성."""
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:, :, 0] = 243.0
    base[:, :, 1] = 234.0
    base[:, :, 2] = 211.0

    low = rng.normal(0, 1.0, (h // 32 + 1, w // 32 + 1)).astype(np.float32)
    low_img = Image.fromarray(((low - low.min()) / (low.max() - low.min() + 1e-6) * 255).astype(np.uint8))
    low_up = np.asarray(low_img.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0 - 0.5
    base += low_up[:, :, None] * np.array([12.0, 11.0, 9.0], dtype=np.float32)
    base += rng.normal(0, 1.3, (h, w, 1)).astype(np.float32)

    h_fib = rng.normal(0, 1.2, (h, w // 8 + 1)).astype(np.float32)
    h_img = Image.fromarray(np.clip(128 + h_fib * 20, 0, 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    h_arr = (np.asarray(h_img, dtype=np.float32) - 128.0) / 20.0
    base += h_arr[:, :, None] * np.array([1.4, 1.2, 0.8], dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w]
    nx = (xx - w * 0.5) / (w * 0.5)
    ny = (yy - h * 0.5) / (h * 0.5)
    r2 = np.clip(nx * nx * 0.7 + ny * ny * 0.7, 0.0, 1.5)
    vig = np.clip((r2 - 0.55) * 18.0, 0.0, 22.0)
    base[:, :, 0] -= vig * 0.65
    base[:, :, 1] -= vig * 0.85
    base[:, :, 2] -= vig * 1.15

    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    for _ in range(260):
        x0 = int(rng.integers(0, w))
        y0 = int(rng.integers(0, h))
        ang = rng.uniform(0, 2 * math.pi)
        length = rng.uniform(10, 42)
        x1 = int(x0 + math.cos(ang) * length)
        y1 = int(y0 + math.sin(ang) * length)
        shade = int(rng.integers(185, 220))
        alpha = int(rng.integers(18, 42))
        draw.line([(x0, y0), (x1, y1)], fill=(shade, shade - 12, shade - 28, alpha), width=1)
    return img


def draw_traditional_frame(img: Image.Image) -> Image.Image:
    """전통 홍사란 이중 붉은 테두리 + 네 모서리 전통 꺾쇠 문양."""
    w, h = img.size
    draw = ImageDraw.Draw(img, "RGBA")
    red_dark = (152, 40, 32, 225)
    red_soft = (176, 56, 44, 175)
    ink_soft = (64, 52, 40, 140)

    m1, m2 = 56, 76
    draw.rectangle([m1, m1, w - m1, h - m1], outline=red_dark, width=8)
    draw.rectangle([m2, m2, w - m2, h - m2], outline=red_soft, width=3)

    cs = 36
    for cx, cy, sx, sy in [
        (m2, m2, 1, 1),
        (w - m2, m2, -1, 1),
        (m2, h - m2, 1, -1),
        (w - m2, h - m2, -1, -1),
    ]:
        draw.line([(cx + sx * cs, cy), (cx + sx * cs, cy + sy * cs), (cx, cy + sy * cs)], fill=red_dark, width=4)
        draw.line(
            [(cx + sx * (cs - 12), cy + sy * 12), (cx + sx * (cs - 12), cy + sy * (cs - 12)), (cx + sx * 12, cy + sy * (cs - 12))],
            fill=red_soft,
            width=2,
        )

    hy = 286
    draw.line([(m2 + 34, hy), (w - m2 - 34, hy)], fill=red_dark, width=4)
    draw.line([(m2 + 34, hy + 10), (w - m2 - 34, hy + 10)], fill=red_soft, width=2)

    fy = h - 252
    draw.line([(m2 + 34, fy), (w - m2 - 34, fy)], fill=ink_soft, width=2)
    return img


def make_seal(chars: list[str], size: int = 138, seed: int = 88) -> Image.Image:
    """2x2 순우리말 주묵 사각 직인 (인주 결 질감 포함)."""
    rng = np.random.default_rng(seed)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    crimson = (182, 34, 28, 234)
    pad = max(6, int(size * 0.058))
    draw.rounded_rectangle([pad, pad, size - pad, size - pad], radius=10, outline=crimson, width=max(4, int(size * 0.058)))
    draw.rounded_rectangle([pad + 14, pad + 14, size - pad - 14, size - pad - 14], radius=5, outline=crimson, width=max(2, int(size * 0.014)))

    font = ImageFont.truetype(SHILLA_B, int(size * 0.30))
    positions = [
        (size * 0.31, size * 0.30, chars[0]),
        (size * 0.69, size * 0.30, chars[1]),
        (size * 0.31, size * 0.69, chars[2]),
        (size * 0.69, size * 0.69, chars[3]),
    ]
    for cx, cy, ch in positions:
        bbox = draw.textbbox((0, 0), ch, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((cx - tw / 2 - bbox[0], cy - th / 2 - bbox[1]), ch, fill=crimson, font=font)

    arr = np.asarray(canvas).copy()
    mask = arr[:, :, 3] > 0
    noise = rng.random((size, size))
    drop = mask & (noise < 0.085)
    arr[drop, 3] = (arr[drop, 3] * rng.uniform(0.15, 0.55, drop.sum())).astype(np.uint8)
    speck = mask & (noise > 0.92)
    arr[speck, 0] = np.clip(arr[speck, 0].astype(int) - 18, 0, 255)
    return Image.fromarray(arr, mode="RGBA").rotate(5.5, resample=Image.BICUBIC, expand=True)


def render_charts(w: int, h: int, dpi: int = 220) -> None:
    """투명 배경 위에 2x2 실측 차트 렌더링 (v3.3.0 최종 실측치)."""
    plt.rcParams["font.family"] = SHILLA_B_NAME
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    fig.patch.set_alpha(0.0)

    gs = fig.add_gridspec(
        2, 2,
        left=0.062, right=0.938,
        top=0.772, bottom=0.168,
        wspace=0.20, hspace=0.36,
    )

    INK = "#14100B"
    MUTED = "#2E251C"
    C24 = "#2B5972"     # 깊은 쪽빛 (24GB 3.8bpw / 3090)
    C12 = "#C42E22"     # 선명한 주홍 (12GB 2.45bpw / 3060)
    GREEN = "#1F6B43"   # 송엽녹
    GOLD = "#9A6718"    # 황토금
    CARD_BG = (0.992, 0.980, 0.948, 0.88)
    BORDER = "#C8B38E"
    GRID_C = "#D6C6A8"
    BOX_BG = "#FBF5E4"

    def style_ax(ax, title: str, ylabel: str) -> None:
        ax.set_facecolor(CARD_BG)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color("#7E6A50")
            ax.spines[sp].set_linewidth(1.4)
        ax.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.9, alpha=0.9, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK, labelsize=10.0, width=1.2, length=5)
        ax.set_title(title, fontproperties=fp(14.0), color=INK, pad=14, loc="left")
        ax.set_ylabel(ylabel, fontproperties=fp(10.6), color=MUTED, labelpad=8)
        for lab in ax.get_xticklabels():
            lab.set_fontproperties(fp(10.0))
            lab.set_color(INK)

    def fix_yticks(ax) -> None:
        for lab in ax.get_yticklabels():
            lab.set_fontproperties(fp(10.0))
            lab.set_color(INK)

    def info_box(ax, x: float, y: float, text: str, fs: float = 8.8, ha: str = "left",
                 face: str = BOX_BG, edge: str = GOLD, color: str = INK, ls: float = 1.35,
                 ma: str = "left") -> None:
        ax.text(
            x, y, text, transform=ax.transAxes, ha=ha, va="top", multialignment=ma,
            fontproperties=fp(fs), color=color, linespacing=ls, zorder=8,
            bbox=dict(boxstyle="round,pad=0.38", facecolor=face, edgecolor=edge, linewidth=1.1),
        )

    # ── 첫째. 24GB vs 12GB 8개 분야 속도 ──
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "첫째. 24GB (3.8bpw) vs 12GB (2.45bpw)\n8개 분야 속도 대조 (Thinking ON)",
             "초당 글자 수 (tok/s)")
    labels1 = ["reasoning", "prose", "random", "literature", "json", "code", "math", "pattern"]
    v24 = [498.5, 487.6, 467.9, 466.6, 460.8, 413.3, 405.8, 282.8]
    v12 = [272.4, 277.6, 261.5, 243.6, 253.3, 282.9, 244.2, 207.2]
    x1 = np.arange(len(labels1))
    bw1 = 0.39
    b1a = ax1.bar(x1 - bw1 / 2, v24, bw1, color=C24, edgecolor="#183340", linewidth=1.1, zorder=3)
    b1b = ax1.bar(x1 + bw1 / 2, v12, bw1, color=C12, edgecolor="#6E1810", linewidth=1.1, zorder=3)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels1, fontproperties=fp(10.0), color=INK)
    ax1.set_ylim(0, 680)
    ax1.set_yticks(np.arange(0, 681, 100))
    fix_yticks(ax1)
    for b, v in zip(b1a, v24):
        ax1.text(b.get_x() + b.get_width() / 2, v + 6, fmt1(v), ha="center", va="bottom",
                 fontproperties=fp(8.1), color=C24, zorder=5)
    for b, v in zip(b1b, v12):
        ax1.text(b.get_x() + b.get_width() / 2, v + 6, fmt1(v), ha="center", va="bottom",
                 fontproperties=fp(8.1), color=C12, zorder=5)
    ax1.legend(
        handles=[
            Patch(facecolor=C24, edgecolor="#183340", label="24GB 3.8bpw (3090 · 17.7 GiB)"),
            Patch(facecolor=C12, edgecolor="#6E1810", label="12GB 2.45bpw (3060 · 10.35 GiB)"),
        ],
        frameon=True, facecolor="#FAF5E6", edgecolor=BORDER, prop=fp(8.3),
        loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=1,
        borderpad=0.32, handlelength=1.2, labelspacing=0.30,
    )
    info_box(
        ax1, 0.985, 0.96,
        "• 12GB 원클릭 (무환경변수 · spec_decode=true · SVD512 · 8축 통과)\n"
        "• 대역폭 41% (360 vs 880 GB/s)로 24GB 대비 속도 52~73% 달성\n"
        "• 12GB 최저 207.2 · 중앙 261.5 · 최고 282.9 tok/s (24GB OFF 506.7)",
        fs=8.4, ha="right", ma="left", ls=1.30,
    )

    # ── 둘째. 장문 2K -> 128K 프리필 대조 + 130K 통과 ──
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "둘째. 장문 2K -> 128K 프리필 대조\n및 극한 130K 통과 (24GB vs 12GB)",
             "프리필 속도 (tok/s)")
    labels2 = ["2K", "16K", "32K", "128K"]
    p24 = [2864, 3026, 3048, 3097]
    p12 = [1082, 1087, 1096, 790]
    x2 = np.arange(len(labels2))
    bw2 = 0.34
    b2a = ax2.bar(x2 - bw2 / 2, p24, bw2, color=C24, edgecolor="#183340", linewidth=1.1, zorder=3)
    b2b = ax2.bar(x2 + bw2 / 2, p12, bw2, color=C12, edgecolor="#6E1810", linewidth=1.1, zorder=3)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, fontproperties=fp(10.0), color=INK)
    ax2.set_ylim(0, 4450)
    ax2.set_yticks(np.arange(0, 4451, 1000))
    fix_yticks(ax2)
    for b, v in zip(b2a, p24):
        ax2.text(b.get_x() + b.get_width() / 2, v + 45, f"{v:,}", ha="center", va="bottom",
                 fontproperties=fp(9.2), color=C24, zorder=5)
    for b, v in zip(b2b, p12):
        ax2.text(b.get_x() + b.get_width() / 2, v + 45, f"{v:,}", ha="center", va="bottom",
                 fontproperties=fp(9.2), color=C12, zorder=5)
    ax2.legend(
        handles=[
            Patch(facecolor=C24, edgecolor="#183340", label="24GB 3.8bpw (3090 콜드)"),
            Patch(facecolor=C12, edgecolor="#6E1810", label="12GB 2.45bpw (3060 누적)"),
        ],
        frameon=True, facecolor="#FAF5E6", edgecolor=BORDER, prop=fp(8.3),
        loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=1,
        borderpad=0.32, handlelength=1.2, labelspacing=0.30,
    )
    info_box(
        ax2, 0.50, 0.96,
        "• 극한 130K (130,816 tok) 양쪽 3/3 통과 : 24GB 디코드 136.2 vs 12GB 43.6 tok/s\n"
        "• 12GB 디코드 유지율 98.2% (23.7 -> 23.3 tok/s) · 중간 64K 883 / 96K 809 tok/s\n"
        "• 12GB 콜드 프리필: 2K 1,078 · 8K 1,090 · 16K 1,109 tok/s · VRAM 10.35 GiB",
        fs=8.4, ha="center", ma="left", face="#EBF2E8", edge="#7FA68F", color="#173D2C", ls=1.30,
    )

    # ── 셋째. 24GB vs 12GB 40문항 지능·도구호출 대조 ──
    ax3 = fig.add_subplot(gs[1, 0])
    style_ax(ax3, "셋째. 24GB (3.8bpw) vs 12GB (2.45bpw)\n40문항 지능·도구호출 대조", "통과 문항 수 (문항)")
    labels3 = ["복합 도구호출\n(12문항)", "코딩 실행검증\n(10문항)", "수학·논리추론\n(10문항)", "한국어·지시준수\n(8문항)"]
    v38 = [11, 10, 10, 8]
    v245 = [11, 10, 10, 8]
    x3 = np.arange(len(labels3))
    bw3 = 0.34
    b3a = ax3.bar(x3 - bw3 / 2, v38, bw3, label="24GB 3.8bpw", color=C24, edgecolor="#183340", linewidth=1.1, zorder=3)
    b3b = ax3.bar(x3 + bw3 / 2, v245, bw3, label="12GB 2.45bpw", color=C12, edgecolor="#6E1810", linewidth=1.1, zorder=3)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(labels3, fontproperties=fp(9.8), color=INK)
    ax3.set_ylim(0, 19.5)
    ax3.set_yticks(np.arange(0, 19, 4))
    fix_yticks(ax3)
    ax3.legend(
        handles=[
            Patch(facecolor=C24, edgecolor="#183340", label="24GB 3.8bpw (3090)"),
            Patch(facecolor=C12, edgecolor="#6E1810", label="12GB 2.45bpw (3060)"),
        ],
        frameon=True, facecolor="#FAF5E6", edgecolor=BORDER, prop=fp(8.3),
        loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=1,
        borderpad=0.32, handlelength=1.2, labelspacing=0.30,
    )
    for i in range(len(labels3)):
        ax3.text(x3[i] - bw3 / 2, v38[i] + 0.30, f"{v38[i]}", ha="center", va="bottom",
                 fontproperties=fp(9.2), color=C24, zorder=5)
        ax3.text(x3[i] + bw3 / 2, v245[i] + 0.30, f"{v245[i]}", ha="center", va="bottom",
                 fontproperties=fp(9.2), color=C12, zorder=5)
        ax3.text(
            x3[i], max(v38[i], v245[i]) + 1.15, "100%", ha="center", va="bottom",
            fontproperties=fp(8.8), color="#FFF9EC", zorder=6,
            bbox=dict(boxstyle="round,pad=0.24", facecolor=GREEN, edgecolor="none"),
        )
    info_box(
        ax3, 0.50, 0.96,
        "• 총합 39/40 동일 (유지율 100.0% · 회귀 0건 · max_tokens=4096 · 절단 0건 · T=0)\n"
        "• 품질 KL 0.0787 · Top-1 92.00% · 코딩 KL 0.0275 (+치유 -9.59%)",
        fs=8.5, ha="center", ma="left", ls=1.32,
    )

    # ── 넷째. 두 장 묶기 (2장 PP) VRAM 분산 ──
    ax4 = fig.add_subplot(gs[1, 1])
    style_ax(ax4, "넷째. 두 장 묶기 (2장 PP · RTX 3090 + 3060)\nVRAM 분산 실측", "VRAM 사용량 (GiB)")
    labels4 = ["Muse 30B\n단독 (3090)", "Muse 30B\n2장 PP", "Qwen4 35B\n단독 (3090)", "Qwen4 35B\n2장 PP"]
    x4 = np.array([0.0, 0.88, 2.08, 2.96])
    solo = [17.7, 0.0, 17.6, 0.0]
    pp_a = [0.0, 12.5, 0.0, 11.5]
    pp_b = [0.0, 6.8, 0.0, 5.3]
    bw4 = 0.56
    ax4.bar(x4, solo, bw4, color=C24, edgecolor="#183340", linewidth=1.1, zorder=3)
    ax4.bar(x4, pp_a, bw4, color=C24, edgecolor="#183340", linewidth=1.1, zorder=3)
    ax4.bar(x4, pp_b, bw4, bottom=pp_a, color=C12, edgecolor="#6E1810", linewidth=1.1, zorder=3)
    ax4.set_xticks(x4)
    ax4.set_xticklabels(labels4, fontproperties=fp(9.8), color=INK)
    ax4.set_xlim(-0.55, 3.51)
    ax4.set_ylim(0, 32.5)
    ax4.set_yticks(np.arange(0, 33, 5))
    fix_yticks(ax4)

    for i in (0, 2):
        ax4.text(x4[i], solo[i] + 0.45, f"{solo[i]:.1f} GiB", ha="center", va="bottom",
                 fontproperties=fp(9.2), color=INK, zorder=5)
    for i, total_a, total_b in ((1, 12.5, 6.8), (3, 11.5, 5.3)):
        ax4.text(x4[i], total_a / 2, f"3090 {total_a:.1f}", ha="center", va="center",
                 fontproperties=fp(9.0), color="#FFF9EC", zorder=5)
        ax4.text(x4[i], total_a + total_b / 2, f"3060 {total_b:.1f}", ha="center", va="center",
                 fontproperties=fp(9.0), color="#FFF9EC", zorder=5)
        ax4.text(x4[i], total_a + total_b + 0.45, f"{total_a + total_b:.1f} GiB", ha="center", va="bottom",
                 fontproperties=fp(9.2), color=INK, zorder=5)
    ax4.text(x4[1], 21.4, "36/16층\nAR 31.1 tok/s", ha="center", va="bottom",
             fontproperties=fp(8.8), color=GREEN, linespacing=1.35, zorder=5)
    ax4.text(x4[3], 20.2, "28/12층\nAR 101.1~102.0 tok/s\n7.8K Far 통과", ha="center", va="bottom",
             fontproperties=fp(8.6), color=GREEN, linespacing=1.35, zorder=5)
    info_box(
        ax4, 0.02, 0.97,
        "• 12GB + 12GB 두 장 대형 모델 수용 입증 · 커널 수정 0줄",
        fs=8.8, face="#EBF2E8", edge="#7FA68F", color="#173D2C",
    )
    ax4.legend(
        handles=[
            Patch(facecolor=C24, edgecolor="#183340", label="RTX 3090 (24GB)"),
            Patch(facecolor=C12, edgecolor="#6E1810", label="RTX 3060 (12GB)"),
        ],
        frameon=True, facecolor="#FAF5E6", edgecolor=BORDER, prop=fp(8.6),
        loc="upper right", ncol=2, borderpad=0.42, columnspacing=1.0, handlelength=1.4,
    )

    fig.savefig(TMP_CHART, dpi=dpi, transparent=True)
    plt.close(fig)


def main() -> None:
    W, H = 3200, 2320
    DPI = 220
    bg = draw_traditional_frame(make_hanji_bg(W, H))

    render_charts(W, H, dpi=DPI)
    chart_layer = Image.open(TMP_CHART).convert("RGBA")
    bg_rgba = bg.convert("RGBA")
    bg_rgba.alpha_composite(chart_layer)

    draw = ImageDraw.Draw(bg_rgba)
    INK = (20, 16, 11, 255)
    SUB = (46, 37, 28, 255)
    RED = (164, 42, 34, 240)

    title_txt = "돌쇠엔진 v3.3.0 성적표 : 24GB vs 12GB 대조 및 두 장 묶기(PP)"
    max_title_w = W - 560
    tsize = 76
    while tsize > 40:
        tf = ImageFont.truetype(SHILLA_B, tsize)
        tb = draw.textbbox((0, 0), title_txt, font=tf)
        if tb[2] - tb[0] <= max_title_w:
            break
        tsize -= 2
    title_font = ImageFont.truetype(SHILLA_B, tsize)
    tb = draw.textbbox((0, 0), title_txt, font=title_font)
    draw.text(((W - (tb[2] - tb[0])) / 2, 108), title_txt, fill=INK, font=title_font)

    sub_txt = "RTX 3090 24GB (3.8bpw) vs RTX 3060 12GB (2.45bpw) 1차 실측 · 공식 8축 전원 통과 · 2장 층 분할"
    sub_font = ImageFont.truetype(SHILLA_B, 33)
    sb = draw.textbbox((0, 0), sub_txt, font=sub_font)
    draw.text(((W - (sb[2] - sb[0])) / 2, 232), sub_txt, fill=SUB, font=sub_font)

    top_seal = make_seal(["으", "뜸", "합", "격"], size=156, seed=19)
    bg_rgba.alpha_composite(top_seal, (W - 256, 104))

    note_font = ImageFont.truetype(SHILLA_B, 26)
    draw.text((112, H - 224), "• 패널 1: RTX 3090 24GB 3.8bpw vs RTX 3060 12GB 2.45bpw 8개 분야 1차 실측 (Thinking ON) · VRAM 10.35 / 12 GiB", fill=SUB, font=note_font)
    draw.text((112, H - 180), "• 패널 2: 24GB 콜드 vs 12GB 누적 프리필 2K -> 128K · 양쪽 130K 3/3 통과 · 12GB 디코드 유지율 98.2%", fill=SUB, font=note_font)
    draw.text((112, H - 136), "• 패널 3: 40문항 동일 39/40 · 패널 4: RTX 3090 + 3060 2장 묶기 실측 · 커널 수정 0줄 · 전 수치 1차 실측", fill=RED, font=note_font)

    date_font = ImageFont.truetype(SHILLA_B, 33)
    sign_font = ImageFont.truetype(SHILLA_B, 60)
    draw.text((W - 720, H - 232), "2026년 12월 30일", fill=SUB, font=date_font)
    draw.text((W - 720, H - 176), "돌 쇠  올 림", fill=INK, font=sign_font)

    main_seal = make_seal(["돌", "쇠", "백", "!"], size=180, seed=88)
    bg_rgba.alpha_composite(main_seal, (W - 286, H - 246))

    final_img = bg_rgba.convert("RGB")
    final_img.save(OUT_PATH, "PNG", optimize=True, dpi=(DPI, DPI))
    if TMP_CHART.exists():
        TMP_CHART.unlink()
    print(f"Saved: {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes, {final_img.size})")


if __name__ == "__main__":
    main()
