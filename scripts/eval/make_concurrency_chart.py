#!/usr/bin/env python3
"""돌쇠엔진 v3.2.0 공식 동시성 벤치마크 성적표 생성기 (순우리말 조선 한지 서식).

- 신라문화체(scripts/eval/fonts/Shilla_Culture(B/M).ttf)를 직접 로드해 OS 무관 100% 동일 재현.
- 모든 수치는 RTX 3090 24GB + 128GB DDR4 1차 GPU0 실측치(feat/concurrency-max4 67f8eb4).
"""

import math
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
FONT_DIR = Path(__file__).resolve().parent / "fonts"
SHILLA_B = str(FONT_DIR / "Shilla_Culture(B).ttf")
SHILLA_M = str(FONT_DIR / "Shilla_Culture(M).ttf")
OUT_PATH = ROOT / "docs" / "BENCHMARK_CONCURRENCY_v3.2.0_2026-12-30.png"
TMP_CHART = Path(__file__).resolve().parent / "_tmp_chart_v320.png"

if not (os.path.exists(SHILLA_B) and os.path.exists(SHILLA_M)):
    raise FileNotFoundError(f"신라문화체 TTF 누락: {FONT_DIR}")

font_manager.fontManager.addfont(SHILLA_B)
font_manager.fontManager.addfont(SHILLA_M)
SHILLA_M_NAME = font_manager.FontProperties(fname=SHILLA_M).get_name()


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
    base += rng.normal(0, 2.2, (h, w, 1)).astype(np.float32)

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

    m1, m2 = 44, 60
    draw.rectangle([m1, m1, w - m1, h - m1], outline=red_dark, width=6)
    draw.rectangle([m2, m2, w - m2, h - m2], outline=red_soft, width=2)

    cs = 28
    for cx, cy, sx, sy in [
        (m2, m2, 1, 1),
        (w - m2, m2, -1, 1),
        (m2, h - m2, 1, -1),
        (w - m2, h - m2, -1, -1),
    ]:
        draw.line([(cx + sx * cs, cy), (cx + sx * cs, cy + sy * cs), (cx, cy + sy * cs)], fill=red_dark, width=3)
        draw.line(
            [(cx + sx * (cs - 10), cy + sy * 10), (cx + sx * (cs - 10), cy + sy * (cs - 10)), (cx + sx * 10, cy + sy * (cs - 10))],
            fill=red_soft,
            width=2,
        )

    hy = 236
    draw.line([(m2 + 30, hy), (w - m2 - 30, hy)], fill=red_dark, width=3)
    draw.line([(m2 + 30, hy + 8), (w - m2 - 30, hy + 8)], fill=red_soft, width=1)

    fy = h - 208
    draw.line([(m2 + 30, fy), (w - m2 - 30, fy)], fill=ink_soft, width=2)
    return img


def make_seal(chars: list[str], size: int = 138, seed: int = 88) -> Image.Image:
    """2x2 순우리말 주묵 사각 직인 (인주 결 질감 포함)."""
    rng = np.random.default_rng(seed)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    crimson = (182, 34, 28, 234)
    pad = 8
    draw.rounded_rectangle([pad, pad, size - pad, size - pad], radius=8, outline=crimson, width=8)
    draw.rounded_rectangle([pad + 11, pad + 11, size - pad - 11, size - pad - 11], radius=4, outline=crimson, width=2)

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


def render_charts(w: int, h: int, dpi: int = 160) -> None:
    """투명 배경 위에 2x2 실측 차트 렌더링 (v3.2.0 최종 실측치)."""
    plt.rcParams["font.family"] = SHILLA_M_NAME
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    fig.patch.set_alpha(0.0)

    gs = fig.add_gridspec(
        2, 2,
        left=0.075, right=0.955,
        top=0.815, bottom=0.165,
        wspace=0.21, hspace=0.34,
    )

    INK = "#241E18"
    MUTED = "#5E5042"
    OLD_C = "#4B6B7C"     # 쪽빛 (이전 판)
    NEW_C = "#B53627"     # 연지·주홍 (새 판 기본)
    GOLD_C = "#A67322"    # 황토금 (보조/분리)
    GREEN_C = "#38684B"   # 송엽녹 (저지연 M=32 / 검증)
    CARD_BG = (0.985, 0.968, 0.922, 0.72)
    BORDER = "#C8B38E"
    GRID_C = "#D6C6A8"

    title_fp = font_manager.FontProperties(fname=SHILLA_B, size=15.0)
    ylabel_fp = font_manager.FontProperties(fname=SHILLA_M, size=10.8)

    def style_ax(ax, title: str, ylabel: str) -> None:
        ax.set_facecolor(CARD_BG)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color("#8E7A60")
            ax.spines[sp].set_linewidth(1.1)
        ax.grid(axis="y", color=GRID_C, linestyle="--", linewidth=0.8, alpha=0.85, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK, labelsize=10.5)
        ax.set_title(title, fontproperties=title_fp, color=INK, pad=14, loc="left")
        ax.set_ylabel(ylabel, fontproperties=ylabel_fp, color=MUTED, labelpad=6)

    # ── 첫째. 여럿 함께 돌리기 속도 (T=0) ──
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "첫째. 여럿 함께 돌리기 속도 (T=0)", "초당 글자 수 (tok/s)")
    labels1 = ["Muse\nC=1", "Muse\nC=2", "Muse\nC=4", "Qwen4\nC=2", "Qwen4\nC=3", "Qwen4\nC=4"]
    old1 = [398.7, 93.45, 162.1, 257.3, 319.6, 384.0]
    new1 = [400.91, 483.25, 392.80, 531.12, 438.01, 487.82]
    badges1 = ["유지", "5.17배", "2.42배", "2.06배", "1.37배", "1.27배"]
    x1 = np.arange(len(labels1))
    bw = 0.36
    b_old = ax1.bar(x1 - bw / 2, old1, bw, label="이전 판 (기준)", color=OLD_C, edgecolor="#2F4652", linewidth=0.8, zorder=3)
    b_new = ax1.bar(x1 + bw / 2, new1, bw, label="새 판 (v3.2.0)", color=NEW_C, edgecolor="#7B2016", linewidth=0.8, zorder=3)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels1, fontsize=9.8, color=INK)
    ax1.set_ylim(0, 665)
    ax1.legend(frameon=True, facecolor="#FAF5E6", edgecolor=BORDER, fontsize=9.5, loc="upper left", ncol=2)
    for i, (bo, bn, bg) in enumerate(zip(b_old, b_new, badges1)):
        ax1.text(bo.get_x() + bo.get_width() / 2, old1[i] + 10, f"{old1[i]:.0f}", ha="center", va="bottom", fontsize=8.3, color=OLD_C)
        ax1.text(bn.get_x() + bn.get_width() / 2, new1[i] + 10, f"{new1[i]:.0f}", ha="center", va="bottom", fontsize=8.8, color=NEW_C)
        top_y = max(old1[i], new1[i]) + 46
        c_bg = "#F2E2BA" if bg == "유지" else NEW_C
        c_fg = MUTED if bg == "유지" else "#FFF9EC"
        ax1.text(
            x1[i] + 0.06, top_y, bg, ha="center", va="bottom", fontsize=8.5,
            color=c_fg, bbox=dict(boxstyle="round,pad=0.22", facecolor=c_bg, edgecolor="none"),
        )

    # ── 둘째. 온도 켜기 속도 끌어올리기 (C=4 · T=0.7) ──
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "둘째. 온도 켜기 속도 끌어올리기 (C=4 · T=0.7)", "초당 글자 수 (tok/s)")
    labels2 = ["Muse (C=4 · T=0.7 · p=0.95)", "Qwen4 (C=4 · T=0.7 · p=0.95)"]
    old2 = [100.73, 75.54]
    new2 = [269.55, 448.47]
    badges2 = ["2.68배 빨라짐", "5.94배 빨라짐"]
    x2 = np.arange(len(labels2))
    bw2 = 0.30
    ax2.bar(x2 - bw2 / 2, old2, bw2, label="CPU 정렬 방식", color=OLD_C, edgecolor="#2F4652", linewidth=0.9, zorder=3)
    ax2.bar(x2 + bw2 / 2, new2, bw2, label="GPU 상위 묶음 뽑기", color=NEW_C, edgecolor="#7B2016", linewidth=0.9, zorder=3)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, fontsize=10.2, color=INK)
    ax2.set_ylim(0, 620)
    ax2.legend(frameon=True, facecolor="#FAF5E6", edgecolor=BORDER, fontsize=9.5, loc="upper left")
    for i in range(len(labels2)):
        ax2.text(x2[i] - bw2 / 2, old2[i] + 10, f"{old2[i]:.1f}", ha="center", va="bottom", fontsize=10, color=OLD_C)
        ax2.text(x2[i] + bw2 / 2, new2[i] + 10, f"{new2[i]:.1f}", ha="center", va="bottom", fontsize=10.5, color=NEW_C)
        ax2.text(
            x2[i] + bw2 / 2, new2[i] + 52, badges2[i], ha="center", va="bottom", fontsize=9.8,
            color="#FFF9EC", bbox=dict(boxstyle="round,pad=0.28", facecolor=NEW_C, edgecolor="none"),
        )
    ax2.text(
        0.02, 0.77, "혼합 온도(0/0/0.7/0.7) · 비밀글 4/4 · 누수 0",
        transform=ax2.transAxes, ha="left", va="top", fontsize=8.8, color=GREEN_C,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EBF2E8", edgecolor="#9AB8A2", linewidth=0.8),
    )

    # ── 셋째. 같은 앞머리 바로 되살리기 (8K 바탕글) ──
    ax3 = fig.add_subplot(gs[1, 0])
    style_ax(ax3, "셋째. 같은 앞머리 바로 되살리기 (8K 바탕글)", "첫 글자 나오는 시간 (ms · 낮을수록 좋음)")
    labels3 = ["처음 읽기\n(8,234글자)", "되살리기 2번째\n(26글자만 읽기)", "되살리기 3번째\n(26글자만 읽기)", "되살리기 4번째\n(26글자만 읽기)"]
    vals3 = [1419.9, 88.0, 90.0, 92.0]
    cols3 = [OLD_C, NEW_C, NEW_C, NEW_C]
    x3 = np.arange(len(labels3))
    ax3.bar(x3, vals3, 0.48, color=cols3, edgecolor="#3B2E22", linewidth=0.8, zorder=3)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(labels3, fontsize=9.4, color=INK)
    ax3.set_ylim(0, 1740)
    for i, v in enumerate(vals3):
        ax3.text(x3[i], v + 32, f"{v:,.1f} ms", ha="center", va="bottom", fontsize=9.8, color=cols3[i])
    ax3.annotate(
        "16.1배 빨라짐!",
        xy=(1.02, 235), xytext=(1.95, 860),
        ha="center", va="center", fontsize=12, color="#FFF9EC",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=NEW_C, edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color=NEW_C, lw=2.2, connectionstyle="arc3,rad=-0.18"),
    )
    ax3.text(
        0.43, 0.92,
        "• Qwen4: 8,208글자 적중 · 정답 4/4\n• Muse: 앞머리 되살리기 10.16배\n• 반복 실행 VRAM 늘어난 양: 0 B",
        transform=ax3.transAxes, ha="left", va="top", fontsize=9.0, color=INK,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FAF3DF", edgecolor=GOLD_C, linewidth=1.0),
    )

    # ── 넷째. 끼어들기 버벅임 줄이기 (4K 긴 글 끼어듦, Unified 1-Pass 최종) ──
    ax4 = fig.add_subplot(gs[1, 1])
    style_ax(ax4, "넷째. 끼어들기 버벅임 줄이기 (4K 긴 글 끼어듦)", "글자 사이 기다림 ITL (ms · 낮을수록 좋음)")
    labels4 = [
        "Muse\n이전 판",
        "Muse\n한 번에(기본)",
        "Muse\n저지연(M32)",
        "Qwen4\n이전 판",
        "Qwen4\n새 판(256)",
    ]
    vals4 = [207.2, 81.5, 51.0, 81.5, 72.2]
    cols4 = [OLD_C, NEW_C, GREEN_C, OLD_C, GOLD_C]
    badges4 = ["", "2.54배 줄임", "4.06배 줄임", "", "9.3ms 줄임"]
    x4 = np.arange(len(labels4))
    ax4.bar(x4, vals4, 0.54, color=cols4, edgecolor="#3B2E22", linewidth=0.8, zorder=3)
    ax4.set_xticks(x4)
    ax4.set_xticklabels(labels4, fontsize=9.2, color=INK)
    ax4.set_ylim(0, 265)
    for i, (v, col, bg) in enumerate(zip(vals4, cols4, badges4)):
        ax4.text(x4[i], v + 5, f"{v:.1f} ms", ha="center", va="bottom", fontsize=9.2, color=col)
        if bg:
            ax4.text(
                x4[i], v + 26, bg, ha="center", va="bottom", fontsize=8.3,
                color="#FFF9EC", bbox=dict(boxstyle="round,pad=0.22", facecolor=col, edgecolor="none"),
            )
    ax4.text(
        0.34, 0.94,
        "• Muse 기본(M64): 창 내 답 속도 +29% · 4K 읽기 -3%\n• Muse 저지연(M32): 창 내 답 속도 +77% (ITL 51ms)\n• Qwen4: 256묶음 최적 유지 (4K 2,667 tok/s)",
        transform=ax4.transAxes, ha="left", va="top", fontsize=8.4, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FAF3DF", edgecolor=BORDER, linewidth=0.9),
    )

    fig.savefig(TMP_CHART, dpi=dpi, transparent=True)
    plt.close(fig)


def main() -> None:
    W, H = 2400, 1760
    bg = draw_traditional_frame(make_hanji_bg(W, H))

    render_charts(W, H, dpi=160)
    chart_layer = Image.open(TMP_CHART).convert("RGBA")
    bg_rgba = bg.convert("RGBA")
    bg_rgba.alpha_composite(chart_layer)

    draw = ImageDraw.Draw(bg_rgba)
    INK = (32, 26, 20, 255)
    SUB = (90, 74, 58, 255)
    RED = (164, 42, 34, 240)

    title_font = ImageFont.truetype(SHILLA_B, 58)
    sub_font = ImageFont.truetype(SHILLA_M, 25)

    title_txt = "돌쇠엔진 v3.2.0 여럿 함께 돌리기 성적표"
    tb = draw.textbbox((0, 0), title_txt, font=title_font)
    draw.text(((W - (tb[2] - tb[0])) / 2, 92), title_txt, fill=INK, font=title_font)

    sub_txt = "RTX 3090 한 장 실측 · 기존과 새 판 견주기 · 4슬롯 가림 확인 마침"
    sb = draw.textbbox((0, 0), sub_txt, font=sub_font)
    draw.text(((W - (sb[2] - sb[0])) / 2, 176), sub_txt, fill=SUB, font=sub_font)

    top_seal = make_seal(["으", "뜸", "합", "격"], size=118, seed=19)
    bg_rgba.alpha_composite(top_seal, (W - 224, 86))

    note_font = ImageFont.truetype(SHILLA_M, 21)
    draw.text((104, H - 182), "• 실측 자리: RTX 3090 한 장 (24 GB) · 128 GB RAM · Muse 3.8bpw + DFlash2 · Qwen4 3.75bpw + DFlash2", fill=SUB, font=note_font)
    draw.text((104, H - 146), "• 무결성 확인: 4슬롯 비밀글 4/4 (누수 0) · AR==배치Spec 일치 · 21 cubin spill 0 · 단위 시험 687건 통과", fill=SUB, font=note_font)
    draw.text((104, H - 110), "• 기본값 DS_MAX_RUNNING=1 (혼자 돌리기 100% 유지) · 2~4 지정 시 4슬롯 + 능동 Far 1M×4 자동 가동", fill=RED, font=note_font)

    date_font = ImageFont.truetype(SHILLA_M, 26)
    sign_font = ImageFont.truetype(SHILLA_B, 46)
    draw.text((W - 560, H - 184), "2026년 12월 30일", fill=SUB, font=date_font)
    draw.text((W - 560, H - 142), "돌 쇠  올 림", fill=INK, font=sign_font)

    main_seal = make_seal(["돌", "쇠", "백", "!"], size=138, seed=88)
    bg_rgba.alpha_composite(main_seal, (W - 252, H - 196))

    final_img = bg_rgba.convert("RGB")
    final_img.save(OUT_PATH, "PNG", optimize=True)
    if TMP_CHART.exists():
        TMP_CHART.unlink()
    print(f"Saved: {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes, {final_img.size})")


if __name__ == "__main__":
    main()
