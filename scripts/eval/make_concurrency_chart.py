"""동시성 Phase 3 공식 2×2 벤치마크 장표 생성 (RTX 3090 24GB + 128GB DDR4 1차 실측 전용)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

BG = '#0b1220'
PANEL = '#111b2e'
GRID = '#26364f'
TEXT = '#e6edf8'
MUTED = '#93a4bd'
BEFORE = '#64748b'
ACCENTS = {'p1': '#38bdf8', 'p2': '#a78bfa', 'p3': '#34d399', 'p4': '#fbbf24'}

FONT_CANDIDATES = [
    ('C:/Windows/Fonts/malgun.ttf', 'C:/Windows/Fonts/malgunbd.ttf', 'Malgun Gothic'),
    ('/usr/share/fonts/truetype/nanum/NanumGothic.ttf', '/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf', 'NanumGothic'),
    ('/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf', '/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf', 'NanumBarunGothic'),
    ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', 'Noto Sans CJK KR'),
]


def setup_font():
    for regular, bold, family in FONT_CANDIDATES:
        if Path(regular).is_file():
            font_manager.fontManager.addfont(regular)
            if Path(bold).is_file():
                font_manager.fontManager.addfont(bold)
            plt.rcParams['font.family'] = family
            plt.rcParams['axes.unicode_minus'] = False
            return family
    plt.rcParams['axes.unicode_minus'] = False
    return 'DejaVu Sans'


def style_axis(ax, title, subtitle, accent):
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(0.8)
    ax.tick_params(colors=TEXT, labelsize=10)
    ax.grid(True, axis='y', color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, color=TEXT, fontsize=14, fontweight='bold', loc='left', pad=26)
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9.2, va='bottom')


def grouped_bars(ax, categories, before, after, notes, accent, fmt_before='{:.1f}', fmt_after='{:.2f}'):
    xs = range(len(categories))
    width = 0.34
    b1 = ax.bar([x - width / 2 for x in xs], before, width, color=BEFORE, label='기준 (이전)', zorder=3)
    b2 = ax.bar([x + width / 2 for x in xs], after, width, color=accent, label='신규 (Phase 3)', zorder=3)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(categories, color=TEXT, fontsize=10.5)
    ax.set_ylabel('tok/s', color=MUTED, fontsize=10)
    for rect, value in zip(b1, before):
        ax.text(rect.get_x() + rect.get_width() / 2, value, fmt_before.format(value), ha='center', va='bottom',
                color=MUTED, fontsize=8.5)
    top = max(after + before) if (after or before) else 1
    for rect, value, note in zip(b2, after, notes):
        ax.text(rect.get_x() + rect.get_width() / 2, value, f"{fmt_after.format(value)}\n{note}", ha='center',
                va='bottom', color=TEXT, fontsize=9, fontweight='bold', linespacing=1.1)
    ax.set_ylim(0, top * 1.28)
    ax.legend(loc='upper right', frameon=False, fontsize=9, labelcolor=TEXT, ncol=1)
    return b1, b2


def make_chart(output_path):
    family = setup_font()
    fig = plt.figure(figsize=(14.5, 9.8), dpi=160, facecolor=BG)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.855, bottom=0.145, hspace=0.72, wspace=0.20)

    fig.text(0.065, 0.955, '돌쇠엔진 동시성 Phase 3 공식 실측 — 단일 RTX 3090 24GB · 최대 4명 동시 서빙',
             color=TEXT, fontsize=21, fontweight='bold')
    fig.text(0.065, 0.922,
             'RTX 3090 24GB + 128GB DDR4 · feat/concurrency-max4 @ 7b1c01e · Muse-Glimmer-1.5-30B FITQ2 3.8bpw + DFlash2 / Qwen4-35B-A3B FITQ2 3.75bpw + DFlash2 8bpw',
             color=MUTED, fontsize=10)

    ax1 = fig.add_subplot(2, 2, 1)
    style_axis(ax1, '① Muse 동시 처리량 (tok/s)', 'T=0 · 기준 AR 단독 → 신규 배치 Spec (B×K ≤ 16)', ACCENTS['p1'])
    grouped_bars(ax1, ['C=1', 'C=2', 'C=4'], [398.7, 93.45, 162.1], [400.3, 474.55, 380.48],
                 ['유지 (+0.4%)', '5.08×', '2.35×'], ACCENTS['p1'])
    ax1.text(0.5, -0.27,
             'C1: Spec 398.7→400.30 유지 (+0.4%, AR 46.4 tok/s) · C2 배치 Spec 2×8=M16 acc 8.35/라운드 · C4 배치 Spec 4×4=M16 K=4 전수락',
             transform=ax1.transAxes, ha='center', va='top', color=MUTED, fontsize=8.5)

    ax2 = fig.add_subplot(2, 2, 2)
    style_axis(ax2, '② Qwen4 동시 처리량 (tok/s)', 'T=0 (C=4 T=0.7 top_p=0.95 포함) · 기준 AR → 신규 배치 Spec', ACCENTS['p2'])
    grouped_bars(ax2, ['C=1', 'C=2', 'C=3', 'C=4', 'C=4\nT=0.7'], [165.17, 257.3, 319.6, 384.0, 22.75],
                 [165.86, 466.4, 342.6, 384.0, 75.54], ['+0.4%', '1.81×', '1.07×', '유지', '3.32×'], ACCENTS['p2'])
    ax2.text(0.5, -0.27,
             'C1 비회귀: AR 165.17→165.86 · Spec 759.94→762.35 (최신 768.7 tok/s) · C4 기본 배치 Spec 상한 B=3 (B=4 강제 0.98×)',
             transform=ax2.transAxes, ha='center', va='top', color=MUTED, fontsize=8.5)

    ax3 = fig.add_subplot(2, 2, 3)
    style_axis(ax3, '③ 공유 Prefix 8K TTFT 단축 (ms, 로그)', '동일 긴 시스템 + 서로 다른 질문 순차 · 낮을수록 빠름', ACCENTS['p3'])
    cats3 = ['Muse 8K\n공유 Prefix', 'Qwen4 8K\n공유 Prefix']
    before3, after3, notes3 = [1834.0, 1419.9], [180.5, 90.0], ['10.16×', '15.4~16.1×']
    xs = range(2)
    width = 0.34
    b1 = ax3.bar([x - width / 2 for x in xs], before3, width, color=BEFORE, label='기준 (콜드)', zorder=3)
    b2 = ax3.bar([x + width / 2 for x in xs], after3, width, color=ACCENTS['p3'], label='신규 (캐시 적중)', zorder=3)
    ax3.set_yscale('log')
    ax3.set_ylim(40, 6500)
    ax3.tick_params(axis='y', labelsize=9)
    ax3.set_xticks(list(xs))
    ax3.set_xticklabels(cats3, color=TEXT, fontsize=10.5)
    ax3.set_ylabel('TTFT (ms, log)', color=MUTED, fontsize=10)
    for rect, value in zip(b1, before3):
        ax3.text(rect.get_x() + rect.get_width() / 2, value * 1.12, f'{value:,.1f} ms', ha='center', va='bottom',
                 color=MUTED, fontsize=8.8)
    for rect, value, note in zip(b2, after3, notes3):
        ax3.text(rect.get_x() + rect.get_width() / 2, value * 1.12, f'{value:,.1f} ms\n{note}', ha='center',
                 va='bottom', color=TEXT, fontsize=9, fontweight='bold', linespacing=1.1)
    ax3.legend(loc='upper right', frameon=False, fontsize=9, labelcolor=TEXT)
    ax3.text(0.5, -0.27,
             'Qwen4 cached 8,208 · 정답 4/4 · VRAM Δ0 B (동시 4건 8,208×4 전부 적중) · Muse Near 128K + Far 896K = 1M×4',
             transform=ax3.transAxes, ha='center', va='top', color=MUTED, fontsize=8.5)

    ax4 = fig.add_subplot(2, 2, 4)
    style_axis(ax4, '④ 인터리빙 ITL 단축 + 핵심 불변량', '디코드 중 콜드 프리필 중첩 · p50 ITL (ms)', ACCENTS['p4'])
    grouped_bars(ax4, ['Muse\n3디코드+4K 콜드', 'Qwen4\n3디코드+4K 콜드'], [207.2, 81.5], [101.7, 72.2],
                 ['2.04×', '-9.3 ms'], ACCENTS['p4'])
    ax4.set_ylabel('ITL (ms)', color=MUTED, fontsize=10)
    ax4.set_ylim(0, 300)
    ax4.legend(loc='upper right', bbox_to_anchor=(0.99, 0.86), frameon=False, fontsize=9, labelcolor=TEXT)
    for x, label in ((0.015, 'AR==Spec 비트동일'), (0.36, '비밀키 누수 0건'), (0.68, '1M×4 Far RAM')):
        ax4.text(x, 0.965, label, transform=ax4.transAxes, color=TEXT, fontsize=8.3, fontweight='bold',
                 va='top', ha='left', bbox={'boxstyle': 'round,pad=0.35', 'facecolor': '#1b2b44',
                                            'edgecolor': ACCENTS['p4'], 'linewidth': 0.9})
    ax4.text(0.5, -0.27,
             'Muse 진행 토큰 21→42~71 (2~3.5×) · Qwen4 67.11MB→4MB 3분할 H2D (4K PF 2,537→2,751 tok/s +8.4%)',
             transform=ax4.transAxes, ha='center', va='top', color=MUTED, fontsize=8.5)

    fig.text(0.065, 0.022,
             '검증: AR == 배치 Spec C1/C2/C4 Muse·Qwen4 7/7 비트 동일 (Qwen4 C3 3/3) · 비밀키 4/4 교차 누수 0 · '
             'DS_L2_DISCARD A/B 무효(기본 "0") · cargo test --workspace 676 PASS / 경고 0 · 전 수치 GPU0 1차 실측',
             color=MUTED, fontsize=8.2)
    fig.text(0.975, 0.022, f'font: {family}', color=GRID, fontsize=7, ha='right')

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=BG)
    plt.close(fig)
    return out


def main(argv=None):
    default = Path(__file__).resolve().parents[2] / 'docs' / 'BENCHMARK_CONCURRENCY_v3.2.0_2026-12-30.png'
    ap = argparse.ArgumentParser(description='동시성 Phase 3 공식 실측 2×2 장표 PNG 생성')
    ap.add_argument('--output', default=str(default))
    args = ap.parse_args(argv)
    out = make_chart(args.output)
    print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
