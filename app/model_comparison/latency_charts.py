# 파일 역할: 응답 시간 보고서의 그래프 네 가지를 PNG로 그린다.
"""Static charts of one report section. Combinations with too few samples for a
P95 are left out instead of being drawn as if they were reliable."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from app.model_comparison.latency_report import Combo, Section, combo_label
from app.model_comparison.latency_stats import MIN_SAMPLES

# Validated two-series palette on a white surface; text never wears these colors.
_FIRST, _SECOND = "#257de0", "#f47230"
_TEXT, _MUTED, _GRID, _CONTEXT = "#191919", "#666666", "#e6e6e6", "#cfcfcf"
_KOREAN_FONTS = (
    "Apple SD Gothic Neo", "NanumGothic", "Noto Sans CJK KR", "Malgun Gothic",
)
_AXIS_NAMES = {
    "generation_ms": "답변 생성 시간 (ms)",
    "ttft_ms": "첫 토큰까지의 시간 (ms)",
    "latency_ms": "사례 하나의 시간 (ms)",
}


def _font_family() -> list[str]:
    for name in _KOREAN_FONTS:
        try:
            font_manager.findfont(name, fallback_to_default=False)
        except ValueError:
            continue
        return [name, "DejaVu Sans"]
    return ["DejaVu Sans"]


def _style() -> dict:
    return {
        "font.family": _font_family(),
        "axes.unicode_minus": False,
        "font.size": 10,
        "text.color": _TEXT,
        "axes.labelcolor": _MUTED,
        "xtick.color": _MUTED,
        "ytick.color": _TEXT,
        "axes.edgecolor": _GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "ytick.major.size": 0,
        "xtick.major.size": 0,
    }


def drawable(section: Section) -> list[Combo]:
    """Combinations with enough samples, fastest median first."""
    enough = [c for c, f in section.combos.items() if f["n"] >= MIN_SAMPLES["p95"]]
    return sorted(enough, key=lambda c: section.combos[c]["p50"].value)


def _name(section: Section, combo: Combo) -> str:
    label = combo_label(combo).replace(" @ ", "\n")
    return f"{label}  (n={section.combos[combo]['n']})"


def _conditions_text(section: Section) -> str:
    env = section.environment
    return (
        f"{section.routing} · {env['run_location'] or '위치 미기록'} · "
        f"{section.prompt_version} · 캐시 {env['cache_mode'] or '미기록'} · "
        "예비(비Gold)"
    )


def _rows_figure(section: Section, combos: list[Combo], title: str, xlabel: str):
    figure, axis = plt.subplots(
        figsize=(9, 1.5 + 0.62 * len(combos)), layout="constrained"
    )
    figure.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    axis.set_title(_conditions_text(section), loc="left", fontsize=9, color=_MUTED)
    axis.set_yticks(range(len(combos)), [_name(section, c) for c in combos])
    axis.set_ylim(len(combos) - 0.4, -0.6)
    axis.set_xlabel(xlabel)
    axis.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    axis.grid(axis="x", color=_GRID, linewidth=0.8)
    return figure, axis


def _save(figure, path: Path) -> None:
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def _distribution(section: Section, combos: list[Combo], path: Path) -> None:
    figure, axis = _rows_figure(
        section, combos, "조합별 분포: 점 하나가 호출 하나",
        _AXIS_NAMES[section.judgement.primary_metric],
    )
    rng = np.random.default_rng(0)
    timeouts = False
    for row, combo in enumerate(combos):
        samples = section.samples[combo]
        for censored in (False, True):
            values = [s.value for s in samples if s.censored is censored]
            if not values:
                continue
            timeouts |= censored
            axis.scatter(
                values, row + rng.uniform(-0.2, 0.2, len(values)), s=24,
                marker=">" if censored else "o",
                facecolor="white" if censored else _FIRST,
                edgecolor=_SECOND if censored else "white",
                linewidth=1.2 if censored else 0.6,
                alpha=1 if censored else 0.65,
            )
        axis.vlines(
            section.combos[combo]["p50"].value, row - 0.32, row + 0.32,
            color=_TEXT, linewidth=2,
        )
    axis.plot([], [], color=_TEXT, linewidth=2, label="중간값")
    if timeouts:
        axis.scatter(
            [], [], marker=">", facecolor="white", edgecolor=_SECOND,
            label="타임아웃 (이 값 이상)",
        )
    axis.set_xlim(left=0)
    figure.legend(loc="outside upper right", frameon=False, ncols=2, fontsize=9)
    _save(figure, path)


def _percentiles(section: Section, combos: list[Combo], path: Path) -> None:
    figure, axis = _rows_figure(
        section, combos, "P50과 P95, 95% 신뢰구간",
        _AXIS_NAMES[section.judgement.primary_metric],
    )
    for name, color, shift in (("p50", _FIRST, -0.14), ("p95", _SECOND, 0.14)):
        for row, combo in enumerate(combos):
            facts = section.combos[combo]
            point, interval = facts[name], facts["ci95"][name]
            if interval is not None:
                axis.hlines(
                    row + shift, interval[0].value, interval[1].value,
                    color=color, linewidth=2,
                )
                if interval[1].at_least:
                    # The upper end is only known to be at least this far.
                    axis.plot(
                        interval[1].value, row + shift, marker=">", markersize=7,
                        color=color, linestyle="none",
                    )
            axis.plot(
                point.value, row + shift, marker="o", markersize=8, color=color,
                markeredgecolor="white", linestyle="none",
                label=name.upper() if row == 0 else None,
            )
            end = interval[1].value if interval is not None else point.value
            axis.annotate(
                f"{point.value:,.0f}" + (" 이상" if point.at_least else ""),
                (max(end, point.value), row + shift), xytext=(7, 0),
                textcoords="offset points", va="center", fontsize=8, color=_MUTED,
            )
    axis.set_xlim(left=0)
    axis.margins(x=0.12)
    figure.legend(loc="outside upper right", frameon=False, ncols=2, fontsize=9)
    _save(figure, path)


def _time_blocks(section: Section, combos: list[Combo], path: Path) -> None:
    blocks = list(
        dict.fromkeys(b for c in combos for b in section.combos[c]["by_time_block"])
    )
    if len(blocks) < 2:
        return  # one block shows no change over time
    columns = min(3, len(combos))
    rows = -(-len(combos) // columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(3.3 * columns, 1.1 + 2.1 * rows),
        sharex=True, sharey=True, squeeze=False, layout="constrained",
    )
    figure.suptitle(
        "시간대 묶음별 중간값\n", x=0.01, ha="left", fontsize=13, fontweight="bold"
    )
    figure.text(
        0.01, 0.955 if rows > 1 else 0.9, _conditions_text(section),
        fontsize=9, color=_MUTED, va="top",
    )

    def line(combo):
        found = section.combos[combo]["by_time_block"]
        return [found[b]["p50"].value if b in found else np.nan for b in blocks]

    for axis, combo in zip(axes.flat, combos, strict=False):
        for other in combos:
            if other != combo:
                axis.plot(line(other), color=_CONTEXT, linewidth=1)
        axis.plot(
            line(combo), color=_FIRST, linewidth=2, marker="o", markersize=7,
            markeredgecolor="white",
        )
        counts = sorted(
            {part["n"] for part in section.combos[combo]["by_time_block"].values()}
        )
        size = f"{counts[0]}~{counts[-1]}" if len(counts) > 1 else counts[0]
        axis.set_title(
            combo_label(combo).replace(" @ ", "\n")
            + f"  (묶음당 n={size})",
            loc="left", fontsize=8.5,
        )
        axis.set_xticks(range(len(blocks)), blocks)
        axis.grid(axis="y", color=_GRID, linewidth=0.8)
        axis.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
        axis.set_ylim(bottom=0)
        axis.margins(x=0.15)
    for index, axis in enumerate(axes.flat):
        if index >= len(combos):
            axis.set_visible(False)
        elif index + columns >= len(combos):
            axis.tick_params(labelbottom=True)
    figure.supylabel(
        _AXIS_NAMES[section.judgement.primary_metric], fontsize=9, color=_MUTED
    )
    figure.supxlabel("회색 선은 다른 조합", fontsize=8, color=_MUTED)
    _save(figure, path)


def _composition(section: Section, combos: list[Combo], path: Path) -> None:
    combos = [c for c in combos if section.combos[c]["ttft_median_ms"] is not None]
    if not combos:
        return
    figure, axis = _rows_figure(
        section, combos, "첫 토큰까지와 그 뒤의 시간",
        "각 구간의 중간값 (ms). 두 중간값의 합은 전체 중간값과 다를 수 있음",
    )
    first = [section.combos[c]["ttft_median_ms"] for c in combos]
    rest = [section.combos[c]["after_first_chunk_median_ms"] for c in combos]
    rows = range(len(combos))
    bar = {"height": 0.5, "edgecolor": "white", "linewidth": 2}
    axis.barh(rows, first, color=_FIRST, label="첫 토큰까지", **bar)
    axis.barh(rows, rest, left=first, color=_SECOND, label="첫 토큰 뒤", **bar)
    for row, (a, b) in enumerate(zip(first, rest, strict=True)):
        axis.annotate(
            f"{a:,.0f} + {b:,.0f}", (a + b, row), xytext=(6, 0),
            textcoords="offset points", va="center", fontsize=8, color=_MUTED,
        )
    axis.margins(x=0.15)
    axis.set_xlim(left=0)
    figure.legend(loc="outside upper right", frameon=False, ncols=2, fontsize=9)
    _save(figure, path)


def draw_section(section: Section, folder: Path, prefix: str) -> dict[str, str]:
    """Write the charts; return title -> file name. Empty without enough samples."""
    combos = drawable(section)
    if not combos:
        return {}
    folder.mkdir(parents=True, exist_ok=True)
    charts = {
        "조합별 분포": ("distribution", _distribution),
        "P50과 P95, 95% 신뢰구간": ("percentiles", _percentiles),
        "시간대 묶음별 중간값": ("time_blocks", _time_blocks),
        "첫 토큰까지와 그 뒤의 시간": ("composition", _composition),
    }
    written = {}
    with plt.rc_context(_style()):
        for title, (name, draw) in charts.items():
            path = folder / f"{prefix}_{name}.png"
            draw(section, combos, path)
            if path.is_file():
                written[title] = path.name
    return written
