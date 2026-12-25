"""Publication-quality FES projection and macrostate pie chart plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np


def configure_mpl(dpi: int = 400) -> None:
    """Apply clean, consistent matplotlib styling for publication figures."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.linewidth": 1.4,
        "xtick.major.width": 1.3,
        "ytick.major.width": 1.3,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "savefig.dpi": dpi,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def plot_fes_background(
    ax: plt.Axes,
    xc: np.ndarray,
    yc: np.ndarray,
    fes: np.ndarray,
    alpha: float = 0.50,
    nlevels: int = 100,
    cmap: str = "nipy_spectral",
):
    """Render a 2D free energy surface contourf matching PyEMMA's visual style."""
    vmax = float(np.nanmax(fes))
    levels = np.linspace(0.0, vmax, nlevels)
    return ax.contourf(xc, yc, fes, levels=levels, cmap=cmap, alpha=alpha)


def plot_fes_overlay(
    xc: np.ndarray,
    yc: np.ndarray,
    fes: np.ndarray,
    series: Sequence[tuple[np.ndarray, np.ndarray, dict]],
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    out_path: str | Path,
    *,
    equal_aspect: bool = False,
    vlines: Sequence[float] = (),
    hlines: Sequence[float] = (),
    fes_alpha: float = 0.48,
    legend_above: bool = False,
    dpi: int = 400,
) -> Path:
    """Plot multiple ensemble scatter overlays onto a single 2D reweighted FES."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    cf = plot_fes_background(ax, xc, yc, fes, alpha=fes_alpha)

    for x, y, style in series:
        ax.scatter(x, y, **style)
    for xv in vlines:
        ax.axvline(x=xv, color="black", linestyle="--", linewidth=2.0, zorder=3)
    for yv in hlines:
        ax.axhline(y=yv, color="black", linestyle="--", linewidth=2.0, zorder=3)

    ax.set_xlabel(xlabel, fontsize=26)
    ax.set_ylabel(ylabel, fontsize=26)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if equal_aspect:
        ax.set_aspect("equal")
    ax.tick_params(axis="both", labelsize=22)

    cbar = fig.colorbar(cf, ax=ax, pad=0.03, fraction=0.046)
    cbar.set_label("free energy / kT", fontsize=20, labelpad=10)
    cbar.locator = MultipleLocator(2)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=16)

    if legend_above:
        leg = ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.015),
            ncol=3,
            fontsize=12.5,
            frameon=True,
            facecolor="white",
            edgecolor="#CCCCCC",
            framealpha=0.95,
            columnspacing=1.0,
            handletextpad=0.4,
            markerscale=1.1,
        )
    else:
        leg = ax.legend(
            loc="upper right",
            fontsize=13.5,
            frameon=True,
            facecolor="white",
            edgecolor="#CCCCCC",
            framealpha=0.92,
            markerscale=1.15,
        )
    leg.set_zorder(10)

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fes_panels(
    xc: np.ndarray,
    yc: np.ndarray,
    fes: np.ndarray,
    panels: Sequence[dict],
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    out_path: str | Path,
    *,
    equal_aspect: bool = False,
    vlines: Sequence[float] = (),
    hlines: Sequence[float] = (),
    fes_alpha: float = 0.52,
    figsize: tuple[float, float] = (13.5, 11.2),
    dpi: int = 400,
) -> Path:
    """Plot a 2x2 comparison grid of ensembles on an identical 2D reweighted FES."""
    configure_mpl(dpi=dpi)
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True, sharey=True)
    panel_labels = ["A", "B", "C", "D"]
    cf = None

    for idx, (ax, p) in enumerate(zip(axes.flat, panels)):
        cf = plot_fes_background(ax, xc, yc, fes, alpha=fes_alpha)
        for x, y, st in p["series"]:
            ax.scatter(x, y, **st)
        for xv in vlines:
            ax.axvline(x=xv, color="black", linestyle="--", linewidth=1.8, zorder=3)
        for yv in hlines:
            ax.axhline(y=yv, color="black", linestyle="--", linewidth=1.8, zorder=3)

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        if equal_aspect:
            ax.set_aspect("equal")
        ax.set_title(f"({panel_labels[idx]})  {p['title']}", fontsize=18, fontweight="bold", pad=10)
        ax.tick_params(axis="both", labelsize=16)

        if p.get("show_legend"):
            ax.legend(
                loc="upper right",
                fontsize=9.8,
                labelspacing=0.32,
                borderpad=0.4,
                frameon=True,
                facecolor="white",
                framealpha=0.92,
            )
        if p.get("annotation"):
            ax.text(
                0.96, 0.96, p["annotation"],
                transform=ax.transAxes, ha="right", va="top", fontsize=12.0,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#BBBBBB", alpha=0.92),
                zorder=10,
            )

    axes[1, 0].set_xlabel(xlabel, fontsize=20)
    axes[1, 1].set_xlabel(xlabel, fontsize=20)
    axes[0, 0].set_ylabel(ylabel, fontsize=20)
    axes[1, 0].set_ylabel(ylabel, fontsize=20)

    fig.subplots_adjust(right=0.88, wspace=0.08, hspace=0.19)
    cbar_ax = fig.add_axes([0.90, 0.13, 0.025, 0.74])
    cbar = fig.colorbar(cf, cax=cbar_ax)
    cbar.set_label("free energy / kT", fontsize=18, labelpad=10)
    cbar.locator = MultipleLocator(2)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=14)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _render_pie_on_axis(
    ax: plt.Axes,
    probs: Mapping[str, float],
    state_keys: Sequence[str],
    state_labels: Mapping[str, str],
    state_colors: Mapping[str, str],
    text_colors: Mapping[str, str],
    *,
    threshold: float = 0.00005,
    font_scale: float = 1.0,
) -> None:
    """Internal helper to draw a non-overlapping labeled pie chart with consistent colors."""
    keys = [k for k in state_keys if probs.get(k, 0.0) >= threshold]
    vals = [probs[k] for k in keys]
    cols = [state_colors[k] for k in keys]

    wedges, _ = ax.pie(
        vals,
        colors=cols,
        startangle=140,
        counterclock=False,
        radius=1.0,
        wedgeprops=dict(edgecolor="white", linewidth=1.7),
    )
    ax.set_aspect("equal")

    small_annots = []
    for w, k, v in zip(wedges, keys, vals):
        pct = v * 100.0
        ang = 0.5 * (w.theta1 + w.theta2)
        rad = np.deg2rad(ang)
        if pct >= 10.0:
            if len(keys) == 1 or pct >= 99.95:
                r_txt = 0.0
            elif pct >= 90.0:
                r_txt = 0.36
            elif pct >= 40.0:
                r_txt = 0.50
            elif pct >= 15.0:
                r_txt = 0.56
            else:
                r_txt = 0.65
            ax.text(
                r_txt * np.cos(rad),
                r_txt * np.sin(rad),
                f"{state_labels[k]}\n{pct:.1f}%",
                ha="center",
                va="center",
                fontsize=(14.0 if pct >= 15 else 12.0) * font_scale,
                fontweight="bold",
                color=text_colors[k],
            )
        else:
            small_annots.append((ang, np.cos(rad), np.sin(rad), k, pct))

    if small_annots:
        left_side = [a for a in small_annots if a[1] < 0]
        right_side = [a for a in small_annots if a[1] >= 0]
        for side_sign, group in [(-1, left_side), (1, right_side)]:
            if not group:
                continue
            group.sort(key=lambda item: item[2])
            ys = [item[2] * 1.18 for item in group]
            min_gap = 0.28
            for i in range(1, len(ys)):
                if ys[i] - ys[i - 1] < min_gap:
                    ys[i] = ys[i - 1] + min_gap
            if ys[-1] > 1.20:
                shift = ys[-1] - 1.20
                ys = [y - shift for y in ys]

            for (_ang, cx, cy, k, pct), y_txt in zip(group, ys):
                x_txt = side_sign * 1.18
                ha = "left" if side_sign > 0 else "right"
                pct_str = f"{pct:.2f}%" if pct < 1.0 else f"{pct:.1f}%"
                ax.annotate(
                    f"{state_labels[k]} ({pct_str})",
                    xy=(cx * 0.96, cy * 0.96),
                    xytext=(x_txt, y_txt),
                    ha=ha,
                    va="center",
                    fontsize=12.2 * font_scale,
                    fontweight="bold",
                    color="#222222",
                    arrowprops=dict(arrowstyle="-", color="#555555", lw=1.25),
                )


def plot_standalone_pie(
    title: str,
    probs: Mapping[str, float],
    state_keys: Sequence[str],
    state_labels: Mapping[str, str],
    state_colors: Mapping[str, str],
    text_colors: Mapping[str, str],
    out_path: str | Path,
    dpi: int = 500,
) -> Path:
    """Save an independent standalone pie chart with fixed circle diameter."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    _render_pie_on_axis(ax, probs, state_keys, state_labels, state_colors, text_colors, font_scale=1.0)
    ax.text(0.0, 1.24, title, ha="center", va="bottom", fontsize=21, fontweight="bold", color="#111111")
    ax.set_xlim(-2.05, 1.35)
    ax.set_ylim(-1.12, 1.42)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


def plot_standalone_legend(
    state_keys: Sequence[str],
    state_desc: Mapping[str, str],
    state_colors: Mapping[str, str],
    title: str,
    out_path: str | Path,
    dpi: int = 500,
) -> Path:
    """Save a standalone 2-column horizontal legend key with explicit CV thresholds."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(14.5, 2.3))
    ax.axis("off")
    handles = [
        Patch(facecolor=state_colors[k], edgecolor="white", linewidth=1.2, label=state_desc[k])
        for k in state_keys
    ]
    leg = ax.legend(
        handles=handles,
        loc="center",
        ncol=2,
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
        title=title,
        title_fontsize=12.0,
        fontsize=10.8,
        handlelength=1.6,
        handleheight=1.1,
        columnspacing=1.8,
        labelspacing=0.65,
        borderpad=0.85,
    )
    leg.get_title().set_fontweight("bold")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def plot_multipanel_pie(
    ensembles: Sequence[tuple[str, Mapping[str, float]]],
    state_keys: Sequence[str],
    state_labels: Mapping[str, str],
    state_desc_compact: Mapping[str, str],
    state_colors: Mapping[str, str],
    text_colors: Mapping[str, str],
    suptitle: str,
    legend_title: str,
    legend_note: str,
    out_path: str | Path,
    dpi: int = 500,
) -> Path:
    """Save a 2x3 multi-panel pie chart grid (5 ensembles + shared legend card)."""
    configure_mpl(dpi=dpi)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.2))
    positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    tags = ["(A)", "(B)", "(C)", "(D)", "(E)"]

    for tag, (r, c), (title, probs) in zip(tags, positions, ensembles):
        ax = axes[r, c]
        _render_pie_on_axis(ax, probs, state_keys, state_labels, state_colors, text_colors, font_scale=0.85)
        ax.set_title(f"{tag}  {title}", fontsize=15.5, fontweight="bold", pad=14)
        ax.set_xlim(-1.90, 1.45)
        ax.set_ylim(-1.20, 1.32)

    ax_leg = axes[1, 2]
    ax_leg.axis("off")
    handles = [
        Patch(facecolor=state_colors[k], edgecolor="white", linewidth=1.2, label=state_desc_compact[k])
        for k in state_keys
    ]
    leg = ax_leg.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.46, 0.56),
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
        fontsize=10.2,
        title=legend_title,
        title_fontsize=12.8,
        handlelength=1.4,
        handleheight=1.1,
        labelspacing=0.80,
        borderpad=0.85,
    )
    leg.get_title().set_fontweight("bold")
    ax_leg.text(
        0.46, 0.14, legend_note,
        transform=ax_leg.transAxes,
        ha="center", va="center",
        fontsize=10.2, color="#333333",
    )

    fig.suptitle(suptitle, fontsize=19.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.04, wspace=0.06, hspace=0.28)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path
