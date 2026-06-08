"""
PCB placement visualization tool.

The renderer reuses framework.PCBLayout so component orientation, physical
dimensions and pin coordinates match the HPWL calculation used by the optimizer.
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from framework import PCBLayout, load_dataset


def _component_color(layout: PCBLayout, name: str, max_area: float) -> tuple[str, str, float]:
    comp = layout.components[name]
    area = comp.physical_width * comp.physical_height
    ratio = area / max_area if max_area > 0 else 0.0
    if ratio > 0.15:
        return "#FFF8DC", "#8B7355", 2.0
    return "#B3D9FF", "#336699", 1.2


def visualize(
    benchmark_dir: str,
    output_path: str | None = None,
    show_pins: bool = True,
    show_nets: bool = True,
    max_net_degree: int | None = None,
    dpi: int = 200,
    figsize: tuple[float, float] | None = None,
) -> str:
    layout = load_dataset(benchmark_dir)
    bench_name = os.path.basename(benchmark_dir.rstrip("/\\"))

    min_x = layout.canvas_left - 5
    max_x = layout.canvas_right + 5
    min_y = layout.canvas_bottom - 5
    max_y = layout.canvas_top + 5

    if figsize is None:
        width_inches = 20
        height_inches = width_inches * (max_y - min_y) / max(1.0, max_x - min_x)
        figsize = (width_inches, max(height_inches, 10))

    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
    max_area = max(
        c.physical_width * c.physical_height for c in layout.components.values()
    )

    if show_nets:
        cmap = matplotlib.colormaps.get_cmap("tab20").resampled(20)
        for idx, net in enumerate(layout.nets):
            if max_net_degree is not None and len(net.pins) > max_net_degree:
                continue

            coords = []
            for pin in net.pins:
                pos = layout.get_pin_absolute_position(pin)
                if pos is not None:
                    coords.append((pos.x, pos.y))
            if len(coords) < 2:
                continue

            color = cmap(idx % 20)
            for j in range(1, len(coords)):
                ax.plot(
                    [coords[0][0], coords[j][0]],
                    [coords[0][1], coords[j][1]],
                    color=color,
                    linewidth=0.8,
                    alpha=0.55,
                    zorder=1,
                )

    for name in sorted(layout.components.keys()):
        comp = layout.components[name]
        facecolor, edgecolor, linewidth = _component_color(layout, name, max_area)
        rect = patches.Rectangle(
            (comp.x, comp.y),
            comp.physical_width,
            comp.physical_height,
            linewidth=linewidth,
            edgecolor=edgecolor,
            facecolor=facecolor,
            alpha=0.9,
            zorder=2,
        )
        ax.add_patch(rect)

        area = comp.physical_width * comp.physical_height
        ratio = area / max_area if max_area > 0 else 0.0
        fontsize = 5 if ratio < 0.05 else (7 if ratio < 0.15 else 8)
        ax.text(
            comp.x + comp.physical_width / 2.0,
            comp.y + comp.physical_height / 2.0,
            name,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if ratio > 0.15 else "normal",
            color="#333333",
            zorder=3,
        )

    physical_pins: dict[tuple[str, float, float], tuple[float, float]] = {}
    pin_net_count: defaultdict[tuple[str, float, float], int] = defaultdict(int)
    for net in layout.nets:
        if max_net_degree is not None and len(net.pins) > max_net_degree:
            continue
        for pin in net.pins:
            pos = layout.get_pin_absolute_position(pin)
            if pos is None:
                continue
            key = (pin.component_name, round(pos.x, 3), round(pos.y, 3))
            physical_pins[key] = (pos.x, pos.y)
            pin_net_count[key] += 1

    if show_pins:
        for key, (px, py) in physical_pins.items():
            n_nets = pin_net_count.get(key, 0)
            ms = 3.5 if n_nets > 2 else (2.5 if n_nets > 0 else 2.0)
            ax.plot(
                px,
                py,
                "o",
                markerfacecolor="white",
                markeredgewidth=0.8,
                markeredgecolor="#222222",
                markersize=ms,
                zorder=4,
            )

    multi_pin_nets = sum(1 for net in layout.nets if len(net.pins) >= 2)
    single_pin_nets = sum(1 for net in layout.nets if len(net.pins) == 1)
    total_pins = sum(len(net.pins) for net in layout.nets)
    hpwl = layout.compute_total_hpwl()

    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)
    ax.set_aspect("equal")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(
        f"PCB Placement Visualization - {bench_name}\n"
        f"{len(layout.components)} components | {len(layout.nets)} nets "
        f"({multi_pin_nets} multi-pin, {single_pin_nets} single-pin) | "
        f"{total_pins} pins | HPWL {hpwl:.2f}"
    )
    ax.grid(True, alpha=0.1, linewidth=0.3)

    legend_elements = [
        patches.Patch(facecolor="#FFF8DC", edgecolor="#8B7355", label="Large IC"),
        patches.Patch(facecolor="#B3D9FF", edgecolor="#336699", label="Component"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="white",
            markeredgecolor="#222222",
            markersize=5,
            markeredgewidth=1,
            label="Pin",
        ),
        Line2D([0], [0], color="#888888", linewidth=1, label="Net connection"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper right",
        fontsize=7,
        framealpha=0.9,
        edgecolor="#cccccc",
    )
    plt.tight_layout()

    if output_path is None:
        output_path = os.path.join(benchmark_dir, f"{bench_name}_visualization.png")

    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print(
        f"Saved: {output_path} ({len(layout.components)} comps, "
        f"{len(layout.nets)} nets, HPWL {hpwl:.2f})"
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize PCB placement from Bookshelf files.")
    parser.add_argument("benchmark_dir", help="Path to a dataset directory.")
    parser.add_argument("-o", "--output", default=None, help="Output image path.")
    parser.add_argument("--no-pins", action="store_true", help="Hide pin positions.")
    parser.add_argument("--no-nets", action="store_true", help="Hide net connections.")
    parser.add_argument(
        "--max-net-degree",
        type=int,
        default=None,
        help="Only draw nets with degree <= N.",
    )
    parser.add_argument("--dpi", type=int, default=200, help="Output DPI.")
    args = parser.parse_args()

    visualize(
        args.benchmark_dir,
        output_path=args.output,
        show_pins=not args.no_pins,
        show_nets=not args.no_nets,
        max_net_degree=args.max_net_degree,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
