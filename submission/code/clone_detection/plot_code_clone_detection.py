import os
import json
import yaml
import argparse
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import numpy as np

def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}

def aggregate_clone_distribution(preds_path: str):
    with open(preds_path, "r") as f:
        data = json.load(f)

    agent_counts = defaultdict(Counter)

    for difficulty, instances in data.items():
        if not isinstance(instances, dict):
            continue
        for instance_id, agents in instances.items():
            if not isinstance(agents, dict):
                continue
            for agent_name, record in agents.items():
                if not isinstance(record, dict):
                    continue
                if not record.get("resolved", False):
                    continue  # only resolved=true

                pred = record.get("prediction")
                if pred and isinstance(pred, dict):
                    clone_type = str(pred.get("classification", "")).lower()
                else:
                    clone_type = ""

                if clone_type in ("type-1", "type-2", "type-3"):
                    agent_counts[agent_name][clone_type] += 1
                else:
                    agent_counts[agent_name]["n/a"] += 1

    # Convert to percentages
    agent_percents = {}
    for agent, counter in agent_counts.items():
        total = sum(counter.values())
        if total == 0:
            continue
        agent_percents[agent] = {t: (counter.get(t, 0) / total) * 100 
                                 for t in ["n/a", "type-1", "type-2", "type-3"]}

    return agent_percents

def aggregate_clone_breakdown(preds_path: str, difficulty_map: dict):
    with open(preds_path, "r") as f:
        data = json.load(f)

    # structure: difficulty → agent → counts
    breakdown = defaultdict(lambda: defaultdict(Counter))

    for diff_bucket, instances in data.items():
        if not isinstance(instances, dict):
            continue
        difficulty = difficulty_map.get(diff_bucket, None)
        if not difficulty:
            continue

        for instance_id, agents in instances.items():
            if not isinstance(agents, dict):
                continue
            for agent_name, record in agents.items():
                if not isinstance(record, dict):
                    continue
                if not record.get("resolved", False):
                    continue

                pred = record.get("prediction")
                if pred and isinstance(pred, dict):
                    clone_type = str(pred.get("classification", "")).lower()
                else:
                    clone_type = ""

                if clone_type in ("type-1", "type-2", "type-3"):
                    breakdown[difficulty][agent_name][clone_type] += 1
                else:
                    breakdown[difficulty][agent_name]["n/a"] += 1

    # Normalize to percentages
    breakdown_percent = defaultdict(dict)
    for difficulty, agent_dict in breakdown.items():
        for agent, counter in agent_dict.items():
            total = sum(counter.values())
            if total == 0:
                continue
            breakdown_percent[difficulty][agent] = {
                t: (counter.get(t, 0) / total) * 100
                for t in ["n/a", "type-1", "type-2", "type-3"]
            }

    return breakdown_percent



def plot_clone_distribution(agent_percents, save_path=None):
    agents = list(agent_percents.keys())
    types = ["n/a", "type-1", "type-2", "type-3"]

    data = np.array([[agent_percents[a].get(t, 0) for t in types] for a in agents])

    x = np.arange(len(types))
    width = 0.8 / len(agents)

    fig, ax = plt.subplots(figsize=(8,6))
    colors = ["royalblue", "firebrick", "goldenrod", "seagreen", "mediumpurple"]

    for i, agent in enumerate(agents):
        bars = ax.bar(x + i*width, data[i], width, label=agent, color=colors[i % len(colors)])
        for bar, val in zip(bars, data[i]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))

    ax.set_xticks(x + width*(len(agents)-1)/2)
    ax.set_xticklabels(types, fontsize=11)
    ax.set_ylabel("% of Resolved Instances", fontsize=12)
    ax.set_title("Clone Distribution by Agent", fontsize=14, weight="bold")
    ax.set_ylim(0, max(data.flatten())*1.3)
    ax.legend(frameon=False, fontsize=10)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        print(f"[ok] plot saved to {save_path}")
    else:
        plt.show()

def export_latex_breakdown(breakdown_percent, agent_labels, save_path,
                           caption="Clone breakdown per difficulty and agent."):
    difficulties = ["Easy", "Moderate", "Hard"]
    clone_types = ["n/a", "type-1", "type-2", "type-3"]
    colors = ["blue!70", "gray!70", "yellow!80!orange", "orange!90"]

    # build y-coords dynamically
    agents = sorted({a for d in breakdown_percent.values() for a in d.keys()})
    y_coords = []
    for diff in difficulties:
        for agent in agents:
            short = agent_labels.get(agent, agent)
            y_coords.append(f"{diff} ({short})")

    lines = []
    lines.append("\\begin{figure*}[htbp]")
    lines.append("  \\centering")
    lines.append("  \\begin{tikzpicture}")
    lines.append("    \\begin{axis}[")
    lines.append("        xbar stacked,")
    lines.append("        bar width=6pt,")
    lines.append("        width=0.9\\textwidth,")
    lines.append("        height=8cm,")
    lines.append("        xmin=0, xmax=100,")
    lines.append("        xlabel={Percentage},")
    lines.append(f"        symbolic y coords={{ {', '.join(y_coords)} }},")
    lines.append("        ytick=data,")
    lines.append("        y dir=reverse,")
    lines.append("        enlarge y limits=0.05,")
    lines.append("        legend style={at={(0.5,-0.15)},anchor=north,legend columns=-1, font=\\footnotesize},")
    lines.append("        title={Clone Breakdown per Difficulty by Agent},")
    lines.append("        title style={yshift=10pt, font=\\bfseries},")
    lines.append("    ]")

    # add stacked bars
    for diff in difficulties:
        if diff not in breakdown_percent:
            continue
        for agent in agents:
            vals = breakdown_percent[diff].get(agent, {})
            short = agent_labels.get(agent, agent)
            y_label = f"{diff} ({short})"

            for k, clone_type in enumerate(clone_types):
                val = vals.get(clone_type, 0.0)
                lines.append(
                    f"    \\addplot+[xbar, fill={colors[k]}] coordinates {{ ({val:.1f},{y_label}) }};"
                )

    lines.append(f"    \\legend{{ {', '.join(clone_types)} }}")
    lines.append("    \\end{axis}")
    lines.append("  \\end{tikzpicture}")
    lines.append(f"  \\caption{{{caption}}}")
    lines.append("  \\label{fig:clone-breakdown}")
    lines.append("\\end{figure*}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        f.write("\n".join(lines))
    print(f"[ok] Breakdown LaTeX saved to {save_path}")

def export_latex_breakdown_groupplot(
    breakdown_percent: dict,
    agent_labels: dict,
    save_path: str,
    *,
    caption: str = "Clone breakdown per difficulty and agent.",
    title: str = "Clone Breakdown per Difficulty by Agent",
):
    """
    Write a LaTeX .tex file that recreates the 3-panel PNG breakdown:
    - groupplot with 3 subplots: Easy, Moderate, Hard
    - horizontal stacked bars for agents in each subplot
    """
    difficulties = ["Easy", "Moderate", "Hard"]
    clone_types = ["n/a", "type-1", "type-2", "type-3"]
    colors = ["blue!70", "gray!70", "yellow!80!orange", "orange!90"]

    # Agent order (consistent across panels)
    agents_raw = sorted({a for d in breakdown_percent.values() for a in d.keys()})
    agents_short = [agent_labels.get(a, a) for a in agents_raw]

    # y coords (short names only) – wrapped in braces for safety
    ycoords_items = [f"{{{short}}}" for short in agents_short]
    ycoords_str = ", ".join(ycoords_items)

    lines = []
    A = lines.append

    A("\\begin{figure*}[htbp]")
    A("  \\centering")
    A("  \\begin{tikzpicture}")
    A("    \\begin{groupplot}[")
    A("      group style={group size=3 by 1, horizontal sep=18pt},")
    A("      width=0.29\\textwidth,")
    A("      height=7cm")
    A("    ]")

    # helper to write one panel
    def write_panel(diff: str, put_legend: bool):
        A("      \\nextgroupplot[")
        A("        xbar stacked,")
        A("        xmin=0, xmax=100,")
        A("        xlabel={\\%},")
        A(f"        symbolic y coords={{ {ycoords_str} }},")
        A("        ytick=data,")
        A("        y dir=reverse,")
        A("        bar width=6pt,")
        if put_legend:
            # capture legend from this axis and reuse below the group
            A("        legend to name=clonelegend,")
            A("        legend columns=-1,")
        A(f"        title={{{diff}}}")
        A("      ]")

        # For each clone type, add a stacked series across agents
        for k, (ctype, color) in enumerate(zip(clone_types, colors)):
            coords = []
            for a_raw, a_short in zip(agents_raw, agents_short):
                val = breakdown_percent.get(diff, {}).get(a_raw, {}).get(ctype, 0.0)
                coords.append(f"({val:.1f},{{{a_short}}})")
            coords_str = " ".join(coords)
            A(f"      \\addplot+[xbar, fill={color}] coordinates {{ {coords_str} }};")

        if put_legend:
            A(f"      \\legend{{{', '.join(clone_types)}}}")

    # Write three panels
    for i, diff in enumerate(difficulties):
        write_panel(diff, put_legend=(i == 0))

    A("    \\end{groupplot}")
    # place the captured legend centered below all subplots
    A("    \\node at ($(group c1r1.south)!0.5!(group c3r1.south)$) [below=1.2cm]")
    A("      {\\pgfplotslegendfromname{clonelegend}};")
    A("  \\end{tikzpicture}")
    A(f"  \\caption{{{caption}}}")
    A("  \\label{fig:clone-breakdown}")
    A("\\end{figure*}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        f.write("\n".join(lines))
    print(f"[ok] Breakdown LaTeX (3-panel) saved to {save_path}")


def export_latex_breakdown_threepanel(
    breakdown_percent: dict,
    agent_labels: dict,
    difficulty_map: dict,
    save_path: str,
    *,
    caption: str = "Clone breakdown per difficulty and agent.",
):
    """
    Export a LaTeX .tex file with three horizontally arranged stacked bar plots
    (one per difficulty name in difficulty_map.values()).
    Legend entries are filled color boxes matching the bars.
    """

    # Use unique difficulty names from the config
    difficulties = list(dict.fromkeys(difficulty_map.values()))

    clone_types = ["n/a", "type-1", "type-2", "type-3"]
    colors = ["blue!70", "gray!70", "yellow!80!orange", "orange!90"]

    # Consistent agent order
    agents_raw = sorted({a for d in breakdown_percent.values() for a in d.keys()})
    agents_short = [agent_labels.get(a, a) for a in agents_raw]

    def make_axis_block(diff: str, xshift: str, show_labels: bool) -> list:
        lines = []
        lines.append(f"    % ---------------- {diff} ----------------")
        lines.append("    \\begin{axis}[")
        lines.append("        xbar stacked,")
        lines.append("        bar width=9pt,")
        lines.append("        width=0.52\\textwidth,")
        lines.append("        height=7cm,")  # taller for readability
        if xshift:
            lines.append(f"        at={{({xshift},0)}},")
        lines.append("        xmin=0, xmax=100,")
        lines.append("        xlabel={\\%},")
        lines.append(
            f"        symbolic y coords={{ {', '.join(agents_short)} }},"
        )
        lines.append("        ytick=data,")
        if not show_labels:
            lines.append("        yticklabels={},")
        lines.append("        y dir=reverse,")
        lines.append("        enlarge y limits=0.1,")
        lines.append(f"        title={{{diff}}}")
        lines.append("    ]")

        # Add stacked bars
        for k, (ctype, color) in enumerate(zip(clone_types, colors)):
            coords = []
            for a_raw, a_short in zip(agents_raw, agents_short):
                val = breakdown_percent.get(diff, {}).get(a_raw, {}).get(ctype, 0.0)
                coords.append(f"({val:.1f},{a_short})")
            coords_str = " ".join(coords)
            lines.append(
                f"      \\addplot+[xbar, fill={color}] coordinates {{ {coords_str} }};"
            )

        lines.append("    \\end{axis}")
        return lines

    # Build LaTeX figure
    lines = []
    A = lines.append
    A("\\begin{figure*}[htbp]")
    A("  \\centering")
    A("  \\begin{tikzpicture}")

    # Panels with spacing offsets
    for idx, diff in enumerate(difficulties):
        xshift = "" if idx == 0 else f"{6.0*idx}cm"  # adjust spacing as needed
        show_labels = idx == 0
        lines.extend(make_axis_block(diff, xshift, show_labels))

    A("  \\end{tikzpicture}")
    A("")
    A("  \\begin{center}")
    A("    \\begin{tikzpicture}")
    A("      \\begin{axis}[hide axis, legend columns=-1, legend style={/tikz/every even column/.append style={column sep=0.5cm}}]")
    for color, label in zip(colors, clone_types):
        A(f"        \\addplot+[xbar, fill={color}, area legend, draw=none] coordinates {{ (0,0) }}; \\addlegendentry{{{label}}}")
    A("      \\end{axis}")
    A("    \\end{tikzpicture}")
    A("  \\end{center}")
    A("")
    A(f"  \\caption{{{caption}}}")
    A("  \\label{{fig:clone-breakdown}}")
    A("\\end{figure*}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        f.write("\n".join(lines))
    print(f"[ok] Breakdown LaTeX saved to {save_path}")






def export_latex(agent_percents, save_path, caption="Clone distribution across agents for resolved patches."):
    agents = list(agent_percents.keys())
    types = ["N/A", "TYPE-1", "TYPE-2", "TYPE-3"]

    colors = ["blue!70", "red!80", "yellow!80!orange", "green!60!teal", "purple!70"]

    # Bar shifts: symmetric spacing across agents
    shift_step = 9  # distance between bars
    start_shift = -(shift_step * (len(agents)-1) // 2)

    lines = []
    lines.append("\\begin{figure*}[htbp]")
    lines.append("  \\centering")
    lines.append("    \\begin{tikzpicture}")
    lines.append("    \\begin{axis}[")
    lines.append("        ybar=0pt,")
    lines.append("        bar width=8pt,                  % slim bars")
    lines.append("        width=0.75\\textwidth,")
    lines.append("        height=4.2cm,")
    lines.append("        enlarge x limits=0.15,          % edge breathing room")
    lines.append("        ylabel={\\% of Resolved Instances},")
    lines.append("        xlabel={Clone Type},")
    lines.append(f"        symbolic x coords={{ {', '.join(types)} }},")
    lines.append("        xtick=data,")
    lines.append("        ymin=0, ymax=50,")
    lines.append("        ytick={0,10,20,30,40,50},")
    lines.append("        x tick label style={font=\\scshape},")
    lines.append("        legend style={at={(0.5,-0.25)},anchor=north,legend columns=-1, font=\\footnotesize},")
    lines.append("        title={Clone Distribution by Agent},")
    lines.append("        title style={yshift=10pt, font=\\bfseries},")
    lines.append("    ]")

    # Add plots
    for i, agent in enumerate(agents):
        coords = " ".join(f"({t},{agent_percents[agent].get(t.lower(), 0):.1f})" for t in types)
        color = colors[i % len(colors)]
        shift = start_shift + i * shift_step

        lines.append(f"    % {agent}")
        lines.append(f"    \\addplot[ybar, bar shift={shift}pt, fill={color}] ")
        lines.append(f"      coordinates {{ {coords} }};")

    lines.append("")
    lines.append(f"    \\legend{{{', '.join(agents)}}}")
    lines.append("    \\end{axis}")
    lines.append("    \\end{tikzpicture}")
    lines.append("")
    lines.append(f"    \\caption{{{caption}}}")
    lines.append("  \\label{{fig:clone-distribution}}")
    lines.append("\\end{figure*}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        f.write("\n".join(lines))
    print(f"[ok] LaTeX saved to {save_path}")

def print_breakdown_summary(breakdown_percent, save_path=None):
    lines = []
    lines.append("Clone breakdown per difficulty (resolved only):\n")
    for diff, agent_data in breakdown_percent.items():
        lines.append(f"{diff}:")
        for agent, vals in agent_data.items():
            total = sum(vals.values())
            lines.append(f"  {agent}: total {total:.1f}%")
            for t in ["n/a", "type-1", "type-2", "type-3"]:
                lines.append(f"    {t:6}: {vals.get(t, 0):.1f}%")
        lines.append("")

    text = "\n".join(lines)
    print(text)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            f.write(text)
        print(f"[ok] breakdown summary saved to {save_path}")

def plot_breakdown(breakdown_percent, agent_labels, save_path=None):
    difficulties = ["Easy", "Moderate", "Hard"]
    clone_types = ["n/a", "type-1", "type-2", "type-3"]
    colors = ["royalblue", "dimgray", "gold", "orange"]

    agents = sorted({a for d in breakdown_percent.values() for a in d.keys()})

    fig, axes = plt.subplots(1, len(difficulties), figsize=(12,4), sharey=True)

    for j, diff in enumerate(difficulties):
        ax = axes[j]
        bottom = np.zeros(len(agents))
        for k, ctype in enumerate(clone_types):
            vals = [breakdown_percent[diff].get(a, {}).get(ctype, 0) for a in agents]
            ax.barh(range(len(agents)), vals, left=bottom, color=colors[k], label=ctype if j==0 else "")
            bottom += np.array(vals)

        ax.set_title(diff)
        ax.set_xlim(0, 100)
        ax.set_yticks(range(len(agents)))
        if j == 0:
            ax.set_yticklabels([agent_labels.get(a,a) for a in agents])
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("%")


    fig.suptitle("Clone Breakdown per Difficulty by Agent")
    fig.legend(clone_types, loc="lower center", ncol=len(clone_types))

    # force y-axis labels on all subplots
    for ax in axes:
        ax.set_yticks(range(len(agents)))
        ax.set_yticklabels([agent_labels.get(a, a) for a in agents])

    plt.tight_layout(rect=[0,0.15,1,0.95])

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")  # <-- important
        print(f"[ok] breakdown plot saved to {save_path}")
    else:
        plt.show()

 
def main():
    parser = argparse.ArgumentParser(description="Plot clone-type % distribution per agent and export LaTeX.")
    parser.add_argument("config", type=str, help="Path to config.yml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    preds_path = cfg.get("preds_path")
    plot_path = cfg.get("plot_path")
    latex_path = cfg.get("latex_path")
    label_map = cfg.get("agent_labels", {})

    difficulty_map = cfg.get("difficulty_map", {})
    breakdown_path = cfg.get("latex_path_breakdown")


    breakdown_summary_path = cfg.get("summary_path_breakdown")
    breakdown_plot_path = cfg.get("plot_path_breakdown")
    breakdown_tex_path = cfg.get("latex_path_breakdown")

    if difficulty_map and (breakdown_summary_path or breakdown_plot_path or breakdown_tex_path):
        breakdown_percent = aggregate_clone_breakdown(preds_path, difficulty_map)
        if breakdown_summary_path:
            print_breakdown_summary(breakdown_percent, breakdown_summary_path)
        if breakdown_plot_path:
            plot_breakdown(breakdown_percent, label_map, breakdown_plot_path)
        if breakdown_tex_path:
            breakdown_percent = aggregate_clone_breakdown(preds_path, difficulty_map)

            export_latex_breakdown_threepanel(
                breakdown_percent,
                label_map,         # agent short names from config
                difficulty_map,    # mapping from config
                breakdown_path,    # output .tex file
                caption="Clone breakdown per difficulty and agent."
            )


    if not preds_path:
        raise SystemExit("Config must include 'preds_path'")

    agent_percents = aggregate_clone_distribution(preds_path)

    # Apply label mapping
    labeled_percents = {}
    for agent, vals in agent_percents.items():
        display = label_map.get(agent, agent)  # fall back to full name
        labeled_percents[display] = vals

    if plot_path:
        plot_clone_distribution(labeled_percents, save_path=plot_path)
    if latex_path:
        export_latex(labeled_percents, save_path=latex_path)


if __name__ == "__main__":
    main()
