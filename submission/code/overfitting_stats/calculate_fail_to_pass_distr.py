import yaml
import pandas as pd
import sys
import ast


def latex_escape(s: str) -> str:
    replacements = {
        "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}", "\\": r"\textbackslash{}",
        "<": r"$<$", ">": r"$>$",
    }
    for old, new in replacements.items():
        s = s.replace(old, new)
    return s


def latex_group_label(g: str) -> str:
    if g == "≤1":
        return r"$\leq 1$ test case"
    if g == ">1":
        return r"$>1$ test cases"
    return latex_escape(g)


def determine_group(val):
    """Determine PASS_GROUP based on length of list in FAIL_TO_PASS column."""
    if isinstance(val, list):
        length = len(val)
    elif isinstance(val, str):
        try:
            parsed = ast.literal_eval(val)
            length = len(parsed) if isinstance(parsed, list) else 0
        except Exception:
            length = 0
    else:
        length = 0
    return "≤1" if length <= 1 else ">1"


def main(config_path: str):
    # Load config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    parquet_path = config["data"]["parquet_path"]
    category_col = config["data"].get("category_column", "CATEGORY")
    categories = config["data"]["categories"]
    tex_output_path = config["output"]["tex_path"]

    # Load parquet
    df = pd.read_parquet(parquet_path)
    print("Columns in parquet:", df.columns.tolist())

    if category_col not in df.columns:
        raise KeyError(
            f"Configured category_column '{category_col}' not in dataframe. "
            f"Available columns: {df.columns.tolist()}"
        )

    # Assign groups
    df["PASS_GROUP"] = df["FAIL_TO_PASS"].apply(determine_group)

    # Restrict to desired categories
    df = df[df[category_col].isin(categories)]

    # Group counts
    grouped = df.groupby(["PASS_GROUP", category_col]).size().reset_index(name="COUNT")

    # Normalize to proportions within each PASS_GROUP
    grouped["PROP"] = grouped.groupby("PASS_GROUP")["COUNT"].transform(
        lambda x: x / x.sum()
    )

    print("\nDistribution (proportions within each group):")
    print(grouped)

    # Escape categories for LaTeX axis labels
    latex_cats = [latex_escape(cat) for cat in categories]

    # Begin TikZ (smaller visuals, bigger text, legend at bottom)
    tikz_code = r"""
\begin{tikzpicture}
\begin{axis}[
    width=9cm,
    height=5.5cm,
    ylabel={\Large Proportion of Issues (\%)},
    symbolic x coords={""" + ",".join(latex_cats) + r"""},
    xtick=data,
    x tick label style={font=\large},
    ymin=0, ymax=1,
    ymajorgrids=true,
    yticklabel style={/pgf/number format=fixed,
                      /pgf/number format=percent,
                      font=\large},
    legend style={
        at={(0.5,-0.45)},
        anchor=north,
        legend columns=-1,
        font=\large
    },
    legend cell align={left},
    mark options={scale=0.9},
    every axis plot/.append style={thick}
]
"""

    # Stable group order
    preferred_order = ["≤1", ">1"]
    present_groups = [g for g in preferred_order if g in set(grouped["PASS_GROUP"])]
    present_groups += [g for g in grouped["PASS_GROUP"].unique() if g not in present_groups]

    # Add one \addplot per group
    for group in present_groups:
        props = []
        for cat in categories:
            sel = grouped.loc[
                (grouped["PASS_GROUP"] == group) & (grouped[category_col] == cat),
                "PROP"
            ]
            props.append(float(sel.iloc[0]) if not sel.empty else 0.0)

        coords = " ".join(
            f"({cat_label},{p:.4f})" for cat_label, p in zip(latex_cats, props)
        )
        tikz_code += r"\addplot coordinates {" + coords + "};\n"

    # Legend
    legend_labels = [latex_group_label(g) for g in present_groups]
    tikz_code += r"\legend{" + ",".join(legend_labels) + "}\n"

    # End TikZ
    tikz_code += r"""
\end{axis}
\end{tikzpicture}
"""

    # Save output
    with open(tex_output_path, "w") as f:
        f.write(tikz_code)

    print(f"\nTikZ line graph code saved to {tex_output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python calculate_fail_to_pass_distr.py <config.yml>")
        sys.exit(1)
    main(sys.argv[1])
