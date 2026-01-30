#!/usr/bin/env python3
"""
Generate a LaTeX longtable (ACM one-column format) EXACTLY in the provided style,
automatically inserting rows from JSON data.
- "Res." column displays True/False directly from JSON.
"""

import json
import sys
import yaml
from typing import List, Dict, Any


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_json_file(filepath: str) -> List[Dict[str, Any]]:
    """Load JSON file contents."""
    with open(filepath, "r") as f:
        data = json.load(f)
        return data if isinstance(data, list) else [data]


def escape_latex(text: str) -> str:
    """Escape LaTeX special characters safely."""
    if not isinstance(text, str):
        text = str(text)
    replacements = {
        "\\": "\\textbackslash ",
        "&": "\\&",
        "%": "\\%",
        "$": "\\$",
        "#": "\\#",
        "_": "\\_",
        "{": "\\{",
        "}": "\\}",
        "~": "\\textasciitilde ",
        "^": "\\textasciicircum ",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text


def merge_json_data(json_files: List[str]) -> List[Dict[str, Any]]:
    """Load and merge all JSON entries into one list."""
    all_data = []
    for filepath in json_files:
        data = load_json_file(filepath)
        all_data.extend(data)
    return all_data


def generate_latex_table(json_data: List[Dict[str, Any]], output_path: str) -> None:
    """Generate LaTeX table exactly matching the requested format."""

    resolved_count = 0
    total_count = len(json_data)

    # Header and preamble
    latex_lines = [
        "% Required packages:",
        "% \\usepackage{longtable}",
        "% \\usepackage{booktabs}",
        "% \\usepackage[table]{xcolor}",
        "",
        "\\setlength{\\LTpre}{0pt}",
        "\\setlength{\\LTpost}{0pt}",
        "\\rowcolors{2}{gray!10}{white}",
        "\\scriptsize",
        "\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{0.20\\linewidth}",
        "                      >{\\raggedright\\arraybackslash}p{0.14\\linewidth}",
        "                      >{\\raggedright\\arraybackslash}p{0.54\\linewidth}",
        "                      c@{}}",
        "\\caption{Annotation Results} \\label{tab:annotations}\\\\",
        "\\toprule",
        "\\textbf{Agent ID} & \\textbf{Instance ID} & \\textbf{Patch Difference} & \\textbf{Res.} \\\\",
        "\\midrule",
        "\\endfirsthead",
        "",
        "\\multicolumn{4}{c}{\\tablename\\ \\thetable\\ -- \\textit{Continued from previous page}} \\\\",
        "\\toprule",
        "\\textbf{Agent ID} & \\textbf{Instance ID} & \\textbf{Patch Difference} & \\textbf{Res.} \\\\",
        "\\midrule",
        "\\endhead",
        "",
        "\\midrule",
        "\\multicolumn{4}{r}{\\textit{Continued on next page}} \\\\",
        "\\endfoot",
        "",
        "\\bottomrule",
        "\\endlastfoot",
        ""
    ]

    # Add rows
    for entry in json_data:
        agent_id = escape_latex(entry.get("agent_id", ""))
        instance_id = escape_latex(entry.get("instance_id", ""))
        patch_diff = escape_latex(entry.get("patch_difference", ""))
        resolved = entry.get("resolved", "")

        # Normalize resolved field to True/False text
        if isinstance(resolved, bool):
            resolved = "True" if resolved else "False"
        else:
            val = str(resolved).lower()
            if val in ["true", "yes", "1", "resolved"]:
                resolved = "True"
            elif val in ["false", "no", "0", "unresolved"]:
                resolved = "False"
            else:
                resolved = ""

        if resolved == "True":
            resolved_count += 1

        # Create one table row
        row = f"{agent_id} & {instance_id} & {patch_diff} & {resolved} \\\\"
        latex_lines.append(row)
        latex_lines.append("")  # extra newline for clarity

    # Close table
    latex_lines.append("\\end{longtable}")
    latex_lines.append("")
    latex_lines.append(f"% Resolved: {resolved_count}/{total_count}")

    # Write to file
    with open(output_path, "w") as f:
        f.write("\n".join(latex_lines))

    print(f"LaTeX table written to: {output_path}")
    print(f"Total entries: {total_count}, Resolved: {resolved_count}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python convert_annotations_to_appendix_tex.py <config.yml>")
        sys.exit(1)

    config_path = sys.argv[1]

    try:
        config = load_config(config_path)
        json_files = config.get("json_files", [])
        output_path = config.get("output", "appendix_table.tex")

        if not json_files:
            print("Error: No JSON files specified in config.yml")
            sys.exit(1)

        json_data = merge_json_data(json_files)
        generate_latex_table(json_data, output_path)

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
