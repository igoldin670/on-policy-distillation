"""Render the README figures from recorded evidence and the Notebook 03 diagrams."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def box(ax, x, y, w, h, title, detail, color):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012",
            facecolor="#F8FAFC",
            edgecolor=color,
            linewidth=1.5,
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.7,
        title,
        ha="center",
        va="center",
        weight="bold",
        color=color,
        fontsize=12,
    )
    ax.text(
        x + w / 2,
        y + h * 0.28,
        detail,
        ha="center",
        va="center",
        fontsize=10,
        color="#334155",
    )


def draw_readme_comparison(row_labels, columns):
    """Use identically scaled tracks for two directly labeled sets of proportions."""
    fig, ax = plt.subplots(figsize=(8.8, 2.35))
    fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.axhline(0.74, xmin=0.05, xmax=0.95, color="#D0D1D3", lw=1)

    rows = (0.59, 0.37, 0.15)
    for y, label in zip(rows, row_labels, strict=True):
        ax.text(0.05, y, label, va="center", fontsize=20, color="#242729")

    track_width = 0.17
    for x, (label, color, counts) in zip((0.34, 0.67), columns, strict=True):
        ax.text(x, 0.82, label, fontsize=18, weight="medium", color="#242729")
        for y, (count, total) in zip(rows, counts, strict=True):
            if not 0 <= count <= total or total < 1:
                raise ValueError(f"Invalid chart count for {label}: {count}/{total}")
            ax.barh(y, track_width, height=0.075, left=x, color="#E9EAEC", linewidth=0)
            ax.barh(y, track_width * count / total, height=0.075, left=x, color=color, linewidth=0)
            ax.text(
                x + track_width + 0.018,
                y,
                f"{count}/{total}",
                va="center",
                fontsize=20,
                weight="medium",
                color="#242729",
            )
    return fig


def draw_readme_overview(questions, strict_matches, token_limit_stops):
    """Summarize one on-policy update and the measured validation tradeoff."""
    fig, ax = plt.subplots(figsize=(8.8, 3.65))
    fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ink, secondary, rule = "#242729", "#44494F", "#C6C9CD"

    ax.text(0.05, 0.925, "One on-policy update", fontsize=19, color=secondary)
    ax.axhline(0.885, xmin=0.05, xmax=0.95, color=rule, lw=1)
    for x, title, detail in (
        (0.05, "Sample", "Student writes\na fresh answer"),
        (0.38, "Score", "Frozen teacher scores\nnext-token choices"),
        (0.71, "Update", "Student learns\nfrom those scores"),
    ):
        ax.text(x, 0.765, title, fontsize=26, weight="bold", color=ink)
        ax.text(x, 0.722, detail, va="top", fontsize=18, linespacing=1.22, color=secondary)
    for start in (0.26, 0.59):
        ax.annotate(
            "",
            xy=(start + 0.07, 0.785),
            xytext=(start, 0.785),
            arrowprops={"arrowstyle": "->", "color": secondary, "lw": 1.4},
        )

    ax.plot([0.82, 0.82, 0.16], [0.535, 0.482, 0.482], color=rule, lw=1.2)
    ax.annotate(
        "",
        xy=(0.16, 0.537),
        xytext=(0.16, 0.482),
        arrowprops={"arrowstyle": "->", "color": "#777C84", "lw": 1.2},
    )
    ax.text(
        0.49,
        0.423,
        "Sample again from the updated student",
        ha="center",
        fontsize=16,
        color=secondary,
    )

    ax.axhline(0.378, xmin=0.05, xmax=0.95, color=rule, lw=1)
    ax.text(0.05, 0.302, f"Same {questions} validation questions", fontsize=18, color=secondary)
    for x, (before, after), label in (
        (0.05, strict_matches, "Correct after supervised training"),
        (0.54, token_limit_stops, "Hit the token limit at update 12"),
    ):
        ax.text(x, 0.147, f"{before} → {after}", fontsize=34, weight="bold", color=ink)
        ax.text(x, 0.073, label, fontsize=18, color=secondary)
    return fig


def render_readme_assets():
    from src.baseline_plots import STYLE, _save

    records = ROOT / "notebooks/assets/04_on_policy_distillation"
    supervised = json.loads((records / "recorded_december_checkpoint.json").read_text())[
        "supervised"
    ]
    mixed = json.loads((records / "recorded_mixed_prefix.json").read_text())["validation"]
    follow_up = json.loads((records / "recorded_december_follow_up.json").read_text())
    update_12 = next(row for row in mixed["checkpoints"] if row["update"] == 12)
    stages = (supervised["before"], supervised["after"], update_12)
    questions = mixed["questions"]
    if any(row["questions"] != questions for row in stages[:2]):
        raise ValueError("The validation chart needs a shared question count.")
    decoding = follow_up["frozen_decoding"]["counts"]["nov28_newly_capped"]["mixed_step12"]
    metrics = ("repeats_phrase_three_times", "ended_with_eos", "strict_correct")
    assets = ROOT / "assets"

    with plt.rc_context(
        {**STYLE, "font.family": ["Liberation Sans", "DejaVu Sans"], "svg.hashsalt": "opd-readme"}
    ):
        overview = draw_readme_overview(
            questions,
            (supervised["before"]["strict_matches"], supervised["after"]["strict_matches"]),
            (supervised["after"]["capped"], update_12["token_limit_stops"]),
        )
        _save(overview, assets, "research_overview")
        validation = draw_readme_comparison(
            ("Original student", "Supervised", "Update 12"),
            (
                (
                    "Strict matches",
                    "#303338",
                    [(row["strict_matches"], questions) for row in stages],
                ),
                (
                    "Token-limit stops",
                    "#777C84",
                    [
                        (row.get("capped", row.get("token_limit_stops")), questions)
                        for row in stages
                    ],
                ),
            ),
        )
        _save(validation, assets, "validation_outcomes")
        decoder = draw_readme_comparison(
            ("Repeated ≥3×", "Finished", "Strict match"),
            [
                (
                    label,
                    color,
                    [(decoding[mode][key], decoding[mode]["generations"]) for key in metrics],
                )
                for mode, label, color in (
                    ("greedy", "Greedy", "#303338"),
                    ("top_p", "Top-p", "#777C84"),
                )
            ],
        )
        _save(decoder, assets, "decoding_outcomes")


def render_assets():
    from src.baseline_plots import STYLE, _save

    assets = ROOT / "notebooks/assets/03_sft_cold_start"
    with plt.rc_context({**STYLE, "svg.fonttype": "path", "svg.hashsalt": "opd03"}):
        fig, ax = plt.subplots(figsize=(12, 3.3))
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ax.text(
            0.02,
            0.88,
            "AN EXPERIMENT YOU CAN FOLLOW",
            fontsize=11,
            color="#2563EB",
            weight="bold",
        )
        ax.text(
            0.02,
            0.64,
            "On-Policy Distillation",
            fontsize=34,
            color="#14253D",
            weight="bold",
        )
        ax.text(
            0.02,
            0.42,
            "Read the tensors. Check the math. Measure the result.",
            fontsize=16,
            color="#475569",
        )
        for x, label in zip(
            [0.02, 0.27, 0.52, 0.77],
            [
                "01 / Mechanics",
                "02 / Baseline",
                "03 / Supervised start",
                "04 / Distillation",
            ],
        ):
            ax.plot(
                [x, x + 0.2],
                [0.22, 0.22],
                color="#2563EB" if x < 0.7 else "#CBD5E1",
                lw=3,
            )
            ax.text(x, 0.09, label, fontsize=11, color="#14253D")
        _save(fig, ROOT / "assets", "project_banner")

        fig, ax = plt.subplots(figsize=(12, 3.5))
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ax.text(
            0.01,
            0.94,
            "A supervised start before on-policy feedback",
            fontsize=20,
            weight="bold",
        )
        for x, title, detail, color in [
            (
                0.02,
                "Worked solutions",
                "GSM8K train split\nQuestion + reference answer",
                "#0F766E",
            ),
            (
                0.36,
                "Student learns",
                "Predict response tokens\nUpdate student weights",
                "#2563EB",
            ),
            (
                0.70,
                "Check and save",
                "Separate validation questions\nReusable final checkpoint",
                "#7C3AED",
            ),
        ]:
            box(ax, x, 0.29, 0.27, 0.42, title, detail, color)
        for x in [0.30, 0.64]:
            ax.annotate(
                "",
                xy=(x + 0.045, 0.5),
                xytext=(x, 0.5),
                arrowprops={"arrowstyle": "-|>", "lw": 2, "color": "#64748B"},
            )
        ax.text(
            0.5,
            0.08,
            "Notebook 03: reference-solution SFT. No teacher model is loaded.",
            ha="center",
            fontsize=12,
            color="#475569",
        )
        _save(fig, assets, "sft_workflow")

        fig, ax = plt.subplots(figsize=(12, 4.6))
        ax.set(xlim=(-1.7, 6.2), ylim=(-0.7, 3.1))
        ax.axis("off")
        ax.text(
            -1.6,
            2.8,
            "Train on the response, not the question or padding",
            fontsize=20,
            weight="bold",
        )
        rows = [
            (
                "Token role",
                ["Prompt 1", "Prompt 2", "Response 1", "Response 2", "EOS", "PAD"],
            ),
            ("Attention mask", ["1", "1", "1", "1", "1", "0"]),
            (
                "Training label",
                ["-100", "-100", "token ID", "token ID", "EOS ID", "-100"],
            ),
        ]
        for y, (label, values) in zip([2.0, 1.25, 0.5], rows):
            ax.text(-1.6, y, label, fontsize=11, weight="bold", va="center")
            for x, value in enumerate(values):
                response = 2 <= x <= 4
                ax.add_patch(
                    FancyBboxPatch(
                        (x - 0.42, y - 0.27),
                        0.84,
                        0.54,
                        boxstyle="round,pad=.02",
                        facecolor="#DBEAFE" if response else "#F1F5F9",
                        edgecolor="#93C5FD" if response else "#CBD5E1",
                    )
                )
                ax.text(x, y, value, ha="center", va="center", fontsize=10, color="#14253D")
        ax.text(
            -1.6,
            -0.22,
            "Prediction: logits after Prompt 2 score Response 1. The shift happens exactly once.",
            fontsize=11,
            color="#2563EB",
        )
        ax.text(
            -1.6,
            -0.55,
            "EOS is a real target. PAD is ignored by position, even when PAD and EOS share an ID.",
            fontsize=11,
            color="#475569",
        )
        _save(fig, assets, "response_mask")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme-only", action="store_true", help="Skip the Notebook 03 figures.")
    args = parser.parse_args()
    render_readme_assets()
    if not args.readme_only:
        render_assets()
