"""Draw the README from compact, checked-in records. No model or run directory needed."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from textwrap import wrap

from scripts.svgkit import render, width

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "notebooks/assets/04_on_policy_distillation"


def load(name):
    return json.loads((RECORDS / f"recorded_{name}.json").read_text())


DATA = load("readme")
CHECKPOINT = load("december_checkpoint")
MIXED = load("mixed_prefix")["validation"]
FOLLOW = load("december_follow_up")
VALIDATION = DATA["validation"]
START = VALIDATION["supervised"]
END = VALIDATION["update_12"]
NEW = {k for k in START if START[k] != "limit" and END[k] == "limit"}
SCORES = DATA["probe"]["by_prefix_length"]
DECODE = DATA["decoding"]
STAGES = {
    "original": "Original",
    "supervised": "Supervised",
    "update_4": "Update 4",
    "update_8": "Update 8",
    "update_12": "Update 12",
    "teacher": "Teacher",
}


def check(condition, label):
    if not condition:
        raise ValueError(f"Unexpected README data for {label}")


def totals(stage):
    counts = Counter(VALIDATION[stage].values())
    return counts["right"], counts["limit"]


def recipes():
    for row in CHECKPOINT["colab_learning_rate_pilots"]:
        yield (
            f"Colab {row['learning_rate']:.0e}".replace("e-0", "e-"),
            row["strict_matches"],
            row["capped"],
        )
    for stage, label in (
        ("temperature", "Temperature 1"),
        ("update_12", "Mixed prefixes"),
        ("fixed", "Fixed answers"),
        ("sampled", "Student answers"),
    ):
        yield label, *totals(stage)
    for label, pilot in zip(
        (
            "Unpaired",
            "Paired",
            "Stronger penalty",
            "Smaller step",
            "4 corrections",
            "8 corrections",
        ),
        CHECKPOINT["stable_opd_pilots"],
        strict=True,
    ):
        row = pilot["validation"][-1]
        yield label, row["strict_matches"], row["capped"]
    for label, key in (
        ("GSM8K only", "gsm8k_only"),
        ("75/25 blend", "worked_ce_and_teacher_kl"),
        ("Filtered targets", "checked_teacher_solutions"),
    ):
        row = FOLLOW["matched_supervised_controls"][key]
        yield label, row["strict_matches"], row["token_limit_stops"]


def verify():
    check(
        CHECKPOINT["model_profile"]
        == {"student": "Qwen/Qwen3.5-0.8B-Base", "teacher": "Qwen/Qwen3.8-27B"},
        "model sizes",
    )
    check(
        len(START) == MIXED["questions"] == FOLLOW["validation_questions"] == 64, "question count"
    )
    for stage, values in VALIDATION.items():
        check(
            values.keys() == START.keys() and set(values.values()) <= {"right", "wrong", "limit"},
            stage,
        )
    check(
        [totals(stage) for stage in STAGES]
        == [(9, 0), (17, 8), (18, 8), (14, 11), (18, 21), (55, 6)],
        "six checkpoints",
    )
    check(
        [totals(stage) for stage in list(STAGES)[1:5]]
        == [(r["strict_matches"], r["token_limit_stops"]) for r in MIXED["checkpoints"]],
        "mixed pilot",
    )
    check(
        Counter(zip(START.values(), (END[k] for k in START)))
        == {
            ("right", "right"): 16,
            ("wrong", "right"): 1,
            ("limit", "right"): 1,
            ("right", "wrong"): 1,
            ("wrong", "wrong"): 24,
            ("wrong", "limit"): 14,
            ("limit", "limit"): 7,
        },
        "paired outcomes",
    )
    check(
        sum(VALIDATION["teacher"][k] == "right" for k in NEW) == 12,
        "teacher on newly capped questions",
    )
    check(
        DATA["formatted_counts"]
        == dict(
            original=50,
            supervised=56,
            update_4=56,
            update_8=53,
            update_12=43,
            teacher=58,
            temperature=52,
            fixed=48,
            sampled=45,
            **{"colab_1e-06": 43, "colab_5e-06": 22},
        ),
        "answer format",
    )
    new_cutoffs = [
        sum(START[k] != "limit" and VALIDATION[stage][k] == "limit" for k in START)
        for stage in ("colab_1e-06", "colab_5e-06", "temperature", "update_12", "fixed", "sampled")
    ]
    new_cutoffs += [p["validation"][-1]["newly_capped"] for p in CHECKPOINT["stable_opd_pilots"]]
    new_cutoffs += [
        len(row["newly_capped_example_ids"])
        for row in FOLLOW["matched_supervised_controls"].values()
    ]
    check(
        new_cutoffs == [14, 34, 6, 14, 11, 12, 4, 3, 3, 2, 3, 5, 1, 4, 5],
        "every recipe cut off an answer that used to finish",
    )
    case = DATA["watermelon"]
    check(
        case["example_id"] in NEW
        and case["expected"] == "10"
        and case["ending"][-1] == "#### 6"
        and case["occurrences"] == 17
        and case["lengths"] == [104, 512]
        and case["repeated"].startswith(case["last_fragment"]),
        "watermelons",
    )
    check(
        [(n, c) for _, n, c in recipes()]
        == [
            (18, 21),
            (10, 42),
            (15, 12),
            (18, 21),
            (15, 16),
            (17, 19),
            (17, 10),
            (18, 8),
            (17, 9),
            (17, 9),
            (17, 9),
            (17, 10),
            (19, 7),
            (19, 8),
            (15, 8),
        ],
        "recipe endpoints",
    )
    check(
        SCORES["14"]["token"] == " goes"
        and SCORES["14"]["preferred"] == " does"
        and round(100 * SCORES["14"]["student"]) == 25
        and round(100 * SCORES["14"]["teacher"], 2) == 0.01
        and round(100 * SCORES["14"]["probability"], 1) == 99.7,
        "next-token example",
    )
    controls = FOLLOW["matched_supervised_controls"]
    check(
        [
            len(controls[k]["newly_capped_example_ids"])
            for k in ("gsm8k_only", "worked_ce_and_teacher_kl", "checked_teacher_solutions")
        ]
        == [1, 4, 5],
        "new cutoffs",
    )
    decoding = FOLLOW["frozen_decoding"]
    check(NEW == set(decoding["validation_groups"]["nov28_newly_capped"]), "decoding sample")
    counts = decoding["counts"]["nov28_newly_capped"]["mixed_step12"]
    for mode, target in (("greedy", (10, 0, 0)), ("top_p", (0, 33, 2))):
        modes = (
            ["greedy"] if mode == "greedy" else [str(seed) for seed in decoding["sampling_seeds"]]
        )
        check(all(DECODE[m].keys() == NEW for m in modes), mode)
        if mode == "top_p":
            for seed in modes:
                c = Counter(DECODE[seed].values())
                recorded = counts[mode]["by_seed"][seed]
                check(
                    c["right"] == recorded["strict_correct"]
                    and c["limit"] == recorded["hit_token_limit"],
                    seed,
                )
        c = Counter(v for m in modes for v in DECODE[m].values())
        fields = ("repeats_phrase_three_times", "ended_with_eos", "strict_correct")
        check(
            (c["repeat"], c["right"] + c["wrong"], c["right"])
            == target
            == tuple(counts[mode][k] for k in fields)
            and c["repeat"] + c["limit"] == counts[mode]["hit_token_limit"],
            mode,
        )


def heading(f, subtitle):
    f.text(3, 33, f.title, 32, weight="bold", track=-0.5)
    f.text(4, 65, subtitle, 19, "muted")


def cover(f):
    f.text(1, 100, "On-Policy", 76, weight="bold", track=-2)
    f.text(1, 177, "Distillation", 76, weight="bold", track=-2)
    f.text(4, 225, "Only the student learns from the scores.", 20)
    f.text(4, 256, "One dot is about 10 million parameters.", 19, "muted")
    # Equal density on both golden-angle spirals makes disk area proportional to model size.
    # The text-only models have 752,393,024 and 26,895,998,464 parameters, from their pinned configs.
    for x, count, color in ((469, 75, "blue"), (818, 2690, "teal")):
        dots = []
        for i in range(count):
            radius = 2.54 * math.sqrt(i + 0.5)
            angle = math.pi * (3 - math.sqrt(5)) * i
            dots.append(
                f"M{x + radius * math.cos(angle):.1f} {141 + radius * math.sin(angle):.1f}h0"
            )
        f.path("".join(dots), color, 2.55)
    for path, tip, color in (
        ("M491 121 Q569 44 677 97", "M668 85L680 99L662 100", "blue"),
        ("M678 185 Q579 241 495 163", "M499 178L492 160L511 165", "teal"),
    ):
        f.path(path, "faint", 1.7)
        f.path(path, color, 4.6, attrs='class="flow" stroke-dasharray="1 15"')
        f.path(tip, color, 2.6)
    for x, y, label in (
        (575, 54, "Writes an answer"),
        (595, 246, "Scores next tokens"),
        (457, 204, "0.8B student"),
        (818, 300, "27B teacher"),
    ):
        f.text(x, y, label, 20, weight="bold", anchor="middle")
    f.css(".flow{animation:send 4s linear 2}@keyframes send{to{stroke-dashoffset:-64}}")


def mark(f, x, y, state):
    if state == "right":
        f.circle(x, y, 4.1, "blue")
    elif state == "limit":
        f.path(f"M{x - 2.8} {y - 5.5}l5.6 11m0 -11l-5.6 11", "orange", 2.65)
    else:
        f.path(f"M{x - 2.6} {y}h5.2", "muted", 2.1)


def questions(f):
    heading(
        f,
        "Each column follows one of 64 questions. The shaded answers used to finish with a wrong number.",
    )
    for x, state, label in (
        (12, "right", "Right"),
        (145, "wrong", "Wrong, finished"),
        (365, "limit", "Hit the limit"),
    ):
        mark(f, x, 105, state)
        f.text(x + 16, 111, label, 18, weight="bold")
    for x, label in ((831, "Right"), (917, "Cut off")):
        f.text(x, 111, label, 18, "muted", anchor="middle")
    order = sorted(
        START,
        key=lambda k: (
            k in NEW,
            END[k] != "right",
            START[k] != "right",
            END[k] == "limit",
            VALIDATION["teacher"][k] != "right",
            k,
        ),
    )
    f.rect(646, 169, 138, 171, "orange_soft", 5)
    f.path("M646 180v-9h138v9M646 328v9h138v-9", "orange", 2)
    for (stage, label), y in zip(STAGES.items(), (149, 191, 233, 275, 317, 379), strict=True):
        emph = stage in ("supervised", "update_12")
        f.text(4, y + 7, label, 20, weight="bold" if emph else "regular")
        for i, key in enumerate(order):
            mark(f, 150 + 10 * i, y, VALIDATION[stage][key])
        for x, n in zip((831, 917), totals(stage), strict=True):
            f.text(
                x,
                y + 9,
                str(n),
                29 if emph else 24,
                weight="bold" if emph else "regular",
                anchor="middle",
            )
    f.path("M4 351H954", "faint")
    f.path("M646 405v8h138v-8M715 413v12", "orange", 2)
    f.text(715, 451, "The teacher got 12 of these 14 right.", 20, weight="bold", anchor="middle")
    f.text(4, 450, "Update 12 kept 16 right answers, gained 2 and lost 1.", 19, "muted")


def watermelon(f):
    case = DATA["watermelon"]
    heading(f, "Excerpts from two answers to the same question. The right answer was 10.")
    f.path("M470 95V380", "faint")
    for x, label in ((4, "Supervised"), (500, "Update 12")):
        f.text(x, 118, label, 24, weight="bold")
    for i, line in enumerate(wrap(case["ending"][0], 35)):
        f.text(4, 168 + i * 28, line, 20, weight="mono")
    f.text(4, 252, case["ending"][-1], 32, weight="monobold")
    f.path("M4 266h114", "orange", 3)
    f.text(4, 319, "Right format, wrong number.", 20, "muted")
    for i, line in enumerate(wrap(case["repeated"], 39)):
        f.text(500, 168 + i * 28, line, 19, weight="mono")
    for i in range(case["occurrences"]):
        f.rect(501 + i * 25, 230, 18, 28, "orange", 3)
    f.rect(
        926,
        230,
        18,
        28,
        "none",
        3,
        f'stroke="{f.c["orange"]}" stroke-width="2" stroke-dasharray="4 5"',
    )
    f.text(500, 291, f"{case['occurrences']} full copies, then part of an 18th.", 20, weight="bold")
    f.text(500, 324, "… " + case["last_fragment"].split("sold ")[1], 18, "muted", "mono")
    for x, n, label in (
        (4, case["lengths"][0], "tokens, then it stopped"),
        (500, case["lengths"][1], "tokens, cut off"),
    ):
        f.text(x, 386, str(n), 40, weight="bold")
        f.text(x + 82, 385, label, 22)


def percent(p):
    if p > 0.999:
        return ">99.9%"
    return f"{p:.2%}" if p < 0.01 else f"{p:.1%}" if p >= 0.995 else f"{p:.0%}"


def real_step(f):
    heading(
        f,
        "An update-8 student wrote this excerpt. Two frozen models scored it. Bars run from 0% to 100%.",
    )
    for y, label in (
        (117, "Student score"),
        (200, "Token written"),
        (286, "Teacher score"),
        (342, "Top choice"),
    ):
        f.text(4, y, label, 18, weight="bold")
    for j, i in enumerate(range(8, 16)):
        row = SCORES[str(i)]
        x = 198 + 100 * j
        if i == 14:
            f.rect(x - 41, 87, 82, 302, "orange_soft", 6)
        for key, y, direction, color in (("student", 178, -1, "blue"), ("teacher", 217, 1, "teal")):
            p = row[key]
            h = 47 * p
            f.rect(x - 22, y - 47 if direction < 0 else y, 44, 47, "track", 2)
            f.rect(x - 22, y - h if direction < 0 else y, 44, h, color, 1)
            f.text(x, 117 if direction < 0 else 286, percent(p), 19, weight="mono", anchor="middle")
        f.text(x, 204, row["token"].strip(), 21, weight="monobold", anchor="middle")
        if row["preferred"] != row["token"]:
            f.text(
                x,
                342,
                row["preferred"].strip() or "[space]",
                19,
                weight="monobold",
                anchor="middle",
            )
            f.text(x, 369, percent(row["probability"]), 17, "muted", "mono", "middle")
        else:
            f.text(x, 342, "same", 17, "muted", anchor="middle")
    f.text(4, 368, "of the teacher", 17, "muted")
    f.text(4, 141, "supervised", 17, "muted")
    f.text(
        4,
        428,
        "After “and she”, the supervised student gave “goes” 25%. The teacher gave it 0.01%.",
        22,
        weight="bold",
    )


def sampling(f):
    heading(
        f,
        "Each column follows one of 14 questions. Each mark is one answer from the update-12 student.",
    )
    order = sorted(
        NEW, key=lambda k: (DECODE["greedy"][k] != "repeat", DECODE["123"][k] != "right", k)
    )

    def cell(x, y, state):
        if state in ("repeat", "limit"):
            f.rect(x - 14, y - 14, 28, 28, "orange" if state == "repeat" else "orange_soft", 4)
            if state == "repeat":
                for radius in (4, 9):
                    f.circle(x, y, radius, "none", f'stroke="{f.c["surface"]}" stroke-width="1.8"')
            else:
                f.path(f"M{x - 6} {y - 6}l12 12m0 -12l-12 12", "orange", 2.8)
        elif state == "right":
            f.circle(x, y, 14, "blue")
            f.path(f"M{x - 7} {y}l5 5 10 -11", "surface", 3)
        else:
            f.circle(x, y, 13, "track")
            f.circle(x, y, 3, "muted")

    for x, state, label in (
        (19, "repeat", "Cut off, same text 3+ times"),
        (310, "limit", "Other cutoff"),
        (485, "wrong", "Finished, wrong"),
        (705, "right", "Finished, right"),
    ):
        cell(x, 108, state)
        f.text(x + 24, 114, label, 18)
    for x, label in ((795, "Finished"), (912, "Right")):
        f.text(x, 165, label, 18, "muted", anchor="middle")
    f.text(4, 165, "Method and seed", 17, "muted")
    f.path("M152 168v-6h122m125 0h132v6", "faint", 1.5)
    f.text(337, 168, "10 loops", 19, weight="bold", anchor="middle")
    for mode, y in (("greedy", 197), ("42", 261), ("123", 308), ("2026", 355)):
        label = "Greedy" if mode == "greedy" else f"Top-p  ·  {mode}"
        f.text(4, y + 6, label, 19, weight="bold" if mode == "greedy" else "regular")
        for i, key in enumerate(order):
            cell(166 + i * 39, y, DECODE[mode][key])
        c = Counter(DECODE[mode].values())
        for x, n in ((795, c["right"] + c["wrong"]), (912, c["right"])):
            f.text(x, y + 7, str(n), 22, weight="mono", anchor="middle")
    f.path("M4 229H952M4 387H952", "faint")
    f.text(4, 429, "Top-p across all three seeds", 22, weight="bold")
    for x, n in ((795, 33), (912, 2)):
        f.text(x, 431, f"{n}/42", 32, weight="bold", anchor="middle")


def every_recipe(f):
    heading(
        f,
        "15 recipes from one start, 64 questions. Each one cut off an answer that used to finish. Rings are ties.",
    )

    # The furthest trial is separated by an explicit break in the horizontal axis.
    def x(c):
        return 931 if c == 42 else 188 + 40 * (c - 6)

    def y(n):
        return 148 + 42 * (19 - n)

    f.text(4, 106, "Strict matches", 19, weight="bold")
    f.text(954, 106, "Teacher (off scale)    55 right, 6 cut off", 18, "muted", anchor="end")
    for n in (19, 18, 17, 15, 10):
        f.text(175, y(n) + 6, str(n), 17, "muted", "mono", "end")
        f.path(f"M188 {y(n)}H824M848 {y(n)}H945", "faint" if n == 17 else "track")
    groups = defaultdict(list)
    for label, n, c in recipes():
        groups[n, c].append(label)
        if c != 8:
            f.path(f"M{x(c)} {y(n)}V544", "track", 1.25)
    for n, c in ((19, 7), (18, 8), (17, 8), (15, 8)):
        f.path(f"M188 {y(n)}H{x(c) - 12}", "muted", 1.4)
    f.path("M268 121V544", "faint", 1.5, attrs='stroke-dasharray="4 4"')
    for c in (6, 7, 8, 9, 10, 12, 16, 19, 21, 42):
        f.text(x(c), 573, str(c), 17, "muted", "mono", "middle")
        f.path(f"M{x(c)} 544v6", "muted")
    f.path("M188 544H824m24 0H945M829 550l6 -12m2 12l6 -12", "muted")
    f.text(560, 604, "Answers cut off at the token limit", 21, weight="bold", anchor="middle")
    for (n, c), labels in groups.items():
        px, py = x(c), y(n)
        f.circle(px, py, 7, "orange")
        if len(labels) > 1:
            f.circle(px, py, 3, "surface")
        tx, ty, anchor = {
            (19, 7): (145, 154, "end"),
            (19, 8): (290, 154, "start"),
            (18, 8): (145, 196, "end"),
            (17, 9): (323, 366, "start"),
            (17, 10): (379, 214, "start"),
            (15, 8): (145, 322, "end"),
            (15, 12): (445, 322, "start"),
            (15, 16): (605, 322, "start"),
            (17, 19): (724, 260, "start"),
            (18, 21): (813, 180, "start"),
            (10, 42): (918, 515, "end"),
        }[n, c]
        if (n, c) == (17, 9):
            f.path("M308 244v171m0 -56h7m-7 23h7m-7 23h7", "muted", 1.25)
        if (n, c) == (17, 10):
            f.path("M356 225l14 -15", "muted", 1.25)
        for j, label in enumerate(labels):
            w = width(label, 17, "bold")
            f.rect(tx - (w if anchor == "end" else 0) - 2, ty + 23 * j - 15, w + 4, 20, "surface")
            f.text(tx, ty + 23 * j, label, 17, weight="bold", anchor=anchor)
    f.path("M268 222l10 10 -10 10 -10 -10Z", "blue", 1, "blue")
    f.text(145, 238, "Supervised", 19, weight="bold", anchor="end")
    f.path("M620 458l-58 -54m0 17v-17h17", "blue", 3)
    f.text(644, 431, "More right,", 22, weight="bold")
    f.text(644, 459, "fewer cut off", 22, weight="bold")


def render_all():
    verify()
    for name, height, title, draw in (
        ("cover", 311, "On-Policy Distillation", cover),
        ("sixty-four-questions", 466, "The 14 new cutoffs all came from wrong answers", questions),
        ("never-ending", 403, "Both answers were wrong. Only one stopped.", watermelon),
        ("one-real-step", 447, "The student wrote “goes”. The teacher expected “does”.", real_step),
        (
            "sampling-breaks-the-loop",
            451,
            "Sampling finished 33 of 42 answers. Only 2 were right.",
            sampling,
        ),
        ("every-recipe", 620, "No recipe passed all the checks", every_recipe),
    ):
        render(ROOT / "assets", name, 960, height, title, draw)
