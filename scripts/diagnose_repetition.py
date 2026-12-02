"""Inspect the recorded repetition cases; --gpu enables frozen teacher/student scoring."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from src.repetition_diagnostics import (
        STUDIES,
        default_repetition_paths,
        run_repetition_diagnostic,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, default="colab")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--sft-checkpoint", type=Path)
    parser.add_argument("--low-checkpoint", type=Path, help="Colab low-rate student.")
    parser.add_argument("--high-checkpoint", type=Path, help="Colab high-rate student.")
    parser.add_argument("--step8-checkpoint", type=Path, help="Amarel update-8 student.")
    parser.add_argument("--step12-checkpoint", type=Path, help="Amarel mixed update-12 student.")
    parser.add_argument(
        "--sources", type=Path, help="Local pinned student/teacher tokenizer files."
    )
    parser.add_argument("--gpu", action="store_true", help="Load frozen models on allocated GPUs.")
    args = parser.parse_args()
    report, checkpoints = default_repetition_paths(ROOT, study=args.study)
    overrides = {"sft03": args.sft_checkpoint}
    if args.step12_checkpoint and args.study != "amarel-mixed":
        parser.error("--step12-checkpoint requires --study amarel-mixed.")
    if args.study != "colab":
        if args.low_checkpoint or args.high_checkpoint:
            parser.error("Use --step8-checkpoint for the Amarel study.")
        if args.study == "amarel-mixed":
            overrides.update(mixed_step8=args.step8_checkpoint, mixed_step12=args.step12_checkpoint)
        else:
            overrides["temperature1_step8"] = args.step8_checkpoint
        if not args.gpu:
            # A local input check can use the report when model files live on Amarel.
            checkpoints = {name: path for name, path in checkpoints.items() if path.exists()}
    else:
        if args.step8_checkpoint:
            parser.error("--step8-checkpoint requires an Amarel study.")
        overrides.update(
            {"pilot_1e-6_step14": args.low_checkpoint, "pilot_5e-6_step9": args.high_checkpoint}
        )
    checkpoints.update({name: path for name, path in overrides.items() if path is not None})

    result = run_repetition_diagnostic(
        ROOT,
        args.report or report,
        checkpoints,
        study=args.study,
        gpu=args.gpu,
        sources=args.sources,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
