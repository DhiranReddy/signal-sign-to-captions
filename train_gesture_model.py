#!/usr/bin/env python3
"""Train or retrain the custom gesture MLP model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from src.custom_dataset import DatasetError
from src.dataset_quality import DatasetQualityError, analyze_dataset
from src.ml_gesture_model import train_and_save
from src.profile_paths import (
    DEFAULT_PROFILE,
    dataset_path_for_profile,
    model_path_for_profile,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train custom gesture model from JSONL landmarks dataset")
    parser.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        help="Profile name for personalized datasets/models (default: default)",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=None,
        help="Override dataset path (otherwise derived from --profile)",
    )
    parser.add_argument(
        "--extra-dataset",
        type=Path,
        nargs="*",
        default=[],
        help="Additional JSONL landmark files (e.g. digits/phrases exported from Signal) to merge before training",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Override model output path (otherwise derived from --profile)",
    )
    parser.add_argument(
        "--min-samples-per-label",
        type=int,
        default=20,
        help="Minimum samples per class to include in training",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Validation split ratio used for evaluation output",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for deterministic train/validation split",
    )
    parser.add_argument(
        "--augment-copies",
        type=int,
        default=3,
        help="Geometric variants (rotation, stretch, joint jitter) added per training hand; 0 disables",
    )
    parser.add_argument(
        "--reject-ratio",
        type=float,
        default=0.25,
        help="Synthetic NO_SIGN 'between signs' rows, as a share of training rows; 0 disables",
    )
    parser.add_argument(
        "--ensemble-size",
        type=int,
        default=3,
        help="Networks trained from different seeds and averaged (1 = a single network)",
    )
    parser.add_argument(
        "--backend",
        choices=["sklearn", "torch"],
        default="sklearn",
        help="Trainer: sklearn MLP (default) or a PyTorch BatchNorm/dropout MLP (needs torch)",
    )
    parser.add_argument(
        "--quality-check",
        action="store_true",
        help="Run dataset quality checks before training",
    )
    parser.add_argument(
        "--strict-quality",
        action="store_true",
        help="Fail training when quality issues are detected (implies --quality-check)",
    )
    parser.add_argument(
        "--show-report",
        action="store_true",
        help="Print per-label precision/recall report JSON",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = args.dataset_path or dataset_path_for_profile(args.profile)
    model_path = args.model_path or model_path_for_profile(args.profile)

    if args.strict_quality:
        args.quality_check = True

    if args.quality_check:
        try:
            quality = analyze_dataset(
                dataset_path,
                min_samples_per_label=args.min_samples_per_label,
            )
        except DatasetQualityError as exc:
            print(f"Dataset quality check failed: {exc}")
            sys.exit(1)

        issues = quality.get("issues", [])
        print(f"Quality check: labels={quality.get('label_count')} samples={quality.get('sample_count')}")
        if issues:
            print("Quality warnings:")
            for issue in issues:
                print(f"- {issue}")
            if args.strict_quality:
                print("Aborting due to --strict-quality.")
                sys.exit(1)
        else:
            print("Quality check passed: no issues detected.")

    try:
        path, metadata = train_and_save(
            model_path,
            dataset_path=dataset_path,
            extra_datasets=args.extra_dataset,
            min_samples_per_label=args.min_samples_per_label,
            test_size=args.test_size,
            random_state=args.random_state,
            augment_copies=args.augment_copies,
            reject_ratio=args.reject_ratio,
            ensemble_size=args.ensemble_size,
            backend=args.backend,
        )
    except DatasetError as exc:
        print(f"Training failed: {exc}")
        print(f"Expected dataset file: {dataset_path}")
        print("Run capture_gesture_dataset.py to record samples first.")
        sys.exit(1)

    print(f"Model saved to {path}")
    print(f"Dataset: {metadata.get('dataset_path')}")
    print(f"Samples: {metadata.get('sample_count')}")
    print(f"Labels: {len(metadata.get('label_counts', {}))}")
    print(
        "Training rows: "
        f"{metadata.get('train_samples', 0)} real"
        f" -> {metadata.get('train_rows_after_augmentation', 0)} after augmentation + NO_SIGN"
    )
    print()

    accuracy = metadata.get("test_accuracy", 0.0)
    print(f"Held-out accuracy : {accuracy:.2%}  (last 20% of each label, unseen session)  ({len(metadata.get('split', {}).get('test_indices', []))} samples)")

    print(
        f"Gated live output : {metadata.get('accepted_correct_rate', 0):.2%} correct, "
        f"{metadata.get('accepted_wrong_rate', 0):.2%} wrong, rest held back"
    )
    print(
        f"Between-sign poses captioned as a letter: "
        f"{metadata.get('transition_false_accept_rate', 0):.2%}  (lower is better)"
    )

    cv_mean = metadata.get("cv_accuracy_mean")
    if cv_mean is not None:
        print(
            f"Cross-validated   : {cv_mean:.2%} +/- {metadata.get('cv_accuracy_std', 0.0):.2%}"
            f"  ({metadata.get('cv_folds')}-fold)  <- quote this one"
        )

    baselines = metadata.get("baseline_accuracy") or {}
    if baselines:
        print("\nMeasured against, on the same split:")
        for name, score in sorted(baselines.items(), key=lambda kv: -kv[1]):
            print(f"  {name:<16} {score:.2%}")
        best_name, best_score = max(baselines.items(), key=lambda kv: kv[1])
        if accuracy >= best_score:
            print(f"\nThis model wins by {accuracy - best_score:+.2%} over {best_name}.")
        else:
            # A trained network that loses to an off-the-shelf estimator is not
            # worth shipping; say so rather than burying it in the metadata.
            print(
                f"\nWARNING: {best_name} beats this model by {best_score - accuracy:.2%}. "
                "Consider shipping that instead, or revisit the architecture."
            )

    weakest = metadata.get("weakest_classes") or []
    if weakest:
        weak_str = ", ".join(
            f"{w['label']} (F1 {w['f1']:.1%}, R {w['recall']:.1%}, n={w['support']})"
            for w in weakest
        )
        print(f"Weakest classes   : {weak_str}")
    confusions = metadata.get("top_confusions") or []
    if confusions:
        conf_str = ", ".join(
            f"{c['true']}->{c['predicted']} ({c['count']})"
            for c in confusions[:4]
        )
        print(f"Top confusions    : {conf_str}")

    if args.show_report:
        report = metadata.get("classification_report", {})
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
