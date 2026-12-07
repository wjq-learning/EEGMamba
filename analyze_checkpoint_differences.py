"""Comprehensive numerical analysis of training checkpoints."""

import argparse
import csv
import math
from pathlib import Path

import torch


RTOL = 1e-5
ATOL = 1e-7


def analyze_tensor(actual, expected, path):
    """Calculate numerical differences between two tensors."""

    if actual.shape != expected.shape:
        raise ValueError(f"Shape mismatch: {path}")

    if actual.dtype != expected.dtype:
        raise ValueError(f"Dtype mismatch: {path}")

    if not expected.is_floating_point():
        raise TypeError(f"Expected floating-point tensor: {path}")

    if not torch.isfinite(actual).all():
        raise ValueError(f"Non-finite actual tensor: {path}")

    if not torch.isfinite(expected).all():
        raise ValueError(f"Non-finite expected tensor: {path}")

    total = expected.numel()

    exact_matches = torch.count_nonzero(
        actual == expected
    ).item()

    close_matches = torch.count_nonzero(
        torch.isclose(
            actual,
            expected,
            rtol=RTOL,
            atol=ATOL,
        )
    ).item()

    difference = (
        actual.to(torch.float64)
        - expected.to(torch.float64)
    ).abs()

    sum_abs = difference.sum().item()
    sum_squared = difference.square().sum().item()

    return {
        "path": path,
        "total_values": total,
        "exact_matches": exact_matches,
        "close_matches": close_matches,
        "outside_tolerance": total - close_matches,
        "max_abs_diff": difference.max().item() if total else 0.0,
        "sum_abs_diff": sum_abs,
        "sum_squared_diff": sum_squared,
        "mean_abs_diff": sum_abs / total if total else 0.0,
        "rmse": math.sqrt(sum_squared / total) if total else 0.0,
    }


def walk_checkpoint(actual, expected, path, rows, issues):
    """Recursively analyze matching checkpoint structures."""

    if type(actual) is not type(expected):
        issues.append(f"Type mismatch: {path}")
        return

    if isinstance(expected, torch.Tensor):

        if actual.shape != expected.shape:
            issues.append(f"Shape mismatch: {path}")
            return

        if actual.dtype != expected.dtype:
            issues.append(f"Dtype mismatch: {path}")
            return

        if expected.is_floating_point():
            try:
                rows.append(
                    analyze_tensor(actual, expected, path)
                )
            except (ValueError, TypeError) as error:
                issues.append(str(error))

        elif not torch.equal(actual, expected):
            issues.append(f"Non-floating tensor mismatch: {path}")

    elif isinstance(expected, dict):

        for key in expected:
            if key not in actual:
                issues.append(f"Missing key: {path}.{key}")

        for key in actual:
            if key not in expected:
                issues.append(f"Unexpected key: {path}.{key}")

        for key in expected:
            if key in actual:
                walk_checkpoint(
                    actual[key],
                    expected[key],
                    f"{path}.{key}",
                    rows,
                    issues,
                )

    elif isinstance(expected, (list, tuple)):

        if len(actual) != len(expected):
            issues.append(f"Length mismatch: {path}")

        for index, (a, b) in enumerate(zip(actual, expected)):
            walk_checkpoint(
                a,
                b,
                f"{path}[{index}]",
                rows,
                issues,
            )

    elif isinstance(expected, float):

        if not math.isclose(
            actual,
            expected,
            rel_tol=RTOL,
            abs_tol=ATOL,
        ):
            issues.append(f"Scalar mismatch: {path}")

    elif actual != expected:
        issues.append(f"Value mismatch: {path}")


def summarize_rows(rows):
    """Aggregate numerical statistics across floating-point tensors."""

    total = sum(
        row["total_values"] for row in rows
    )

    exact = sum(
        row["exact_matches"] for row in rows
    )

    close = sum(
        row["close_matches"] for row in rows
    )

    outside = sum(
        row["outside_tolerance"] for row in rows
    )

    sum_abs = sum(
        row["sum_abs_diff"] for row in rows
    )

    sum_squared = sum(
        row["sum_squared_diff"] for row in rows
    )

    max_abs = max(
        (row["max_abs_diff"] for row in rows),
        default=0.0,
    )

    return {
        "total_tensors": len(rows),
        "tensors_with_differences": sum(
            row["exact_matches"] < row["total_values"]
            for row in rows
        ),
        "tensors_outside_tolerance": sum(
            row["outside_tolerance"] > 0
            for row in rows
        ),
        "total_values": total,
        "exact_matches": exact,
        "close_matches": close,
        "outside_tolerance": outside,
        "exact_match_pct": (
            100.0 * exact / total if total else 0.0
        ),
        "within_tolerance_pct": (
            100.0 * close / total if total else 0.0
        ),
        "outside_tolerance_pct": (
            100.0 * outside / total if total else 0.0
        ),
        "max_abs_diff": max_abs,
        "mean_abs_diff": (
            sum_abs / total if total else 0.0
        ),
        "rmse": (
            math.sqrt(sum_squared / total)
            if total else 0.0
        ),
    }



def write_csv(path, rows, fieldnames):
    """Write analysis results to a CSV file."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV saved: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze numerical differences between checkpoints"
    )

    parser.add_argument(
        "checkpoint_a",
        type=Path,
        help="Path to the first checkpoint",
    )

    parser.add_argument(
        "checkpoint_b",
        type=Path,
        help="Path to the reference checkpoint",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for CSV analysis reports",
    )

    args = parser.parse_args()

    if not args.checkpoint_a.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint_a}")

    if not args.checkpoint_b.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint_b}")

    if args.output_dir.exists():
        if not args.output_dir.is_dir():
            parser.error("Output path is not a directory")

        if any(args.output_dir.iterdir()):
            parser.error("Output directory is not empty")

    torch.set_num_threads(4)

    print("===== CHECKPOINT ANALYSIS =====")
    print(f"Checkpoint A: {args.checkpoint_a}")
    print(f"Checkpoint B: {args.checkpoint_b}")
    print(f"Relative tolerance: {RTOL}")
    print(f"Absolute tolerance: {ATOL}")

    print("\nLoading checkpoints into CPU memory...")

    a = torch.load(
        args.checkpoint_a,
        map_location="cpu",
        weights_only=True,
    )

    b = torch.load(
        args.checkpoint_b,
        map_location="cpu",
        weights_only=True,
    )

    print("Both checkpoints loaded")

    if a["epoch"] != b["epoch"]:
        raise ValueError("Checkpoints have different completed epochs")

    print(f"Completed epochs: {a['epoch']}")

    fields = [
        "model_state_dict",
        "optimizer_state_dict",
        "best_model_state_dict",
        "scheduler_state_dict",
        "best_epoch",
        "best_acc",
        "best_kappa",
        "best_f1",
        "best_cm",
        "rng_state",
    ]

    all_rows = []
    component_summaries = []
    all_issues = []
    failed_fields = []

    for field in fields:

        print(f"\n===== {field} =====")

        rows = []
        issues = []

        if field not in a or field not in b:
            issues.append(f"Missing checkpoint field: {field}")
        else:
            walk_checkpoint(
                a[field],
                b[field],
                field,
                rows,
                issues,
            )

        summary = summarize_rows(rows)

        if summary["total_values"] > 0:
            for key, value in summary.items():
                print(f"{key}: {value}")
        else:
            print("No floating-point values analyzed")

        for issue in issues:
            print(f"ISSUE: {issue}")

        failed = bool(issues) or (
            summary["outside_tolerance"] > 0
        )

        if field in (
            "model_state_dict",
            "optimizer_state_dict",
            "best_model_state_dict",
        ) and summary["total_values"] == 0:
            failed = True
            issues.append(f"No floating-point values: {field}")

        if failed:
            failed_fields.append(field)
            print(f"FAIL: {field}")
        else:
            print(f"PASS: {field}")

        component_summaries.append({
            "component": field,
            "status": "FAIL" if failed else "PASS",
            "issue_count": len(issues),
            **summary,
        })

        all_rows.extend(rows)
        all_issues.extend(issues)

    tensor_fields = [
        "path",
        "total_values",
        "exact_matches",
        "close_matches",
        "outside_tolerance",
        "max_abs_diff",
        "sum_abs_diff",
        "sum_squared_diff",
        "mean_abs_diff",
        "rmse",
    ]

    summary_fields = [
        "component",
        "status",
        "issue_count",
        *summarize_rows([]).keys(),
    ]

    write_csv(
        args.output_dir / "tensor_differences.csv",
        all_rows,
        tensor_fields,
    )

    write_csv(
        args.output_dir / "component_summary.csv",
        component_summaries,
        summary_fields,
    )

    write_csv(
        args.output_dir / "comparison_issues.csv",
        [{"issue": issue} for issue in all_issues],
        ["issue"],
    )

    print("\n===== FINAL RESULT =====")

    print(f"Floating-point tensors analyzed: {len(all_rows)}")
    print(f"Other comparison issues: {len(all_issues)}")

    if failed_fields:
        print("FAIL: Differences detected:", failed_fields)
        raise SystemExit(1)

    print("PASS: Selected checkpoint fields match within tolerance")


if __name__ == "__main__":
    main()
