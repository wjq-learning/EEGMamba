"""Compare uninterrupted and resumed training checkpoints."""

import argparse
import math
from pathlib import Path

import torch


def compare(actual, expected, path="root"):
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor), path
        assert actual.shape == expected.shape, path
        assert actual.dtype == expected.dtype, path

        if expected.is_floating_point():
            torch.testing.assert_close(
                actual,
                expected,
                rtol=1e-5,
                atol=1e-7,
                msg=lambda msg: f"{path}: {msg}",
            )
        else:
            assert torch.equal(actual, expected), path

    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path

        for key in expected:
            compare(
                actual[key],
                expected[key],
                f"{path}.{key}",
            )

    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path

        for index, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{path}[{index}]")

    elif isinstance(expected, float):
        assert math.isclose(
            actual,
            expected,
            rel_tol=1e-5,
            abs_tol=1e-7,
        ), path

    else:
        assert actual == expected, path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "experiment_dir",
        type=Path,
    )

    args = parser.parse_args()

    path_a = (
        args.experiment_dir
        / "uninterrupted"
        / "latest_checkpoint.pth"
    )

    path_b = (
        args.experiment_dir
        / "resumed"
        / "latest_checkpoint.pth"
    )

    a = torch.load(
        path_a,
        map_location="cpu",
        weights_only=True,
    )

    b = torch.load(
        path_b,
        map_location="cpu",
        weights_only=True,
    )

    assert a["epoch"] == b["epoch"] == 4

    print("PASS: Both experiments completed four epochs")

    fields = [
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "best_model_state_dict",
        "best_epoch",
        "best_acc",
        "best_kappa",
        "best_f1",
        "best_cm",
        "rng_state",
    ]

    failures = []

    for field in fields:
        try:
            compare(a[field], b[field], field)
            print(f"PASS: {field}")
        except AssertionError as error:
            failures.append(field)
            print(f"FAIL: {field}: {error}")

    history_a = a["metrics_history"]
    history_b = b["metrics_history"]

    assert [row["epoch"] for row in history_a] == [1, 2, 3, 4]
    assert [row["epoch"] for row in history_b] == [1, 2, 3, 4]

    print("PASS: Complete epoch histories")

    for row_a, row_b in zip(history_a, history_b):
        epoch = row_a["epoch"]

        filtered_a = {
            key: value
            for key, value in row_a.items()
            if key != "epoch_duration_seconds"
        }

        filtered_b = {
            key: value
            for key, value in row_b.items()
            if key != "epoch_duration_seconds"
        }

        try:
            compare(
                filtered_a,
                filtered_b,
                f"epoch_{epoch}",
            )
            print(f"PASS: Epoch {epoch} metrics")

        except AssertionError as error:
            failures.append(f"epoch_{epoch}")
            print(f"FAIL: Epoch {epoch}: {error}")

    print("\n===== FINAL RESULT =====")

    if failures:
        print("FAIL: Differences detected:", failures)
        raise SystemExit(1)

    print("PASS: Uninterrupted and resumed checkpoints match")


if __name__ == "__main__":
    main()
