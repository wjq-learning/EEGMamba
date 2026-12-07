"""Verify resumable training checkpoint methods on CPU."""

import copy
import csv
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from finetune_trainer_clipper import Trainer


def make_trainer(model_dir):
    trainer = Trainer.__new__(Trainer)

    trainer.params = SimpleNamespace(
        downstream_dataset="PhysioNet-MI",
        model_dir=str(model_dir),
        epochs=4,
        batch_size=8,
        lr=0.001,
        optimizer="AdamW",
        resume=None,
        stop_after_epoch=None,
        skip_test=True,
        cuda=0,
    )

    trainer.model = torch.nn.Sequential(
        torch.nn.Linear(8, 16),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.1),
        torch.nn.Linear(16, 4),
    )

    trainer.optimizer = torch.optim.AdamW(
        trainer.model.parameters(),
        lr=trainer.params.lr,
    )

    trainer.data_length = 2

    trainer.optimizer_scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            trainer.optimizer,
            T_max=trainer.params.epochs * trainer.data_length,
            eta_min=1e-6,
        )
    )

    trainer.best_model_states = None

    return trainer


def assert_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert_equal(a, b)
    else:
        assert actual == expected


def main():
    random.seed(3407)
    np.random.seed(3407)
    torch.manual_seed(3407)

    assert not torch.cuda.is_available(), (
        "Run this CPU verification without a visible GPU"
    )

    with tempfile.TemporaryDirectory() as directory:
        model_dir = Path(directory) / "experiment"

        original = make_trainer(model_dir)

        criterion = torch.nn.CrossEntropyLoss()

        for _ in range(original.data_length):
            x = torch.randn(8, 8)
            y = torch.randint(0, 4, (8,))

            original.optimizer.zero_grad()

            loss = criterion(original.model(x), y)

            loss.backward()
            original.optimizer.step()
            original.optimizer_scheduler.step()

        original.best_model_states = copy.deepcopy(
            original.model.state_dict()
        )

        history = [{
            "epoch": 1,
            "training_loss": float(loss.item()),
            "val_balanced_accuracy": 0.60,
            "val_kappa": 0.45,
            "val_weighted_f1": 0.58,
            "backbone_lr": original.optimizer.param_groups[0]["lr"],
            "classifier_lr": original.optimizer.param_groups[0]["lr"],
            "epoch_duration_seconds": 1.0,
            "is_best": True,
        }]

        cm = np.eye(4, dtype=int)

        original.save_training_checkpoint(
            completed_epoch=1,
            best_epoch=1,
            acc_best=0.60,
            kappa_best=0.45,
            f1_best=0.58,
            cm_best=cm,
            metrics_history=history,
        )

        original.save_metrics_csv(history)

        checkpoint_path = model_dir / "latest_checkpoint.pth"

        assert checkpoint_path.is_file()

        print("PASS: Complete checkpoint created")

        expected_python = random.random()
        expected_numpy = np.random.rand(5)
        expected_torch = torch.rand(5)

        restored = make_trainer(model_dir)
        restored.params.resume = str(checkpoint_path)

        checkpoint = restored.load_training_checkpoint(
            checkpoint_path
        )

        assert_equal(
            restored.model.state_dict(),
            original.model.state_dict(),
        )

        print("PASS: Model weights restored")

        assert_equal(
            restored.optimizer.state_dict(),
            original.optimizer.state_dict(),
        )

        print("PASS: Optimizer state restored")

        assert_equal(
            restored.optimizer_scheduler.state_dict(),
            original.optimizer_scheduler.state_dict(),
        )

        print("PASS: Scheduler state restored")

        assert_equal(
            restored.best_model_states,
            original.best_model_states,
        )

        assert (model_dir / "best_model.pth").is_file()

        print("PASS: Best-model state restored")

        assert random.random() == expected_python
        assert np.array_equal(
            np.random.rand(5), expected_numpy
        )
        assert torch.equal(torch.rand(5), expected_torch)

        print("PASS: Python, NumPy and PyTorch RNG restored")

        assert checkpoint["epoch"] == 1
        assert checkpoint["best_epoch"] == 1
        assert checkpoint["best_kappa"] == 0.45
        assert checkpoint["best_cm"] == cm.tolist()
        assert checkpoint["metrics_history"] == history

        print("PASS: Training progress and metrics restored")

        csv_path = model_dir / "training_metrics.csv"

        csv_path.unlink()

        restored.save_metrics_csv(
            checkpoint["metrics_history"]
        )

        with csv_path.open(newline="") as file:
            rows = list(csv.DictReader(file))

        assert len(rows) == 1
        assert rows[0]["epoch"] == "1"
        assert float(rows[0]["val_kappa"]) == 0.45

        print("PASS: CSV reconstructed from checkpoint")

        restored.params.epochs = 5

        try:
            restored.load_training_checkpoint(checkpoint_path)
        except ValueError as error:
            assert "Configuration mismatch for epochs" in str(error)
            print("PASS: Incompatible configuration rejected")
        else:
            raise AssertionError(
                "Incompatible configuration was accepted"
            )

        assert not list(model_dir.glob("*.tmp"))

        print("PASS: No temporary files remaining")

    print("\n===== FINAL RESULT =====")
    print("PASS: All CPU training checkpoint tests completed")


if __name__ == "__main__":
    main()
