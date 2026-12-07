"""Checkpoint utilities for resumable PhysioNet-MI training."""

import os
import random
from pathlib import Path

import numpy as np
import torch


def atomic_torch_save(state, path):
    """Save a checkpoint using atomic file replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_name(path.name + ".tmp")

    torch.save(state, temp_path)
    os.replace(temp_path, path)


def capture_rng_state():
    """Capture Python, NumPy, PyTorch and CUDA RNG states."""
    numpy_state = np.random.get_state()

    return {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }


def restore_rng_state(state):
    """Restore previously captured RNG states."""
    random.setstate(state["python"])

    numpy_state = state["numpy"]

    np.random.set_state((
        numpy_state["algorithm"],
        np.array(numpy_state["keys"], dtype=np.uint32),
        numpy_state["position"],
        numpy_state["has_gauss"],
        numpy_state["cached_gaussian"],
    ))

    torch.set_rng_state(state["torch"].cpu())

    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is required to restore the saved CUDA RNG state"
            )

        torch.cuda.set_rng_state_all(
            [rng.cpu() for rng in state["cuda"]]
        )
