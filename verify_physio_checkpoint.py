import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from models.model_for_physio import Model
from datasets.physio_dataset_clipper import LoadDataset


parser = argparse.ArgumentParser(
    description="Verify a PhysioNet-MI model checkpoint"
)

parser.add_argument(
    "--checkpoint",
    type=Path,
    default=Path(
        "checkpoints/physio_smoke_832524/"
        "epoch1_acc_0.53483_kappa_0.37961_f1_0.53771.pth"
    ),
    help="Path to the model checkpoint"
)

args = parser.parse_args()
checkpoint = args.checkpoint

params = SimpleNamespace(
    cuda=0,
    use_pretrained_weights=False,
    classifier="all_patch_reps",
    num_of_classes=4,
    dropout=0.1,
    batch_size=32,
    num_workers=0,
    datasets_dir=(
        "/mnt/projects/duant_project/chotan_project/"
        "datasets/PhysioNet-MI/processed"
    )
)

print("===== CHECKPOINT VERIFICATION =====")

assert torch.cuda.is_available(), "CUDA is unavailable"
assert checkpoint.is_file(), "Checkpoint not found"

torch.cuda.set_device(params.cuda)
device = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(0))
print("Checkpoint:", checkpoint)
print("Checkpoint size (MiB):",
      checkpoint.stat().st_size / 1024**2)

print("\n===== MODEL INITIALIZATION =====")

model = Model(params).to(device)

print("Model initialized successfully")

print("\n===== CHECKPOINT LOADING =====")

state_dict = torch.load(
    checkpoint,
    map_location="cpu",
    weights_only=True
)

result = model.load_state_dict(
    state_dict,
    strict=True
)

print("Missing keys:", result.missing_keys)
print("Unexpected keys:", result.unexpected_keys)

assert not result.missing_keys
assert not result.unexpected_keys

print("Strict checkpoint loading: PASSED")

total_params = sum(
    p.numel() for p in model.parameters()
)

print("Total model parameters:", total_params)

del state_dict

print("\n===== VALIDATION BATCH =====")

loader = LoadDataset(params).get_data_loader()

x, y = next(iter(loader["val"]))

print("Input shape:", tuple(x.shape))
print("Label shape:", tuple(y.shape))
print("Input dtype:", x.dtype)
print("Label dtype:", y.dtype)

assert tuple(x.shape[1:]) == (64, 4, 200)
assert torch.isfinite(x).all().item()

x = x.to(device)
y = y.to(device)

print("\n===== INFERENCE =====")

model.eval()

with torch.inference_mode():
    logits = model(x)
    probabilities = torch.softmax(logits, dim=1)
    predictions = logits.argmax(dim=1)

assert logits.shape == (x.shape[0], 4)
assert torch.isfinite(logits).all().item()
assert torch.isfinite(probabilities).all().item()

assert torch.allclose(
    probabilities.sum(dim=1),
    torch.ones(x.shape[0], device=device),
    atol=1e-6
)

print("Output shape:", tuple(logits.shape))
print("Finite logits: PASSED")
print("Valid probabilities: PASSED")
print("Predictions:", predictions.cpu().tolist())
print("Actual labels:", y.cpu().tolist())

print("\n===== FINAL RESULT =====")
print("PASS: Checkpoint loaded successfully")
print("PASS: All model parameters restored")
print("PASS: Validation inference completed")
print("PASS: Four-class output verified")

