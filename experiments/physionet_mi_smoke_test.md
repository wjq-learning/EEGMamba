# EEGMamba PhysioNet-MI Smoke Test

## Experiment Information

- Date: December 1, 2026
- Platform: GVSU Clipper HPC
- Git branch: quick-example-fix
- Git commit: 866ec84
- Recovery tag: physionet-mi-ready-for-finetuning
- Slurm job ID: 832524
- GPU: NVIDIA H100 NVL
- Compute node: g050
- Slurm status: COMPLETED
- Exit code: 0:0
- Total runtime: 00:03:17

## Dataset

- Dataset: PhysioNet EEG Motor Movement/Imagery
- Subjects: 109
- Raw EDF recordings: 654
- EEG channels: 64
- Original sampling rate: 160 Hz
- Resampled frequency: 200 Hz
- Epoch duration: 4 seconds
- Sample shape: (64, 4, 200)
- Number of classes: 4

### Dataset Split

| Split | Subjects | Samples |
|-------|----------|---------|
| Train | 70 | 6300 |
| Validation | 19 | 1734 |
| Test | 20 | 1803 |
| Total | 109 | 9837 |

## Training Configuration

- Epochs: 1
- Batch size: 32
- Learning rate: 0.0001
- Optimizer: AdamW
- Weight decay: 0.05
- Seed: 3407
- Pretrained weights: Enabled
- Backbone freezing: Disabled
- Scheduler: CosineAnnealingLR
- Label smoothing: 0.1
- Training batches: 197
- Effective DataLoader workers: 0

## Results

- Training loss: 1.24085
- Epoch runtime: 3.01 minutes

| Metric | Validation | Test |
|--------|------------|------|
| Accuracy | 0.52533 | 0.53483 |
| Cohen's Kappa | 0.36714 | 0.37961 |
| F1-score | 0.52613 | 0.53771 |

### Test Confusion Matrix

Rows represent actual classes.
Columns represent predicted classes.

| Actual / Predicted | 0 | 1 | 2 | 3 |
|--------------------|---|---|---|---|
| 0 | 254 | 21 | 124 | 52 |
| 1 | 31 | 267 | 96 | 55 |
| 2 | 64 | 64 | 241 | 81 |
| 3 | 51 | 74 | 126 | 202 |

## Saved Artifacts

Training log:
logs/finetune-832524.out

Model checkpoint:
checkpoints/physio_smoke_832524/epoch1_acc_0.53483_kappa_0.37961_f1_0.53771.pth

Checkpoint size: 170 MB

## Implementation Changes

1. Adapted preprocessing paths for Clipper HPC.
2. Created CPU and GPU Slurm scripts.
3. Resolved duplicate LMDB environment connections.
4. Corrected validation evaluator to use validation data.
5. Ensured first-epoch model selection regardless of Kappa.
6. Configured a single-run fine-tuning experiment.
7. Preserved original repository implementation files.

## Limitations

- Single-epoch and single-seed experiment.
- Intended to verify pipeline functionality.
- Not a reproduction of the published benchmark.
- No comparison against training from scratch.
- Subject separation independently verified from all 9,837 LMDB sample keys.
- Other potential forms of preprocessing leakage have not yet been audited.
- Test results must not guide hyperparameter selection.
- CLI requests four DataLoader workers, but the loader
  currently uses the default of zero workers.
- Checkpoint existence verified, but independent reload
  and inference have not yet been tested.

## Conclusion

EEGMamba successfully completed end-to-end fine-tuning
on PhysioNet-MI using Clipper HPC.

Preprocessing, dataset loading, GPU training, validation,
testing, and checkpoint generation were successful.

The pipeline is ready for further controlled experiments.


## Subject-Level Dataset Audit

Audit date: December 1, 2026

Status: PASSED

| Split | Subjects | Samples | Min samples/subject | Max samples/subject |
|-------|----------|---------|---------------------|---------------------|
| Train | 70 | 6300 | 90 | 90 |
| Validation | 19 | 1734 | 90 | 114 |
| Test | 20 | 1803 | 72 | 114 |

### Verification Results

- Total unique subjects: 109
- Total samples: 9837
- Total unique sample keys: 9837
- Duplicate sample keys: 0
- Train-validation subject overlap: 0
- Train-test subject overlap: 0
- Validation-test subject overlap: 0
- Expected subject assignments: PASSED
- Expected recording runs: PASSED
- Expected sample counts: PASSED

The saved LMDB keys confirm subject-independent
dataset separation.

Variation in samples per subject in the validation
and test splits requires further investigation.

This audit verifies subject IDs and sample-key
uniqueness, but does not rule out every possible
form of preprocessing leakage.
