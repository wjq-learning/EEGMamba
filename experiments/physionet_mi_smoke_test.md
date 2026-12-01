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
- Original sampling rates: 160 Hz (636 recordings) and 128 Hz (18 recordings)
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
and test splits is explained in the Raw EDF and Preprocessing Audit below.

This audit verifies subject IDs and sample-key
uniqueness, but does not rule out every possible
form of preprocessing leakage.

## Raw EDF and Preprocessing Audit

Date: December 1, 2026

### Recording and Annotation Verification

All 654 motor imagery EDF recordings from 109 subjects
were inspected.

| Metric | Result |
|---|---:|
| EDF recordings inspected | 654 |
| Raw motor imagery annotations | 9838 |
| Processed imagery samples | 9837 |
| Event mapping errors | 0 |
| Channel count errors | 0 |
| Annotation boundary warnings | 6 |

All recordings used the expected annotation mapping:
T0=1, T1=2, and T2=3.

### Original Sampling Frequency

The original recordings do not all have the same
sampling frequency.

- 636 recordings from 106 subjects: 160 Hz.
- 18 recordings from 3 subjects: 128 Hz.
- The 128 Hz subjects are S088, S092, and S100.
- S088 belongs to validation.
- S092 and S100 belong to testing.

The preprocessing implementation resamples every
recording to 200 Hz before epoch extraction.

Resampling standardizes the input dimensions but
does not recover frequency information absent from
the original recordings.

### Sample-Count Variation

| Subject | Raw imagery events | Processed samples |
|---|---:|---:|
| S088 | 114 | 114 |
| S092 | 114 | 114 |
| S100 | 72 | 72 |
| S104 | 88 | 87 |

The remaining 105 subjects each have 90 processed
samples.

The variation primarily originates from differences
in the original EDF annotations.

### Incomplete Epoch Investigation

Recording S104R08 contains 106 seconds of EEG data.

The final T1 event starts at 102.500 seconds and
requires data through 106.495 seconds to construct
a complete four-second epoch at 200 Hz.

MNE rejected this epoch with the TOO_SHORT reason.

This explains the single sample-count discrepancy
between raw imagery annotations and processed samples.

### Motor Imagery Annotation Duration

| Duration (seconds) | Annotation count |
|---|---:|
| 2.975 | 1 |
| 4.000 | 60 |
| 4.100 | 9393 |
| 4.150 | 84 |
| 5.100 | 6 |
| 5.125 | 294 |
| Total | 9838 |

Of the 9838 raw motor imagery annotations, 9837
have durations of at least four seconds.

The only shorter annotation belongs to S104.
Its exact correspondence with the dropped S104R08
event has not been independently verified.

These findings support retaining the original
four-second epoch configuration.

### Annotation Warnings

All six recordings from S100 generated an MNE
warning indicating that an annotation extending
outside the recording boundary was shortened.

The raw and processed imagery counts matched for
all six recordings.

### Audit Conclusion

The existing dataset is retained without
regeneration, artificial padding, or rebalancing.

No obvious cross-subject preprocessing leakage
was identified during the code review.

Remaining limitations include:

- Possible overlap with foundation-model pretraining data.
- Acquisition differences between 128 Hz and 160 Hz subjects.
- Independent verification of every saved label and signal
  value has not been completed.
- Channel count consistency does not independently establish
  channel identity or ordering for every raw recording.

## Independent Checkpoint Reload Verification

Date: December 1, 2026

### Execution Environment

| Parameter | Value |
|---|---|
| Slurm job ID | 832556 |
| Partition | short-gpu |
| Compute node | g050 |
| GPU | NVIDIA H100 NVL |
| Job status | COMPLETED |
| Exit code | 0:0 |
| Elapsed time | 20 seconds |

### Checkpoint Information

Checkpoint path:

`checkpoints/physio_smoke_832524/epoch1_acc_0.53483_kappa_0.37961_f1_0.53771.pth`

- Checkpoint size: 169.42 MiB.
- Total model parameters: 44,399,047.
- Classifier: all_patch_reps.
- Number of output classes: 4.
- Dropout: 0.1.

### Verification Method

The model architecture was reconstructed with
use_pretrained_weights=False to verify independent
restoration without loading the original foundation
model weights.

The saved state dictionary was loaded using
weights_only=True and strict=True.

Inference was performed in evaluation mode using
torch.inference_mode() on the first validation batch.

No additional training was performed.

### Verification Results

| Verification | Result |
|---|---|
| Model initialization | PASSED |
| Strict checkpoint loading | PASSED |
| Missing parameter keys | 0 |
| Unexpected parameter keys | 0 |
| Validation input shape | (32, 64, 4, 200) |
| Label shape | (32,) |
| Input dtype | torch.float32 |
| Label dtype | torch.int64 |
| Output shape | (32, 4) |
| Finite logits | PASSED |
| Valid probabilities | PASSED |
| Four-class inference | PASSED |

The saved fine-tuned checkpoint can be restored
independently and used for GPU inference.

### Reproducibility Files

- verify_physio_checkpoint.py
- verify_physio_checkpoint.slurm
- logs/checkpoint-verify-832556.out

### Limitations

- Inference was verified using one validation batch
  of 32 samples.
- Full validation metrics were not independently
  reproduced during this verification.
- The checkpoint contains model weights rather than
  a complete resumable training state.
- The original smoke-test checkpoint was trained
  for only one epoch.
- No additional test-set evaluation was performed.

## Multiclass Evaluator Improvements and Verification

Date: December 1, 2026

### Implementation Changes

Created finetune_evaluator_clipper.py while preserving the
original finetune_evaluator.py.

The multiclass evaluator was improved by:

- Adding torch.no_grad() to prevent gradient computation.
- Replacing squeeze() with reshape(-1) to support singleton batches.
- Explicitly specifying class labels in the confusion matrix.
- Preserving balanced accuracy, weighted F1, and Cohen's kappa.
- Updating finetune_trainer_clipper.py to import the modified evaluator.

The binary classification and regression methods were unchanged.

### GPU Verification

- Slurm job ID: 832560
- Compute node: g050
- GPU: NVIDIA H100 NVL
- Job status: COMPLETED
- Exit code: 0:0
- Execution time: 6 seconds

### Verification Results

| Test | Result |
|---|---|
| Original and modified metric consistency | PASSED |
| Single-sample batch handling | PASSED |
| Independent gradient protection | PASSED |
| Model evaluation mode | PASSED |
| Fixed confusion matrix dimensions | PASSED |

### Metric Consistency

| Metric | Original | Modified |
|---|---:|---:|
| Balanced accuracy | 0.750000 | 0.750000 |
| Cohen's kappa | 0.666667 | 0.666667 |
| Weighted F1 | 0.741667 | 0.741667 |

The original and modified evaluators produced identical metrics
for the controlled comparison.

### Metric Interpretation

The evaluator reports balanced accuracy rather than conventional
classification accuracy. The reported F1 score is weighted F1.
This interpretation also applies to the earlier one-epoch smoke test.

### Limitations

- Verification used synthetic predictions and labels.
- Full validation dataset metric equivalence was not tested.
- Binary classification and regression were not runtime-tested.
- The integrated trainer has not yet undergone GPU execution.
- No additional test dataset evaluation was performed.
- No training hyperparameters or model architecture were changed.
