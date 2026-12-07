# EEGMamba PhysioNet-MI Training Reproducibility Analysis

## 1. Research Objective

The objective of this investigation is to evaluate checkpoint
resumption and numerical reproducibility during EEGMamba
fine-tuning on the PhysioNet-MI dataset.

The investigation distinguishes between:

- Successful checkpoint saving and restoration.
- Structural consistency of training checkpoints.
- Exact numerical reproducibility.
- Numerical agreement within predefined tolerances.
- Reproducibility of validation performance metrics.

## 2. Training Checkpoint Implementation

The training pipeline was extended to support complete
resumable training checkpoints.

The saved training state includes:

- Completed epoch.
- Model state dictionary.
- Optimizer state dictionary.
- Learning rate scheduler state.
- Best model state dictionary.
- Best epoch and validation metrics.
- Best validation confusion matrix.
- Python, NumPy and PyTorch random number generator states.
- CUDA random number generator states when available.
- Training configuration.
- Number of training batches per epoch.
- Epoch-level training and validation history.

Checkpoint files are saved using temporary files followed
by atomic replacement.

The implementation also supports controlled interruption,
configuration compatibility checks, CSV metric reconstruction
and protection against accidental reuse of nonempty training
directories.

## 3. Checkpoint Verification

CPU checkpoint verification successfully tested:

- Model state restoration.
- Optimizer state restoration.
- Scheduler state restoration.
- Best model restoration.
- Random number generator state restoration.
- Training progress and metric restoration.
- CSV reconstruction.
- Rejection of incompatible training configurations.

Independent GPU checkpoint verification was completed
using Slurm job 842364.

The checkpoint was loaded successfully using strict model
state loading, and validation inference produced finite
outputs with the expected dimensions.

## 4. Experimental Design

Three training experiments were designed.

| Experiment | Training procedure | Status |
|---|---|---|
| A | Four uninterrupted epochs | Completed |
| B | Two epochs, controlled stop, resume through epoch four | Completed |
| C | Independent four-epoch uninterrupted repeat | Pending |

Experiments A and B were executed under Slurm job 842428
on an NVIDIA H100 NVL GPU.

Experiment C was submitted as Slurm job 844002.

### Training Configuration

- Dataset: PhysioNet-MI.
- Training subjects: 70.
- Validation subjects: 19.
- Test subjects: 20.
- Training samples: 6,300.
- Validation samples: 1,734.
- Test samples: 1,803.
- Number of classes: 4.
- Training epochs: 4.
- Batch size: 32.
- Training batches per epoch: 197.
- Random seed: 3407.
- Backbone learning rate: 0.0001 initially.
- Optimizer: AdamW.
- Learning rate scheduler: CosineAnnealingLR.
- Pretrained EEGMamba backbone.
- Final test evaluation: Skipped.

The scheduler horizon was maintained across checkpoint
resumption.

## 5. Training Results

Experiments A and B produced matching validation metrics
at every completed epoch.

| Epoch | Balanced Accuracy | Cohen's Kappa | Weighted F1 |
|---:|---:|---:|---:|
| 1 | 0.53972 | 0.38635 | 0.54057 |
| 2 | 0.52996 | 0.37333 | 0.52597 |
| 3 | 0.54030 | 0.38714 | 0.53878 |
| 4 | 0.53454 | 0.37945 | 0.53347 |

Both experiments selected epoch 3 as the best model
according to validation Cohen's kappa.

Small training loss differences were observed, including
before the controlled interruption of Experiment B.

Matching aggregate validation metrics do not establish
identical model parameters or individual predictions.

## 6. Initial Checkpoint Comparison

The initial checkpoint comparator detected numerical
differences in:

- model_state_dict
- optimizer_state_dict
- best_model_state_dict

The following components passed comparison:

- scheduler_state_dict
- best_epoch
- best_acc
- best_kappa
- best_f1
- best_cm
- rng_state

The initial comparator stopped at the first detected
mismatch within each checkpoint component.

A comprehensive numerical analyzer was subsequently
developed to characterize the full distribution of
differences across matching floating-point tensors.

## 7. Numerical Analysis Methodology

Analyzer:

analyze_checkpoint_differences.py

Numerical tolerances:

- Relative tolerance: 1e-5.
- Absolute tolerance: 1e-7.

For floating-point tensors, numerical closeness is evaluated
using torch.isclose with Experiment B as the reference
for the A versus B comparison.

The analyzer calculates:

- Total numerical values.
- Exact matches.
- Values within tolerance.
- Values outside tolerance.
- Maximum absolute difference.
- Mean absolute difference.
- Root mean squared error.
- Tensor-level and component-level statistics.

Non-floating tensors and other checkpoint structures
are compared separately.

The analyzer generates three CSV reports:

- tensor_differences.csv
- component_summary.csv
- comparison_issues.csv

## 8. Analyzer Testing

Twenty initial unit tests passed.

| Unit test category | Tests passed |
|---|---:|
| Tensor analysis | 6 |
| Recursive comparison | 6 |
| Aggregate statistics | 5 |
| CSV writing | 3 |
| Total | 20 |

Six synthetic integration test groups also passed:

- Identical checkpoints.
- Within-tolerance differences.
- Outside-tolerance differences.
- Structural mismatches.
- Existing report overwrite protection.
- Invalid input handling.

The synthetic tests were executed through temporary
Python test commands.

## 9. Experiment A versus B Numerical Results

CPU analysis job: 844035.

A total of 602 floating-point tensors were analyzed.

No additional comparison issues were reported within
the selected checkpoint fields.

| Metric | Final Model | Optimizer | Best Model |
|---|---:|---:|---:|
| Floating-point tensors | 121 | 360 | 121 |
| Tensors with differences | 120 | 240 | 120 |
| Tensors outside tolerance | 99 | 83 | 103 |
| Total values | 44,399,047 | 88,797,814 | 44,399,047 |
| Exact matches | 598,560 | 31,216 | 606,138 |
| Within tolerance | 10,298,578 | 88,782,611 | 10,333,394 |
| Outside tolerance | 34,100,469 | 15,203 | 34,065,653 |
| Exact match percentage | 1.348137 | 0.035154 | 1.365205 |
| Within tolerance percentage | 23.195493 | 99.982879 | 23.273909 |
| Outside tolerance percentage | 76.804507 | 0.017121 | 76.726091 |
| Maximum absolute difference | 4.471606e-4 | 1.114607e-5 | 4.474251e-4 |
| Mean absolute difference | 6.314875e-7 | 5.411540e-10 | 6.265221e-7 |
| RMSE | 1.013959e-6 | 5.516295e-9 | 1.005798e-6 |

Numerical equivalence was not achieved under the
predefined tolerances.

The remaining seven selected checkpoint components
passed comparison.

## 10. Backbone versus Classifier Analysis

All 121 floating-point tensors in each model state
were assigned to either the backbone or classifier.

No unclassified tensors remained.

### Parameter Distribution

| Component | Parameters | Percentage |
|---|---:|---:|
| Backbone | 3,277,243 | 7.38 |
| Classifier | 41,121,804 | 92.62 |
| Total | 44,399,047 | 100.00 |

### Final Model (Epoch 4)

| Metric | Backbone | Classifier |
|---|---:|---:|
| Total tensors | 115 | 6 |
| Exact match percentage | 17.914601 | 0.027856 |
| Within tolerance percentage | 84.875122 | 18.279874 |
| Outside tolerance percentage | 15.124878 | 81.720126 |
| Mean absolute difference | 1.585630e-7 | 6.691777e-7 |
| RMSE | 3.119764e-7 | 1.049901e-6 |
| Maximum absolute difference | 1.644064e-5 | 4.471606e-4 |

### Best Model (Epoch 3)

| Metric | Backbone | Classifier |
|---|---:|---:|
| Exact match percentage | 18.136739 | 0.028581 |
| Within tolerance percentage | 85.218215 | 18.337196 |
| Outside tolerance percentage | 14.781785 | 81.662804 |
| Mean absolute difference | 1.559978e-7 | 6.640210e-7 |
| RMSE | 3.094348e-7 | 1.041451e-6 |
| Maximum absolute difference | 1.612026e-5 | 4.474251e-4 |

The final classifier exhibited approximately 4.22 times
the mean absolute difference of the backbone.

Its outside-tolerance rate was approximately 5.40 times
that of the backbone.

## 11. Dominant Weight Tensor

The tensor with the largest maximum absolute difference
was classifier.1.weight.

| Measurement | Value |
|---|---:|
| Total weights | 40,960,000 |
| Weights outside tolerance | 33,516,497 |
| Outside tolerance percentage | 81.8274 |
| Maximum absolute difference | 4.471606e-4 |
| Mean absolute difference | 6.701732e-7 |
| RMSE | 1.050089e-6 |

This tensor contains approximately 92.25 percent of
the complete model parameters.

It accounts for approximately 98.29 percent of all
final-model values exceeding numerical tolerance.

These findings motivate investigation of a more compact
classification head but do not establish that reducing
classifier size will improve numerical reproducibility.

## 12. Computational Resource Consumption

| Resource | Measurement |
|---|---|
| Slurm job ID | 844035 |
| Partition | short-cpu |
| Compute node | c001 |
| Allocated CPU cores | 4 |
| Allocated memory | 32 GiB |
| Peak reported memory | 4163904 KiB |
| Approximate peak memory | 3.97 GiB |
| Execution time | 23 seconds |
| Slurm state | FAILED |
| Exit code | 1:0 |

The FAILED state resulted from detected numerical
differences rather than an observed execution crash.

All three CSV reports were generated successfully.

| Report | Data rows | Total lines |
|---|---:|---:|
| tensor_differences.csv | 602 | 603 |
| component_summary.csv | 10 | 11 |
| comparison_issues.csv | 0 | 1 |

## 13. Preliminary Findings

- Complete training checkpoint resumption was demonstrated.
- Experiments A and B completed four training epochs.
- Validation performance metrics matched across both runs.
- Exact parameter reproducibility was not achieved.
- Numerical equivalence within the predefined tolerances
  was not achieved.
- The classification head contains most model parameters
  and exhibits greater observed numerical differences
  than the backbone.
- Training loss differences existed before checkpoint
  resumption, suggesting that ordinary run-to-run
  variation may contribute to the observed differences.

The cause of the numerical differences has not been
established.

## 14. Limitations

- The investigation uses one dataset and one random seed.
- Training was limited to four epochs.
- Experiment C remains pending at the time of documentation.
- GPU numerical nondeterminism is a hypothesis, not a
  confirmed explanation.
- Aggregate validation metric agreement does not establish
  prediction-level equivalence.
- Parameter magnitudes and learning rate differences may
  influence backbone versus classifier comparisons.
- Optimizer parameter identifiers have not been mapped
  to named model parameters.
- The analyzer compares selected checkpoint fields rather
  than every possible checkpoint entry.
- Synthetic tests have not been consolidated into a
  reusable automated test suite.
- Output directory protection does not guarantee safety
  against concurrent writers.
- No additional test-set evaluation was performed.

## 15. Pending Experiments

After Experiment C completes:

1. Verify successful completion of all four epochs.
2. Compare validation histories across A, B and C.
3. Perform comprehensive A versus C checkpoint analysis.
4. Perform comprehensive B versus C checkpoint analysis.
5. Compare backbone and classifier statistics.
6. Investigate whether resumed training differences are
   comparable to independent uninterrupted-run variation.

Additional independent repetitions may be necessary
before drawing causal conclusions.

## 16. Reproducibility Files

Implementation and verification:

- finetune_main_clipper.py
- finetune_trainer_clipper.py
- training_checkpoint_clipper.py
- verify_training_checkpoint_cpu.py
- verify_physio_training.slurm
- verify_physio_checkpoint.py
- verify_physio_checkpoint.slurm
- verify_physio_resume.slurm
- verify_physio_repeat.slurm
- compare_training_checkpoints.py
- analyze_checkpoint_differences.py
- analyze_physio_checkpoints.slurm

Experiment A checkpoint:

checkpoints/physio_resume_verify_842428/uninterrupted/latest_checkpoint.pth

Experiment B checkpoint:

checkpoints/physio_resume_verify_842428/resumed/latest_checkpoint.pth

Numerical analysis reports:

checkpoints/physio_resume_verify_842428/analysis_844035/A_vs_B/

Relevant logs:

- logs/resume-verify-842428.out
- logs/checkpoint-analysis-844035.out
- logs/repeat-verify-844002.out (pending)

Previous research documentation:

experiments/physionet_mi_smoke_test.md
