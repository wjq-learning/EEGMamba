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
| C | Independent four-epoch uninterrupted repeat | Completed |

Experiments A and B were executed under Slurm job 842428.
Experiment C was completed under Slurm job 844002 as an
independent uninterrupted control.

| Environment | Experiments A and B | Experiment C |
|---|---|---|
| Slurm job | 842428 | 844002 |
| Compute node | g050 | g052 |
| GPU | NVIDIA H100 NVL | NVIDIA H100 NVL |
| GPU memory (MiB) | 95,830 | 95,830 |
| NVIDIA driver | 610.43.02 | 610.43.02 |
| CUDA UMD version | 13.3 | 13.3 |

The recorded GPU hardware specifications and driver versions
matched, although different physical compute nodes were used.

The CUDA UMD version reported by nvidia-smi should not be
interpreted as the CUDA build version of PyTorch.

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

Experiments A, B and C produced identical recorded validation
balanced accuracy, Cohen's kappa and weighted F1 at every
completed epoch. Their recorded validation confusion matrices
and learning rate histories also matched.

The following table presents the shared validation results,
rounded to five decimal places.

| Epoch | Balanced Accuracy | Cohen's Kappa | Weighted F1 |
|---:|---:|---:|---:|
| 1 | 0.53972 | 0.38635 | 0.54057 |
| 2 | 0.52996 | 0.37333 | 0.52597 |
| 3 | 0.54030 | 0.38714 | 0.53878 |
| 4 | 0.53454 | 0.37945 | 0.53347 |

All three experiments selected epoch 3 as the best model
according to validation Cohen's kappa.

### Training Loss Comparison

| Epoch | Experiment A | Experiment B | Experiment C |
|---:|---:|---:|---:|
| 1 | 1.236563802 | 1.236563563 | 1.236563921 |
| 2 | 0.930496752 | 0.930498004 | 0.930497527 |
| 3 | 0.712395072 | 0.712396383 | 0.712397516 |
| 4 | 0.540868461 | 0.540869176 | 0.540870726 |

Training losses are rounded to nine decimal places.

Small training loss differences were observed across all
three experiments, including before the controlled
interruption of Experiment B.

Numerical variation was therefore observed even between
independent uninterrupted training runs.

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
using torch.isclose with the following reference checkpoints.

| Comparison | Compared checkpoint | Reference checkpoint |
|---|---|---|
| A versus B | A | B |
| A versus C | A | C |
| B versus C | B | C |

The tensor tolerance criterion is:

    abs(a - b) <= atol + rtol * abs(b)

Exact matches are included in the within-tolerance count.
Within-tolerance and outside-tolerance counts together
account for all analyzed floating-point values.

Scalar floating-point metadata is compared using
math.isclose, which uses a different tolerance formula.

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

Architecture-level statistics are calculated by grouping
named model tensors into backbone and classifier components.

The aggregation uses:

- Total values: sum of individual tensor value counts.
- Mean absolute difference: sum of absolute differences
  divided by the total number of values.
- RMSE: square root of the sum of squared differences
  divided by the total number of values.
- Maximum absolute difference: maximum across grouped tensors.

This parameter-weighted aggregation avoids assigning equal
weight to tensors with substantially different sizes.

Optimizer states are excluded from architecture-level
aggregation because their parameter identifiers have not
been mapped to named model parameters.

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

## 9. Three-Way Numerical Analysis Results

### Experiment A versus B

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

### Experiment A versus C

CPU analysis job: 851048.

A total of 602 floating-point tensors were analyzed.
No additional comparison issues were reported within
the selected checkpoint fields.

| Metric | Final Model | Optimizer | Best Model |
|---|---:|---:|---:|
| Floating-point tensors | 121 | 360 | 121 |
| Tensors with differences | 120 | 240 | 120 |
| Tensors outside tolerance | 100 | 86 | 101 |
| Total values | 44,399,047 | 88,797,814 | 44,399,047 |
| Exact matches | 595,642 | 31,180 | 603,081 |
| Within tolerance | 9,909,550 | 88,783,377 | 9,970,366 |
| Outside tolerance | 34,489,497 | 14,437 | 34,428,681 |
| Exact match percentage | 1.341565 | 0.035113 | 1.358320 |
| Within tolerance percentage | 22.319285 | 99.983742 | 22.456261 |
| Outside tolerance percentage | 77.680715 | 0.016258 | 77.543739 |
| Maximum absolute difference | 5.328585e-4 | 8.221716e-6 | 5.327994e-4 |
| Mean absolute difference | 6.716216e-7 | 5.525864e-10 | 6.667559e-7 |
| RMSE | 1.041078e-6 | 5.687364e-9 | 1.034683e-6 |

Numerical equivalence was not achieved despite both
experiments using uninterrupted training.

The remaining seven selected checkpoint components
passed comparison.

### Experiment B versus C

CPU analysis job: 851055.

A total of 602 floating-point tensors were analyzed.
No additional comparison issues were reported within
the selected checkpoint fields.

| Metric | Final Model | Optimizer | Best Model |
|---|---:|---:|---:|
| Floating-point tensors | 121 | 360 | 121 |
| Tensors with differences | 120 | 240 | 120 |
| Tensors outside tolerance | 98 | 85 | 96 |
| Total values | 44,399,047 | 88,797,814 | 44,399,047 |
| Exact matches | 600,029 | 29,139 | 608,259 |
| Within tolerance | 10,130,366 | 88,781,064 | 10,238,885 |
| Outside tolerance | 34,268,681 | 16,750 | 34,160,162 |
| Exact match percentage | 1.351446 | 0.032815 | 1.369982 |
| Within tolerance percentage | 22.816629 | 99.981137 | 23.061047 |
| Outside tolerance percentage | 77.183371 | 0.018863 | 76.938953 |
| Maximum absolute difference | 5.331910e-4 | 1.470558e-5 | 5.332287e-4 |
| Mean absolute difference | 6.475118e-7 | 6.161289e-10 | 6.405111e-7 |
| RMSE | 1.023934e-6 | 6.131970e-9 | 1.015525e-6 |

Numerical equivalence was not achieved under the
predefined tolerances.

The remaining seven selected checkpoint components
passed comparison.

### Cross-Experiment Interpretation

All three pairwise comparisons reported numerical
differences in the final model, optimizer and best model.

| Checkpoint component | A versus B | A versus C | B versus C |
|---|---|---|---|
| model_state_dict | FAIL | FAIL | FAIL |
| optimizer_state_dict | FAIL | FAIL | FAIL |
| best_model_state_dict | FAIL | FAIL | FAIL |
| scheduler_state_dict | PASS | PASS | PASS |
| best_epoch | PASS | PASS | PASS |
| best_acc | PASS | PASS | PASS |
| best_kappa | PASS | PASS | PASS |
| best_f1 | PASS | PASS | PASS |
| best_cm | PASS | PASS | PASS |
| rng_state | PASS | PASS | PASS |

The independent uninterrupted comparison (A versus C)
exhibited approximately 6.36 percent greater final-model
mean absolute difference than the uninterrupted versus
resumed comparison (A versus B).

For the best model, the corresponding increase was
approximately 6.42 percent.

The numerical differences observed after checkpoint
resumption were therefore comparable in magnitude to
those observed between independent uninterrupted runs.

However, one independent repeat is insufficient to
establish that checkpoint resumption introduces no
additional numerical variation.

The experiments also do not isolate the effects of
GPU nondeterminism or different physical compute nodes.

Across all three comparisons, 1,806 floating-point
tensor comparisons were performed, representing
602 tensors per checkpoint pair.

For checkpoint components without analyzed floating-point
tensors, percentage statistics are not meaningful.
Their comparison status is determined by the applicable
structural and metadata checks.

## 10. Backbone versus Classifier Analysis

All 121 floating-point tensors in each model state
were assigned to either the backbone or classifier.

This analysis was performed for the final and best
model states across all three checkpoint comparisons.

All six architecture-level consistency checks passed.
No unclassified tensors remained.

The backbone contains 115 tensors, while the classifier
contains six tensors.

### Parameter Distribution

| Component | Parameters | Percentage |
|---|---:|---:|
| Backbone | 3,277,243 | 7.38 |
| Classifier | 41,121,804 | 92.62 |
| Total | 44,399,047 | 100.00 |

### Experiment A versus B: Final Model (Epoch 4)

| Metric | Backbone | Classifier |
|---|---:|---:|
| Total tensors | 115 | 6 |
| Exact match percentage | 17.914601 | 0.027856 |
| Within tolerance percentage | 84.875122 | 18.279874 |
| Outside tolerance percentage | 15.124878 | 81.720126 |
| Mean absolute difference | 1.585630e-7 | 6.691777e-7 |
| RMSE | 3.119764e-7 | 1.049901e-6 |
| Maximum absolute difference | 1.644064e-5 | 4.471606e-4 |

### Experiment A versus B: Best Model (Epoch 3)

| Metric | Backbone | Classifier |
|---|---:|---:|
| Exact match percentage | 18.136739 | 0.028581 |
| Within tolerance percentage | 85.218215 | 18.337196 |
| Outside tolerance percentage | 14.781785 | 81.662804 |
| Mean absolute difference | 1.559978e-7 | 6.640210e-7 |
| RMSE | 3.094348e-7 | 1.041451e-6 |
| Maximum absolute difference | 1.612026e-5 | 4.474251e-4 |

For A versus B, the final classifier exhibited
approximately 4.22 times the mean absolute difference
of the backbone.

Its outside-tolerance rate was approximately 5.40 times
that of the backbone.

### Experiment A versus C: Final Model (Epoch 4)

| Metric | Backbone | Classifier |
|---|---:|---:|
| Total tensors | 115 | 6 |
| Exact match percentage | 17.830902 | 0.027431 |
| Within tolerance percentage | 83.186264 | 17.468431 |
| Outside tolerance percentage | 16.813736 | 82.531569 |
| Mean absolute difference | 1.759484e-7 | 7.111247e-7 |
| RMSE | 3.893432e-7 | 1.076170e-6 |
| Maximum absolute difference | 4.702527e-5 | 5.328585e-4 |

### Experiment A versus C: Best Model (Epoch 3)

| Metric | Backbone | Classifier |
|---|---:|---:|
| Exact match percentage | 18.056519 | 0.027540 |
| Within tolerance percentage | 83.567499 | 17.585941 |
| Outside tolerance percentage | 16.432501 | 82.414059 |
| Mean absolute difference | 1.731177e-7 | 7.060969e-7 |
| RMSE | 3.871715e-7 | 1.069553e-6 |
| Maximum absolute difference | 4.611164e-5 | 5.327994e-4 |

### Experiment B versus C: Final Model (Epoch 4)

| Metric | Backbone | Classifier |
|---|---:|---:|
| Total tensors | 115 | 6 |
| Exact match percentage | 17.959822 | 0.027825 |
| Within tolerance percentage | 84.367592 | 17.911264 |
| Outside tolerance percentage | 15.632408 | 82.088736 |
| Mean absolute difference | 1.670001e-7 | 6.858066e-7 |
| RMSE | 4.146259e-7 | 1.057496e-6 |
| Maximum absolute difference | 6.346591e-5 | 5.331910e-4 |

### Experiment B versus C: Best Model (Epoch 3)

| Metric | Backbone | Classifier |
|---|---:|---:|
| Exact match percentage | 18.203258 | 0.028437 |
| Within tolerance percentage | 84.855594 | 18.136269 |
| Outside tolerance percentage | 15.144406 | 81.863731 |
| Mean absolute difference | 1.630330e-7 | 6.785642e-7 |
| RMSE | 4.103013e-7 | 1.048839e-6 |
| Maximum absolute difference | 6.223191e-5 | 5.332287e-4 |

### Cross-Experiment Architecture Comparison

| Comparison | Model state | Classifier-to-backbone MAE ratio |
|---|---|---:|
| A versus B | Final | 4.22 |
| A versus B | Best | 4.26 |
| A versus C | Final | 4.04 |
| A versus C | Best | 4.08 |
| B versus C | Final | 4.11 |
| B versus C | Best | 4.16 |

Across all six comparisons, the classifier exhibited:

- Greater mean absolute differences.
- Greater root mean squared errors.
- Greater maximum absolute differences.
- Higher proportions of values outside tolerance.

The classifier contains approximately 12.55 times as
many parameters as the backbone.

However, the higher parameter-weighted mean absolute
difference indicates that the observed architectural
difference is not limited to the classifier having
more parameters.

Parameter magnitudes, initialization, architectural
operations and different learning rates may influence
these observations.

The classifier initially uses a learning rate five
times that of the backbone under the current
multi-learning-rate configuration.

These findings establish a consistent empirical
pattern across the observed experiments, but do not
establish classifier size as the cause of the
numerical differences.

## 11. Dominant Weight Tensor

The tensor classifier.1.weight consistently exhibited
the largest maximum absolute difference in all six
model-state comparisons.

### Tensor Architecture

The current classification head maps 51,200 flattened
features to 800 hidden units, followed by layers mapping
800 to 200 and 200 to four output classes.

| Measurement | Value |
|---|---:|
| Input features | 51,200 |
| Output features | 800 |
| Total weights | 40,960,000 |
| Percentage of complete model parameters | 92.25 |
| Percentage of classifier parameters | 99.61 |

### Cross-Experiment Tensor Results

| Comparison | Model state | Outside tolerance | Outside tolerance (%) | Maximum absolute difference | MAE | RMSE | Contribution to model outside tolerance (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| A versus B | Final | 33,516,497 | 81.827385 | 4.471606e-04 | 6.701732e-07 | 1.050089e-06 | 98.287496 |
| A versus B | Best | 33,494,850 | 81.774536 | 4.474251e-04 | 6.650542e-07 | 1.041664e-06 | 98.324403 |
| A versus C | Final | 33,854,459 | 82.652488 | 5.328585e-04 | 7.124160e-07 | 1.077049e-06 | 98.158750 |
| A versus C | Best | 33,808,671 | 82.540701 | 5.327994e-04 | 7.074248e-07 | 1.070452e-06 | 98.199147 |
| B versus C | Final | 33,669,729 | 82.201487 | 5.331910e-04 | 6.869111e-07 | 1.057990e-06 | 98.252188 |
| B versus C | Best | 33,579,344 | 81.980820 | 5.332287e-04 | 6.796978e-07 | 1.049352e-06 | 98.299721 |

All six tensor comparisons contained 40,960,000 values.

The contribution percentage is calculated by dividing
the tensor's outside-tolerance count by the corresponding
complete model state's outside-tolerance count.

Across the six comparisons, this single tensor accounted
for between 98.16 and
98.32 percent of all model-state
values exceeding numerical tolerance.

Its maximum absolute difference matched the corresponding
complete model state's maximum absolute difference in
every comparison.

These observations identify classifier.1.weight as the
dominant contributor to the total number of model values
outside numerical tolerance.

However, its large contribution is partly explained by
its exceptionally large parameter count.

These findings motivate investigation of more compact
classification heads but do not establish that reducing
classifier size will improve numerical reproducibility
or preserve classification performance.

## 12. Computational Resource Consumption

All three comprehensive checkpoint comparisons were
performed using CPU-only Slurm jobs.

### Slurm Resource Measurements

| Resource | A versus B | A versus C | B versus C |
|---|---:|---:|---:|
| Slurm job ID | 844035 | 851048 | 851055 |
| Partition | short-cpu | short-cpu | short-cpu |
| Compute node | c001 | c001 | c001 |
| Allocated CPU cores | 4 | 4 | 4 |
| Requested memory | 32 GiB | 32 GiB | 32 GiB |
| Reported batch MaxRSS (KiB) | 4,163,904 | 3,995,156 | 3,249,392 |
| Approximate MaxRSS (GiB) | 3.97 | 3.81 | 3.10 |
| Execution time (seconds) | 23 | 90 | 74 |
| Slurm state | FAILED | FAILED | FAILED |
| Exit code | 1:0 | 1:0 | 1:0 |

All three jobs returned exit code 1 because numerical
equivalence was not achieved under the predefined
tolerances.

The FAILED states therefore reflect the numerical
comparison outcome rather than an observed execution
crash.

All expected CSV reports were generated successfully.

### Report Completeness

The line counts of all nine CSV reports were verified
using the wc -l command.

| Report | A versus B | A versus C | B versus C |
|---|---:|---:|---:|
| tensor_differences.csv | 603 | 603 | 603 |
| component_summary.csv | 11 | 11 | 11 |
| comparison_issues.csv | 1 | 1 | 1 |
| Total lines | 615 | 615 | 615 |

Each CSV report contains one header line.

Across the three comparisons, the reports contain:

- 1,806 floating-point tensor comparison records.
- 30 checkpoint component summary records.
- Zero additional comparison issue records.
- Nine CSV files containing 1,845 total lines,
  including headers.

The absence of additional comparison issue records
does not establish floating-point numerical equivalence.

### Resource Utilization Observations

The reported batch MaxRSS measurements ranged from
approximately 3.10 to 3.97 GiB, compared with a
requested memory allocation of 32 GiB per job.

These measurements suggest that smaller memory
allocations may be sufficient for future comparisons
of checkpoints with similar characteristics.

However, Slurm MaxRSS is a reported accounting
measurement and does not necessarily capture every
transient memory allocation or aggregate job memory peak.

A smaller memory allocation has not been tested.
The existing resource configuration remains unchanged.

The observed execution times ranged from 23 to 90
seconds. These measurements do not constitute a
controlled performance benchmark.

Potential influences include filesystem caching,
storage access, system load and differences in
execution conditions.

## 13. Consolidated Experimental Findings

### Checkpoint Resumption

- Functional training checkpoint resumption was demonstrated.
- Experiment B successfully resumed after epoch 2 and
  completed the remaining two epochs.
- All three experiments completed four training epochs.
- Scheduler state, best-epoch selection, best validation
  metrics, best confusion matrix and recorded RNG state
  passed all three comprehensive checkpoint comparisons.

### Validation Performance

- All three experiments produced identical recorded
  validation balanced accuracy, Cohen's kappa and
  weighted F1 scores across all four epochs.
- Recorded validation confusion matrices also matched.
- All three experiments selected epoch 3 as the best
  model based on validation Cohen's kappa.
- Training losses differed slightly across the runs.

Agreement in aggregate validation metrics does not
establish identical predictions or model parameters.

### Numerical Reproducibility

- Exact parameter reproducibility was not achieved.
- Numerical equivalence under the predefined tolerances
  was not achieved in any of the three comparisons.
- Final model, optimizer and best model states failed
  numerical comparison in all three checkpoint pairs.
- The remaining seven selected checkpoint components
  passed comparison.
- No additional structural or metadata comparison
  issues were reported by the comprehensive analyzer.

Numerical differences were observed before checkpoint
resumption and between independent uninterrupted runs.

The independent uninterrupted comparison exhibited
approximately 6.36 percent greater final-model MAE
and 6.42 percent greater best-model MAE than the
uninterrupted versus resumed comparison.

These observations indicate that numerical variation
is not exclusive to checkpoint resumption.

However, the experiments do not establish that
checkpoint resumption introduces no additional
numerical variation.

### Architectural Findings

- The backbone contains 3,277,243 parameters,
  representing approximately 7.38 percent of the model.
- The classifier contains 41,121,804 parameters,
  representing approximately 92.62 percent of the model.
- Across all six model-state comparisons, classifier
  MAE was approximately 4.04 to 4.26 times greater
  than backbone MAE.
- The classifier consistently exhibited greater RMSE,
  maximum absolute differences and outside-tolerance
  percentages than the backbone.
- The tensor classifier.1.weight contains 40,960,000
  weights, approximately 92.25 percent of all model
  parameters.
- This tensor accounted for approximately 98.16 to
  98.32 percent of model-state values outside tolerance.

These findings motivate investigation of more compact
classification heads.

They do not establish classifier size as the cause
of numerical differences or demonstrate that a
smaller classifier would improve reproducibility.

### Overall Conclusion

Functional checkpoint resumption and agreement in
recorded validation performance were demonstrated
under the investigated training configuration.

Exact and tolerance-based checkpoint numerical
reproducibility were not demonstrated.

The independent uninterrupted experiment provides
evidence that ordinary run-to-run numerical variation
may contribute to the differences observed after
checkpoint resumption.

The underlying cause of the numerical variation
remains unconfirmed.

## 14. Limitations

### Experimental Scope

- The investigation uses one downstream dataset
  and one random seed.
- Training was limited to four epochs.
- Only three training runs were investigated.
- The three pairwise comparisons are not statistically
  independent because they share training runs.
- Only one additional independent uninterrupted
  experiment was performed.
- No additional test-set evaluation was performed.

### Numerical Reproducibility

- Experiments A and B ran on compute node g050,
  while Experiment C ran on g052.
- The same reported GPU model and driver version do
  not guarantee identical execution conditions.
- Execution-time software package versions were
  not independently recorded for every training run.
- GPU numerical nondeterminism remains a hypothesis,
  not a confirmed explanation.
- The experiment design does not isolate the numerical
  effect of checkpoint resumption from ordinary
  run-to-run variation.
- Aggregate validation metric agreement does not
  establish prediction-level or logit-level equivalence.
- Numerical conclusions depend on the selected
  absolute and relative tolerances.

### Architectural Analysis

- Parameter magnitudes, initialization, architectural
  operations and learning rates may influence
  backbone versus classifier comparisons.
- The classifier and backbone use different initial
  learning rates.
- A causal relationship between classifier size
  and numerical variation has not been established.
- Alternative classification heads have not yet
  been implemented or evaluated.

### Implementation and Verification

- Optimizer parameter identifiers have not been
  mapped to named model parameters.
- The analyzer compares selected checkpoint fields
  rather than every possible checkpoint entry.
- Floating-point tensor and scalar comparisons use
  different tolerance formulas.
- Synthetic tests have not been consolidated into
  a reusable automated test suite.
- Output directory protection does not guarantee
  safety against concurrent writers.
- Reported Slurm MaxRSS does not necessarily capture
  every transient or aggregate memory peak.
- Resource measurements were not collected as part
  of a controlled performance benchmark.

## 15. Future Research Directions

The following experiments are proposed future work.
They have not yet been completed.

### 15.1. Controlled Checkpoint Reproducibility

1. Perform additional independent uninterrupted
   and resumed training repetitions.
2. Repeat experiments across multiple random seeds.
3. Control GPU model, physical compute node and
   software environment where practical.
4. Record software versions and deterministic
   execution settings for every experiment.
5. Investigate continuation from a shared checkpoint
   to better isolate checkpoint restoration effects.
6. Compare validation predictions and logits in
   addition to aggregate performance metrics.
7. Investigate sensitivity to numerical tolerances.

### 15.2. Lightweight Classification Heads

Investigate alternative classification heads that
reduce the parameter count associated with the
current flattened representation.

Potential approaches include:

- Mean pooling followed by a compact classifier.
- Temporal or spatial pooling.
- Learnable attention-based pooling.
- Smaller fully connected classification layers.

Compare candidate architectures using:

- Total and trainable parameter counts.
- Balanced accuracy.
- Cohen's kappa.
- Weighted F1 score.
- Training and inference resource requirements.
- Numerical reproducibility across repeated runs.

The objective is to determine whether more compact
classification heads can reduce computational costs
while maintaining acceptable classification performance.

Any effect on numerical reproducibility must be
established experimentally.

### 15.3. Extended Training Baselines

1. Establish a longer-training baseline using the
   existing EEGMamba architecture.
2. Repeat the baseline across multiple random seeds.
3. Preserve subject-independent training, validation
   and test partitions.
4. Use validation performance for model selection.
5. Reserve the held-out test partition for evaluation
   under a predefined experimental protocol.

### 15.4. Data-Efficient Transfer Learning

Potential investigations include:

- Pretrained versus randomly initialized models.
- Frozen versus fully fine-tuned backbones.
- Parameter-efficient fine-tuning approaches.
- Reduced numbers of training subjects.

These experiments should use consistent evaluation
protocols and controlled comparisons.

### 15.5. Engineering Improvements

- Consolidate synthetic verification tests into
  a reusable automated test suite.
- Map optimizer state identifiers to named model
  parameters.
- Improve checkpoint and report provenance tracking.
- Investigate stronger output directory safeguards.
- Evaluate smaller CPU memory allocations for
  checkpoint analysis jobs.

These research directions are motivated by the
current experimental findings but require additional
implementation, verification and evaluation.

## 16. Reproducibility Files

All paths below are relative to the EEGMamba repository
root unless otherwise specified.

### Implementation and Verification

- `finetune_main_clipper.py`
- `finetune_trainer_clipper.py`
- `training_checkpoint_clipper.py`
- `verify_training_checkpoint_cpu.py`
- `verify_physio_training.slurm`
- `verify_physio_checkpoint.py`
- `verify_physio_checkpoint.slurm`
- `verify_physio_resume.slurm`
- `verify_physio_repeat.slurm`
- `compare_training_checkpoints.py`
- `analyze_checkpoint_differences.py`
- `analyze_physio_checkpoints.slurm`
- `analyze_physio_pair.slurm`

### Training Experiment Artifacts

#### Experiment A

- `checkpoints/physio_resume_verify_842428/uninterrupted/latest_checkpoint.pth`
- `checkpoints/physio_resume_verify_842428/uninterrupted/best_model.pth`
- `checkpoints/physio_resume_verify_842428/uninterrupted/training_metrics.csv`

#### Experiment B

- `checkpoints/physio_resume_verify_842428/resumed/latest_checkpoint.pth`
- `checkpoints/physio_resume_verify_842428/resumed/best_model.pth`
- `checkpoints/physio_resume_verify_842428/resumed/training_metrics.csv`

#### Experiment C

- `checkpoints/physio_repeat_verify_844002/uninterrupted/latest_checkpoint.pth`
- `checkpoints/physio_repeat_verify_844002/uninterrupted/best_model.pth`
- `checkpoints/physio_repeat_verify_844002/uninterrupted/training_metrics.csv`

### Numerical Analysis Reports

#### A versus B

- `checkpoints/physio_resume_verify_842428/analysis_844035/A_vs_B/tensor_differences.csv`
- `checkpoints/physio_resume_verify_842428/analysis_844035/A_vs_B/component_summary.csv`
- `checkpoints/physio_resume_verify_842428/analysis_844035/A_vs_B/comparison_issues.csv`

#### A versus C

- `checkpoints/pair_analysis_851048/A_vs_C/tensor_differences.csv`
- `checkpoints/pair_analysis_851048/A_vs_C/component_summary.csv`
- `checkpoints/pair_analysis_851048/A_vs_C/comparison_issues.csv`

#### B versus C

- `checkpoints/pair_analysis_851055/B_vs_C/tensor_differences.csv`
- `checkpoints/pair_analysis_851055/B_vs_C/component_summary.csv`
- `checkpoints/pair_analysis_851055/B_vs_C/comparison_issues.csv`

### Relevant Slurm Logs

- `logs/resume-verify-842428.out`
- `logs/repeat-verify-844002.out`
- `logs/checkpoint-analysis-844035.out`
- `logs/pair-analysis-851048.out`
- `logs/pair-analysis-851055.out`

### Previous Research Documentation

- `experiments/physionet_mi_smoke_test.md`

### Artifact Availability

Checkpoint files, generated numerical reports and
Slurm logs are stored in the Clipper working
environment.

The checkpoints and logs directories are excluded
from Git version control under the current repository
configuration.

Consequently, cloning the repository alone does not
retrieve these generated experimental artifacts.

The implementation scripts and research documentation
provide the procedures and references needed to
reproduce the experiments.

The existence of all files referenced in this section
was checked before the documentation was updated.
