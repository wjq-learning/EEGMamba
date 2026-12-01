from types import SimpleNamespace

import numpy as np
import torch

from finetune_evaluator import Evaluator as OriginalEvaluator
from finetune_evaluator_clipper import Evaluator


assert torch.cuda.is_available(), "CUDA unavailable"
torch.cuda.set_device(0)

params = SimpleNamespace(num_of_classes=4)


class DummyModel(torch.nn.Module):

    def __init__(self, require_no_grad=False):
        super().__init__()
        self.require_no_grad = require_no_grad

    def forward(self, x):
        assert not self.training, "Model is in training mode"

        if self.require_no_grad:
            assert not torch.is_grad_enabled(), \
                "Gradients are enabled during evaluation"

        return x


def make_batch(predictions, labels):
    logits = torch.nn.functional.one_hot(
        torch.tensor(predictions),
        num_classes=4
    ).float()

    return logits, torch.tensor(labels).long()


print("===== EVALUATOR VERIFICATION =====")

# Test 1: Compare original and modified metrics

batches = [
    make_batch([0, 1, 2, 3], [0, 1, 2, 3]),
    make_batch([0, 2, 2, 1], [0, 1, 2, 3])
]

model = DummyModel().cuda()

with torch.no_grad():
    original = OriginalEvaluator(
        params, batches
    ).get_metrics_for_multiclass(model)

modified = Evaluator(
    params, batches
).get_metrics_for_multiclass(model)

np.testing.assert_allclose(
    original[:3], modified[:3]
)

np.testing.assert_array_equal(
    original[3], modified[3]
)

assert np.isclose(modified[0], 0.75)

print("Original metrics:", original[:3])
print("Modified metrics:", modified[:3])
print("Metric consistency: PASSED")


# Test 2: Single-sample final batch

batches = [
    make_batch([0, 1, 2, 3], [0, 1, 2, 3]),
    make_batch([2], [2])
]

result = Evaluator(
    params, batches
).get_metrics_for_multiclass(model)

assert np.isclose(result[0], 1.0)
assert result[3].sum() == 5

print("Single-sample batch: PASSED")


# Test 3: Independent gradient protection

model = DummyModel(require_no_grad=True).cuda()
model.train()

with torch.enable_grad():
    Evaluator(
        params, batches
    ).get_metrics_for_multiclass(model)

    assert torch.is_grad_enabled()

assert not model.training

print("Gradient protection: PASSED")
print("Evaluation mode: PASSED")


# Test 4: Missing classes in evaluation data

batches = [
    make_batch([0, 1], [0, 1])
]

result = Evaluator(
    params, batches
).get_metrics_for_multiclass(model)

expected_cm = np.diag([1, 1, 0, 0])

assert result[3].shape == (4, 4)

np.testing.assert_array_equal(
    result[3], expected_cm
)

print("Confusion matrix:")
print(result[3])
print("Fixed confusion matrix dimensions: PASSED")

print("\n===== FINAL RESULT =====")
print("PASS: All evaluator verification tests completed")
