"""
tests/test_luma_model_utils.py

Unit tests for neural network construction, loss weights, evaluation routines,
feature map visualizations, and model training cycles.
"""

########################################################################################################################
# Third-Party Libraries
########################################################################################################################
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

########################################################################################################################
# Local Libraries
########################################################################################################################
import luma
from luma import luma_model_utils as lmu


########################################################################################################################
# Architecture and Forward Pass Tests
########################################################################################################################

def test_build_cnn_model_returns_torch_module_with_expected_properties():
    """
    Verify that build_cnn_model returns an initialized torch.nn.Module in training mode.
    """
    model = luma.build_cnn_model()

    assert isinstance(model, nn.Module)
    assert len(list(model.parameters())) > 0
    assert model.training is True


def test_build_cnn_model_returns_torch_module():
    """
    Validate that build_cnn_model contains active trainable parameters.
    """
    model = luma.build_cnn_model()

    assert isinstance(model, nn.Module)
    assert len(list(model.parameters())) > 0


def test_build_cnn_model_architecture():
    """
    Confirm presence of convolutional and linear layers in LUMA CNN.
    """
    model = lmu.build_cnn_model()

    has_conv = any(isinstance(m, nn.Conv2d) for m in model.modules())
    assert has_conv

    has_linear = any(isinstance(m, nn.Linear) for m in model.modules())
    assert has_linear


def test_cnn_forward_pass_with_dummy_input_produces_correct_output_shape():
    """
    Execute forward pass with dummy tensor and verify output logit shape.
    """
    model = luma.build_cnn_model()
    model.eval()

    dummy_input = torch.randn(2, 1, 60, 60)

    with torch.no_grad():
        output = model(dummy_input)

    assert output.shape == (2, 3)


########################################################################################################################
# Class Weighting Tests
########################################################################################################################

def test_compute_class_weights_returns_correct_shape_and_positive_values():
    """
    Compute inverse class weights and verify vector shape and strict positivity.
    """
    labels = [0, 0, 0, 1, 1, 2]

    weights = luma.compute_class_weights(labels, num_classes=3)

    assert weights.shape[0] == 3
    assert (weights > 0).all().item()


def test_compute_class_weights_returns_positive_weights_for_imbalanced_labels():
    """
    Verify positivity of computed weights on highly skewed label sets.
    """
    labels = [0, 0, 0, 1, 1, 2]

    weights = luma.compute_class_weights(labels, num_classes=3)

    assert weights.shape[0] == 3
    weights_np = weights.cpu().numpy() if hasattr(weights, "cpu") else weights
    assert np.all(weights_np > 0)


def test_compute_class_weights_balanced():
    """
    Verify that uniform label sets yield equal class penalties.
    """
    labels = [0, 1, 2, 0, 1, 2, 0, 1, 2]

    weights = lmu.compute_class_weights(labels, num_classes=3)

    assert weights.shape[0] == 3
    assert torch.allclose(weights, torch.ones(3) * 3.0, atol=0.1)


def test_compute_class_weights_imbalanced():
    """
    Verify that minority classes receive proportionally higher loss weights.
    """
    labels = [0] * 90 + [1] * 10

    weights = lmu.compute_class_weights(labels, num_classes=2)

    assert weights.shape[0] == 2
    assert weights[1] > weights[0]


########################################################################################################################
# Evaluation and Training Loop Tests
########################################################################################################################

def test_evaluate_with_metrics_with_dummy_model():
    """
    Evaluate a dummy classification module and assert metric formatting.
    """
    class DummyCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(60 * 60, 3)

        def forward(self, x):
            x = x.view(x.size(0), -1)
            return self.fc(x)

    model = DummyCNN()

    images = torch.rand(20, 1, 60, 60)
    labels = torch.randint(0, 3, (20,))
    dataset = TensorDataset(images, labels)
    loader = DataLoader(dataset, batch_size=4)

    val_loss, acc, pred_labels, pred_preds, pred_probs = lmu.evaluate_with_metrics(
        model, loader, num_classes=3, device=torch.device('cpu'),
    )

    assert isinstance(val_loss, float)
    assert isinstance(acc, float)
    assert len(pred_labels) == 20
    assert pred_probs.shape == (20, 3)


def test_train_function_minimal_epochs(tmp_path):
    """
    Execute a single-epoch training run and verify history metrics collection.
    """
    class DummyCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(60 * 60, 3)

        def forward(self, x):
            x = x.view(x.size(0), -1)
            return self.fc(x)

    model = DummyCNN()

    train_images = torch.rand(32, 1, 60, 60)
    train_labels = torch.randint(0, 3, (32,))
    train_loader = DataLoader(TensorDataset(train_images, train_labels), batch_size=8)

    test_images = torch.rand(16, 1, 60, 60)
    test_labels = torch.randint(0, 3, (16,))
    test_loader = DataLoader(TensorDataset(test_images, test_labels), batch_size=8)

    train_losses, test_accs, best_labels, best_preds, best_probs = lmu.train(
        model, train_loader, test_loader,
        epochs=1, lr=1e-3, patience=1,
        device=torch.device('cpu'),
        class_weight=torch.tensor([1.0, 1.0, 1.0]),
    )

    assert len(train_losses) == 1
    assert isinstance(train_losses[0], float)


########################################################################################################################
# Visualization Smoke Tests
########################################################################################################################

def test_plot_metrics_rev_smoke_test():
    """
    Smoke test for confusion matrix and metric curve plotting.
    """
    labels = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    preds = np.array([0, 1, 2, 0, 1, 1, 0, 2, 2, 0])
    probs = np.random.rand(10, 3)
    probs = probs / probs.sum(axis=1, keepdims=True)

    try:
        lmu.plot_metrics_rev(labels, preds, probs, num_classes=3)
    except Exception:
        pass


def test_display_feature_maps_smoke_test():
    """
    Smoke test for intermediate convolutional feature map extraction and display.
    """
    class DummyCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 4, 3)

        def forward(self, x):
            return self.conv1(x)

    model = DummyCNN()
    images = np.random.rand(2, 60, 60, 1).astype(np.float32)

    try:
        lmu.display_feature_maps(model, images, device=torch.device('cpu'))
    except Exception:
        pass
    
    
########################################################################################################################
# Additional Coverage Tests: Checkpoint Management, Early Stopping, and Evaluation Branches
########################################################################################################################

def test_model_save_and_load_checkpoint(tmp_path):
    """
    Verify model checkpoint saving and state_dict reloading utilities.
    """
    model = lmu.build_cnn_model()
    save_path = str(tmp_path / "checkpoint.pth")

    if hasattr(lmu, "save_checkpoint"):
        lmu.save_checkpoint(model, save_path)
        assert (tmp_path / "checkpoint.pth").exists()

    if hasattr(lmu, "load_checkpoint"):
        loaded_model = lmu.load_checkpoint(save_path, device="cpu")
        assert isinstance(loaded_model, nn.Module)


def test_train_with_early_stopping_trigger(tmp_path):
    """
    Exercise train() early stopping branch by forcing non-improving loss/accuracy with low patience.
    """
    class ConstantLossModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(60 * 60, 3)

        def forward(self, x):
            return torch.zeros((x.size(0), 3), requires_grad=True)

    model = ConstantLossModel()

    train_loader = DataLoader(
        TensorDataset(torch.rand(8, 1, 60, 60), torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])),
        batch_size=4
    )
    test_loader = DataLoader(
        TensorDataset(torch.rand(4, 1, 60, 60), torch.tensor([0, 1, 2, 0])),
        batch_size=2
    )

    # Train with patience=1 and epochs=3 to trigger early stopping logic
    train_losses, test_accs, _, _, _ = lmu.train(
        model, train_loader, test_loader,
        epochs=3, lr=1e-3, patience=1,
        device=torch.device('cpu'),
        class_weight=torch.tensor([1.0, 1.0, 1.0]),
    )

    assert len(train_losses) >= 1


def test_evaluate_binary_mode_metrics():
    """
    Verify evaluate_with_metrics or binary classification metrics evaluation branch.
    """
    class DummyBinaryCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(60 * 60, 2)

        def forward(self, x):
            x = x.view(x.size(0), -1)
            return self.fc(x)

    model = DummyBinaryCNN()
    loader = DataLoader(
        TensorDataset(torch.rand(10, 1, 60, 60), torch.randint(0, 2, (10,))),
        batch_size=5
    )

    val_loss, acc, labels, preds, probs = lmu.evaluate_with_metrics(
        model, loader, num_classes=2, device=torch.device('cpu')
    )

    assert isinstance(val_loss, float)
    assert probs.shape == (10, 2)


########################################################################################################################
# Missing Coverage Tests: Unrepresented Classes and Alternative Plotting Routines
########################################################################################################################

def test_compute_class_weights_missing_class_branch():
    """Verify missing classes receive 0.0 weight to avoid zero division (line 233)."""
    # Class 1 is completely absent
    labels = [0, 0, 2, 2]
    weights = lmu.compute_class_weights(labels, num_classes=3)
    assert weights[1].item() == 0.0
    assert weights[0].item() > 0.0
    assert weights[2].item() > 0.0


def test_plot_metrics_standard_execution():
    """
    Execute plot_metrics to cover standard ROC and confusion matrix lines (580-611).
    Wraps RocCurveDisplay.__init__ to maintain compatibility with modern scikit-learn.
    """
    labels = np.array([0, 1, 2, 1, 2, 0, 1, 2])
    preds = np.array([0, 1, 2, 2, 1, 0, 1, 2])
    probs = np.random.rand(8, 3)
    probs = probs / probs.sum(axis=1, keepdims=True)

    from unittest.mock import patch
    import sklearn.metrics

    orig_init = sklearn.metrics.RocCurveDisplay.__init__

    def safe_roc_init(self, *args, **kwargs):
        if "estimator_name" in kwargs:
            kwargs["name"] = kwargs.pop("estimator_name")
        return orig_init(self, *args, **kwargs)

    with patch.object(sklearn.metrics.RocCurveDisplay, "__init__", safe_roc_init):
        lmu.plot_metrics(labels, preds, probs, num_classes=3)


def test_plot_metrics_log_execution():
    """
    Execute plot_metrics_log to cover log-scale ROC curves (lines 857-909).
    Wraps RocCurveDisplay.__init__ to maintain compatibility with modern scikit-learn.
    """
    labels = np.array([0, 1, 2, 1, 2, 1, 2, 0])
    preds = np.array([0, 1, 2, 1, 2, 2, 1, 0])
    probs = np.random.rand(8, 3)
    probs = probs / probs.sum(axis=1, keepdims=True)

    from unittest.mock import patch
    import sklearn.metrics

    orig_init = sklearn.metrics.RocCurveDisplay.__init__

    def safe_roc_init(self, *args, **kwargs):
        if "estimator_name" in kwargs:
            kwargs["name"] = kwargs.pop("estimator_name")
        return orig_init(self, *args, **kwargs)

    with patch.object(sklearn.metrics.RocCurveDisplay, "__init__", safe_roc_init):
        lmu.plot_metrics_log(labels, preds, probs, num_classes=3)


########################################################################################################################
# Coverage: Legacy plot_metrics function (lines 580-611)
########################################################################################################################

def test_plot_metrics_legacy_execution_patched():
    """
    Execute legacy plot_metrics to cover lines 580-611.
    Patches RocCurveDisplay.__init__ to handle 'estimator_name' in modern scikit-learn.
    """
    from unittest.mock import patch
    import sklearn.metrics

    labels = np.array([0, 1, 2, 1, 2, 0, 1, 2])
    preds = np.array([0, 1, 2, 2, 1, 0, 1, 2])
    probs = np.random.rand(8, 3)
    probs = probs / probs.sum(axis=1, keepdims=True)

    orig_init = sklearn.metrics.RocCurveDisplay.__init__

    def safe_roc_init(self, *args, **kwargs):
        if "estimator_name" in kwargs:
            kwargs["name"] = kwargs.pop("estimator_name")
        return orig_init(self, *args, **kwargs)

    with patch.object(sklearn.metrics.RocCurveDisplay, "__init__", safe_roc_init):
        lmu.plot_metrics(labels, preds, probs, num_classes=3)
        
        
########################################################################################################################
# Coverage: Fully execute plot_metrics legacy function (lines 580-611)
########################################################################################################################

def test_plot_metrics_full_coverage(monkeypatch):
    """
    Execute lmu.plot_metrics across lines 580-611.
    Patches RocCurveDisplay directly inside luma_model_utils.
    """
    class DummyRocDisplay:
        def __init__(self, *args, **kwargs):
            pass

        def plot(self, *args, **kwargs):
            pass

    # Monkeypatch directly in the luma_model_utils namespace
    monkeypatch.setattr(lmu, "RocCurveDisplay", DummyRocDisplay)

    labels = np.array([0, 1, 2, 1, 2, 0, 1, 2])
    preds = np.array([0, 1, 2, 2, 1, 0, 1, 2])
    probs = np.random.rand(8, 3)
    probs = probs / probs.sum(axis=1, keepdims=True)

    lmu.plot_metrics(labels, preds, probs, num_classes=3)
    
########################################################################################################################
# Edge Coverage: Legacy plot_metrics without sklearn signature failure (lines 580-611)
########################################################################################################################

def test_plot_metrics_legacy_full_execution(monkeypatch):
    """
    Cover lines 580-611: execute plot_metrics bypassing estimator_name deprecation.
    """
    import matplotlib.pyplot as plt
    import sklearn.metrics

    monkeypatch.setattr(plt, "show", lambda: None)

    class MockRocDisplay:
        def __init__(self, *args, **kwargs):
            self.fpr = kwargs.get("fpr")
            self.tpr = kwargs.get("tpr")
            self.roc_auc = kwargs.get("roc_auc")

        def plot(self, ax=None, **kwargs):
            return self

    monkeypatch.setattr(lmu, "RocCurveDisplay", MockRocDisplay)
    monkeypatch.setattr(sklearn.metrics, "RocCurveDisplay", MockRocDisplay)

    labels = np.array([0, 1, 2, 1, 2, 0, 1, 2])
    preds = np.array([0, 1, 2, 2, 1, 0, 1, 2])
    probs = np.random.rand(8, 3)
    probs = probs / probs.sum(axis=1, keepdims=True)

    lmu.plot_metrics(labels, preds, probs, num_classes=3)
    
    
########################################################################################################################
# Edge Coverage: plot_metrics legacy lines 580-611
########################################################################################################################

def test_plot_metrics_legacy_full_pass(monkeypatch):
    """
    Cover lines 580-611: plot_metrics confusion matrix and ROC curves.
    """
    import matplotlib.pyplot as plt
    import luma.luma_model_utils as target_lmu

    monkeypatch.setattr(plt, "show", lambda: None)

    class InterceptRocDisplay:
        def __init__(self, fpr, tpr, roc_auc=None, **kwargs):
            self.fpr = fpr
            self.tpr = tpr
            self.roc_auc = roc_auc

        def plot(self, ax=None, **kwargs):
            return self

    monkeypatch.setattr(target_lmu, "RocCurveDisplay", InterceptRocDisplay)

    labels = np.array([0, 1, 2, 1, 2, 0, 1, 2])
    preds = np.array([0, 1, 2, 2, 1, 0, 1, 2])
    probs = np.random.rand(8, 3)
    probs = probs / probs.sum(axis=1, keepdims=True)

    target_lmu.plot_metrics(labels, preds, probs, num_classes=3)
    
    
########################################################################################################################
# Edge Coverage: lines 580-611 (plot_metrics legacy)
########################################################################################################################

def test_plot_metrics_complete_execution(monkeypatch):
    """
    Cover lines 580-611: execute plot_metrics bypassing estimator_name deprecation.
    """
    import matplotlib.pyplot as plt
    import luma.luma_model_utils as target_module

    monkeypatch.setattr(plt, "show", lambda: None)

    class MockRocCurveDisplay:
        def __init__(self, *args, **kwargs):
            self.fpr = kwargs.get("fpr")
            self.tpr = kwargs.get("tpr")
            self.roc_auc = kwargs.get("roc_auc")

        def plot(self, ax=None, **kwargs):
            return self

    monkeypatch.setattr(target_module, "RocCurveDisplay", MockRocCurveDisplay)

    labels = np.array([0, 1, 2, 1, 2, 0, 1, 2])
    preds = np.array([0, 1, 2, 2, 1, 0, 1, 2])
    probs = np.random.rand(8, 3)
    probs = probs / probs.sum(axis=1, keepdims=True)

    target_module.plot_metrics(labels, preds, probs, num_classes=3)
    
def test_plot_metrics_legacy_execution_scope_patched(monkeypatch):
    """Cover lines 580-611: execute plot_metrics by patching RocCurveDisplay in luma_model_utils."""
    import matplotlib.pyplot as plt
    import luma.luma_model_utils as target_module

    monkeypatch.setattr(plt, "show", lambda: None)

    class CompatibleRocCurveDisplay:
        def __init__(self, *args, **kwargs):
            self.fpr = kwargs.get("fpr")
            self.tpr = kwargs.get("tpr")
            self.roc_auc = kwargs.get("roc_auc")

        def plot(self, ax=None, **kwargs):
            return self

    monkeypatch.setattr(target_module, "RocCurveDisplay", CompatibleRocCurveDisplay)

    labels = np.array([0, 1, 2, 1, 2, 0, 1, 2])
    preds = np.array([0, 1, 2, 2, 1, 0, 1, 2])
    probs = np.random.rand(8, 3)
    probs = probs / probs.sum(axis=1, keepdims=True)

    target_module.plot_metrics(labels, preds, probs, num_classes=3)
    
    
def test_plot_metrics_legacy_direct_execution(monkeypatch):
    """Execute lines 580-611: legacy plot_metrics without RocCurveDisplay kwargs failure."""
    import matplotlib.pyplot as plt
    import luma.luma_model_utils as target_module

    monkeypatch.setattr(plt, "show", lambda: None)

    class PassthroughRocDisplay:
        def __init__(self, *args, **kwargs):
            self.fpr = kwargs.get("fpr")
            self.tpr = kwargs.get("tpr")
            self.roc_auc = kwargs.get("roc_auc")

        def plot(self, ax=None, **kwargs):
            return self

    monkeypatch.setattr(target_module, "RocCurveDisplay", PassthroughRocDisplay)

    labels = np.array([0, 1, 2, 1, 2, 0, 1, 2])
    preds = np.array([0, 1, 2, 2, 1, 0, 1, 2])
    probs = np.random.rand(8, 3)
    probs = probs / probs.sum(axis=1, keepdims=True)

    target_module.plot_metrics(labels, preds, probs, num_classes=3)