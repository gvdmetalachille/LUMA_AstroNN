"""
luma_model_utils.py

Utility functions for the LUMA neural-network workflow.

This module provides:
- the convolutional neural network architecture,
- helper functions for class balancing,
- the full training loop,
- validation/evaluation utilities,
- feature-map visualization,
- plotting functions for confusion matrices and ROC curves.
"""

__version__ = "1.0.0-beta.3"

########################################################################################################################
# Libraries
########################################################################################################################

# Counter is used to count the number of samples per class.
from collections import Counter

# NumPy is used for concatenating outputs collected batch by batch
# and for a few simple numerical operations.
import numpy as np

# Matplotlib is used for diagnostic plots:
# - feature maps,
# - confusion matrices,
# - ROC curves.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Core PyTorch library.
import torch

# torch.nn contains layers, activations, normalization, pooling, dropout,
# and loss functions used in neural-network models.
import torch.nn as nn

# Learning-rate scheduler used to adapt training automatically.
# ReduceLROnPlateau lowers the learning rate when validation loss stops improving.
from torch.optim.lr_scheduler import ReduceLROnPlateau

# sklearn metrics used for post-training or per-epoch evaluation.
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    RocCurveDisplay,
)

from .luma_decorators import set_decorator_debug, helper, trace, default
########################################################################################################################
# Function: Build the CNN Model
########################################################################################################################
def build_cnn_model():
    """
    Build the convolutional neural network used in the LUMA pipeline.

    Architecture overview
    ---------------------
    The model contains:
    - three convolutional blocks for hierarchical feature extraction,
    - batch normalization after each convolution,
    - ReLU activations,
    - max pooling for spatial downsampling,
    - dropout layers to reduce overfitting,
    - adaptive average pooling to create a compact representation,
    - a small fully connected classifier for 3 output classes.

    Returns
    -------
    nn.Sequential
        A PyTorch sequential CNN model for 3-class classification.
    """

    # The model is defined with nn.Sequential because the architecture is linear:
    # each layer receives the output of the previous one with no branching.
    return nn.Sequential(

        ############################################################################################################
        # Block 1: low-level feature extraction
        ############################################################################################################

        # First convolution:
        # - input channels = 1, so the model expects grayscale images;
        # - output channels = 32;
        # - kernel size = 3x3;
        # - padding = 1 keeps the spatial size unchanged.
        nn.Conv2d(1, 32, kernel_size=3, padding=1),

        # Batch normalization stabilizes activations and usually improves convergence.
        nn.BatchNorm2d(32),

        # ReLU introduces non-linearity.
        nn.ReLU(),

        # A second convolution helps refine the low-level features detected above.
        nn.Conv2d(32, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),

        # Max pooling halves the spatial dimensions.
        # This reduces computation and encourages the network to learn more abstract patterns.
        nn.MaxPool2d(2, 2),

        # Light dropout in the first block.
        # Early layers often detect useful generic structures, so the dropout is kept moderate.
        nn.Dropout(0.3),

        ############################################################################################################
        # Block 2: intermediate feature extraction
        ############################################################################################################

        # Increase channels from 32 to 64.
        # Deeper layers generally require more channels to represent richer features.
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),

        # Second convolution in the same feature space.
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),

        # Another spatial reduction.
        nn.MaxPool2d(2, 2),

        # Slightly stronger dropout than block 1.
        nn.Dropout(0.4),

        ############################################################################################################
        # Block 3: high-level feature extraction
        ############################################################################################################

        # Increase channels from 64 to 128.
        # At this stage the network should capture more class-specific patterns.
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),

        # A second convolution refines the deepest feature representation.
        nn.Conv2d(128, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),

        # Final pooling before entering the classifier.
        nn.MaxPool2d(2, 2),

        # Strongest dropout in the deepest convolutional block.
        nn.Dropout(0.5),

        ############################################################################################################
        # Global pooling
        ############################################################################################################

        # Adaptive average pooling reduces each feature map to a single value.
        # This means the output becomes [batch_size, 128, 1, 1].
        # It is a compact summary of the extracted features and avoids manual
        # computation of flattened spatial dimensions.
        nn.AdaptiveAvgPool2d((1, 1)),

        # Flatten converts [batch_size, 128, 1, 1] into [batch_size, 128].
        nn.Flatten(),

        ############################################################################################################
        # Classifier
        ############################################################################################################

        # Dense layer mapping the pooled features to a smaller hidden representation.
        nn.Linear(128, 64),

        # Non-linearity in the classifier head.
        nn.ReLU(),

        # Dropout to reduce overfitting in the fully connected part.
        nn.Dropout(0.5),

        # Final output layer with 3 logits, one for each class.
        # These are raw scores, not probabilities.
        nn.Linear(64, 3),
    )


########################################################################################################################
# Function: Compute class weights
########################################################################################################################
def compute_class_weights(labels, num_classes=3):
    """
    Compute inverse-frequency weights for imbalanced classification.

    The goal is to assign larger weights to rare classes and smaller weights to
    frequent classes, so that the loss function can pay more attention to minority
    categories.

    Parameters
    ----------
    labels : iterable
        Sequence or list of class labels.
    num_classes : int, optional
        Total number of classes.

    Returns
    -------
    torch.Tensor
        Tensor of shape [num_classes] containing one weight per class.

    Notes
    -----
    If a class is absent in the input labels, its weight is set to 0.0.
    This prevents division-by-zero errors.
    """

    # Count how many times each label appears.
    counts = Counter(labels)

    # Total number of samples.
    total = len(labels)

    # This list will store one weight for each class index.
    weights = []

    # Iterate over the expected class indices.
    for i in range(num_classes):

        # If one class is missing from the dataset, assign zero weight.
        # This is a safe default and avoids invalid computations.
        if counts[i] == 0:
            weights.append(0.0)

        # Otherwise assign an inverse-frequency-like weight.
        # Rare classes receive larger weights.
        else:
            weights.append(total / counts[i])

    # Convert to torch tensor so the result can be passed to PyTorch losses.
    return torch.tensor(weights, dtype=torch.float32)


########################################################################################################################
# Function: Train the CNN Model
########################################################################################################################
def train(
    network,
    train_loader,
    test_loader,
    epochs=150,
    lr=7e-4,
    patience=7,
    device="cuda",
    class_weight=None,
):
    """
    Train the CNN model with validation monitoring.

    Training strategy
    -----------------
    This function implements:
    - AdamW optimization,
    - validation after every epoch,
    - learning-rate reduction on plateau,
    - gradient clipping,
    - early stopping based on validation loss.

    Parameters
    ----------
    network : torch.nn.Module
        Neural network to train.
    train_loader : DataLoader
        Dataloader containing the training batches.
    test_loader : DataLoader
        Dataloader used for validation during training.
    epochs : int, optional
        Maximum number of training epochs.
    lr : float, optional
        Initial learning rate.
    patience : int, optional
        Number of epochs without improvement before early stopping.
    device : str or torch.device, optional
        Device used for training, typically "cuda" or "cpu".
    class_weight : torch.Tensor, optional
        Optional class weights for imbalanced classification.

    Returns
    -------
    tuple
        A tuple containing:
        - train_losses : list of average training losses,
        - test_accuracies : list of validation accuracies,
        - best_labels : labels from the best validation epoch,
        - best_preds : predictions from the best validation epoch,
        - best_probs : class probabilities from the best validation epoch.

    Notes
    -----
    Although class_weight is present as a parameter, in the current implementation
    the active loss function does not use it. It can be enabled easily if needed.
    """

    # AdamW is often a strong default optimizer for deep learning.
    # It behaves similarly to Adam but separates weight decay more cleanly.
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=lr,
        weight_decay=1e-4,
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
    )

    # Loss function for multi-class classification.
    # If the caller provides a custom criterion, use it as-is.
    # Otherwise use CrossEntropyLoss, optionally with class weights.
    criterion = nn.CrossEntropyLoss()

    # Track the best validation loss seen so far.
    best_loss = float("inf")

    # Count how many epochs passed without improvement.
    no_improvement = 0

    # Save a first checkpoint.
    # Note: this stores the state dict reference style used in the original file.
    # A more robust variant would clone tensors explicitly.
    best_model_state = network.state_dict()

    # History containers useful for plotting or later analysis.
    train_losses = []
    test_accuracies = []

    # These will hold the outputs from the best validation epoch.
    best_labels, best_preds, best_probs = None, None, None

    # Main epoch loop.
    for epoch in range(epochs):

        # Training mode activates dropout and training behavior for batch normalization.
        network.train()

        # Accumulate total loss over the epoch.
        running_loss = 0.0

        # Iterate over mini-batches from the training set.
        for batch, label in train_loader:

            # Move input data and labels to the selected device.
            batch = batch.to(device)
            label = label.to(device)

            # Clear gradients from the previous step.
            optimizer.zero_grad()

            # Forward pass: compute logits.
            output = network(batch)

            # Compute the classification loss.
            loss = criterion(output, label)

            # Backward pass: compute gradients with respect to model parameters.
            loss.backward()

            # Gradient clipping protects training from excessively large gradients.
            # This can help avoid unstable updates.
            torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)

            # Update the model parameters.
            optimizer.step()

            # Add current batch loss to the epoch total.
            running_loss += loss.item()

        # Compute the average training loss over all batches in the epoch.
        avg_train_loss = running_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Evaluate the network on the validation/test loader.
        validation_loss, accuracy, all_labels, all_preds, all_probs = evaluate_with_metrics(
            network,
            test_loader,
            num_classes=3,
            device=device,
        )

        # Save validation accuracy history.
        test_accuracies.append(accuracy)

        # Update the scheduler using validation loss.
        # If the loss stagnates, the learning rate is reduced automatically.
        scheduler.step(validation_loss)

        # Check whether the model improved.
        if validation_loss < best_loss:
            best_loss = validation_loss
            no_improvement = 0

            # Save the best model checkpoint.
            best_model_state = network.state_dict()

            # Save the evaluation outputs from the best epoch.
            best_labels = all_labels
            best_preds = all_preds
            best_probs = all_probs
        else:
            # Increase the counter when no improvement occurs.
            no_improvement += 1

        # If the model stops improving for too long, interrupt training.
        if no_improvement >= patience:
            print("Early stopping...")
            break

        # Print progress information for the current epoch.
        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Train Loss: {avg_train_loss:.4f}, "
            f"Validation Loss: {validation_loss:.4f}, "
            f"Accuracy: {accuracy:.2f}%"
        )

    # Restore the best-performing model state before returning.
    network.load_state_dict(best_model_state)

    return train_losses, test_accuracies, best_labels, best_preds, best_probs


########################################################################################################################
# Function: Evaluate with metrics
########################################################################################################################
def evaluate_with_metrics(network, dataloader, num_classes, device="cuda"):
    """
    Evaluate the network on a validation or test set.

    The function computes:
    - average validation loss,
    - classification accuracy,
    - predicted class probabilities,
    - predicted labels,
    - ground-truth labels.

    Parameters
    ----------
    network : torch.nn.Module
        Model to evaluate.
    dataloader : DataLoader
        Dataloader containing evaluation batches.
    num_classes : int
        Number of classes. Included for interface consistency.
    device : str or torch.device, optional
        Device used during inference.

    Returns
    -------
    tuple
        A tuple containing:
        - avg_validation_loss : float
        - accuracy : float
        - all_labels : np.ndarray
        - all_preds : np.ndarray
        - all_probs : np.ndarray
    """

    # Switch the model to evaluation mode.
    # This disables dropout and makes batch normalization use stored statistics.
    network.eval()

    # Containers used to gather outputs from all batches.
    all_probs = []
    all_preds = []
    all_labels = []

    # Running totals for loss and accuracy.
    total_loss = 0.0
    correct = 0
    total = 0

    # Same classification loss used during training.
    criterion = nn.CrossEntropyLoss()

    # Disable gradient computation because no backward pass is needed here.
    # This reduces memory usage and speeds up evaluation.
    with torch.no_grad():
        for batch, label in dataloader:

            # Ensure input and labels are on the right device and with correct types.
            batch = batch.to(device).float()
            label = label.to(device).long()

            # Forward pass.
            output = network(batch)

            # Compute validation loss.
            loss = criterion(output, label)
            total_loss += loss.item()

            # Convert logits into probabilities.
            probs = torch.softmax(output, dim=1)

            # Predicted class is the one with the highest probability.
            _, predicted = torch.max(probs, 1)

            # Store results on CPU as NumPy arrays for later analysis.
            all_probs.append(probs.cpu().numpy())
            all_preds.append(predicted.cpu().numpy())
            all_labels.append(label.cpu().numpy())

            # Update accuracy counters.
            correct += (predicted == label).sum().item()
            total += label.size(0)

    # Final accuracy in percentage.
    accuracy = 100 * correct / total

    # Mean validation loss over all batches.
    avg_validation_loss = total_loss / len(dataloader)

    # Concatenate batch-wise arrays into single arrays covering the full dataset.
    all_probs = np.concatenate(all_probs, axis=0)
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    return avg_validation_loss, accuracy, all_labels, all_preds, all_probs


########################################################################################################################
# Function: Display feature maps
########################################################################################################################
def display_feature_maps(cnn, images_train, device, title="Feature Maps"):
    """
    Visualize the feature maps produced by the first convolutional layer.

    A single image is selected from the training set and passed through only
    the first convolutional layer. The resulting feature maps help inspect what
    the earliest filters are detecting.

    Parameters
    ----------
    cnn : torch.nn.Module
        CNN model.
    images_train : np.ndarray
        Training images in channels-last format, typically
        [batch, height, width, channels].
    device : str or torch.device
        Device used for inference.
    title : str, optional
        Figure title.
    """

    # Select a single sample from the training set.
    # The original code uses index 7 as a quick fixed example.
    x = images_train[7:8]

    # Convert the selected sample to a PyTorch tensor.
    x = torch.tensor(x, dtype=torch.float32).to(device)

    # Rearrange dimensions from channels-last to channels-first format,
    # which is the convention expected by PyTorch Conv2d layers:
    # [batch, height, width, channels] -> [batch, channels, height, width]
    x = x.permute(0, 3, 1, 2)

    # Evaluation mode is enough because we are only inspecting activations.
    cnn.eval()

    # No gradients are needed for visualization.
    with torch.no_grad():

        # Apply only the first layer of the model.
        # In a Sequential architecture, cnn[0] is the first Conv2d layer.
        feature_maps = cnn[0](x)

    # Number of output channels equals the number of feature maps.
    num_feature_maps = feature_maps.shape[1]

    # We arrange the visualization in a grid with 8 columns.
    n_cols = 8
    n_rows = int(np.ceil(num_feature_maps / n_cols))

    # Create subplots sharing axes for a cleaner comparison.
    fig, ax = plt.subplots(
        n_rows,
        n_cols,
        sharex=True,
        sharey=True,
        figsize=(16, 8),
    )

    # Ensure ax is always treated as a 2D array, even if n_rows == 1.
    ax = np.atleast_2d(ax)

    # Plot each feature map separately.
    for i in range(num_feature_maps):
        row, col = i // n_cols, i % n_cols
        ax[row][col].imshow(feature_maps[0][i].cpu().numpy(), cmap="viridis")
        ax[row][col].axis("off")

    # Hide unused axes if the grid is larger than the actual number of feature maps.
    for i in range(num_feature_maps, n_rows * n_cols):
        row, col = i // n_cols, i % n_cols
        ax[row][col].axis("off")

    # Add a global title to the figure.
    plt.suptitle(title, fontsize=20)
    plt.show()


########################################################################################################################
# Function: Plot metrics
########################################################################################################################
def plot_metrics(labels, preds, probs, num_classes):
    """
    Plot the confusion matrix and ROC curves.

    This function excludes class 0 from the plots.
    In the original code, class 0 appears to represent a "None" or background class,
    so the visual evaluation focuses on the remaining meaningful classes.

    Parameters
    ----------
    labels : np.ndarray
        Ground-truth labels.
    preds : np.ndarray
        Predicted labels.
    probs : np.ndarray
        Predicted probabilities for all classes.
    num_classes : int
        Total number of classes.
    """

    # Filter out class 0.
    mask = labels != 0
    filtered_labels = labels[mask]
    filtered_preds = preds[mask]

    # Also remove the probability column corresponding to class 0.
    filtered_probs = probs[mask, 1:]

    ############################################################################################################
    # Confusion matrix
    ############################################################################################################

    # Compute the confusion matrix only for classes 1..num_classes-1.
    cm = confusion_matrix(
        filtered_labels,
        filtered_preds,
        labels=np.arange(1, num_classes),
    )

    # Helper object from sklearn to visualize the confusion matrix.
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=np.arange(1, num_classes),
    )

    fig, ax = plt.subplots(figsize=(10, 10))
    disp.plot(cmap="viridis", ax=ax, xticks_rotation=45)
    ax.set_xlabel("Predicted label", fontsize=15)
    ax.set_ylabel("True label", fontsize=15)
    plt.title("Confusion Matrix", fontsize=20)
    plt.show()

    ############################################################################################################
    # ROC curves
    ############################################################################################################

    plt.figure(figsize=(10, 8))

    # Compute one ROC curve for each class excluding class 0.
    for i in range(1, num_classes):

        # Binary one-vs-rest ROC setup:
        # "filtered_labels == i" becomes a boolean vector indicating the current class.
        fpr, tpr, _ = roc_curve(filtered_labels == i, filtered_probs[:, i - 1])

        # Area under the ROC curve.
        roc_auc = auc(fpr, tpr)

        # Plot using sklearn helper.
        RocCurveDisplay(
            fpr=fpr,
            tpr=tpr,
            roc_auc=roc_auc,
            estimator_name=f"Class {i}",
        ).plot(ax=plt.gca())

    plt.title("ROC Curves", fontsize=20)
    plt.xlabel("False Positive Rate", fontsize=15)
    plt.ylabel("True Positive Rate", fontsize=15)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.show()


def plot_metrics_rev(labels, preds, probs, num_classes):
    """
    Plot a more polished confusion matrix and ROC figure.

    Compared with plot_metrics(), this version aims at a cleaner "paper-ready"
    presentation and adds an inset zoom for the low false-positive region.

    Parameters
    ----------
    labels : np.ndarray
        Ground-truth labels.
    preds : np.ndarray
        Predicted labels.
    probs : np.ndarray
        Predicted probabilities.
    num_classes : int
        Total number of classes.
    """

    # Local import used only by this plotting variant.
    # inset_axes is used to create a small zoomed subplot inside the ROC figure.
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    # Global style choices to make the plot more compact and publication-oriented.
    plt.rc("font", size=11)
    plt.rc("axes", titlesize=13, labelsize=12)
    plt.rc("xtick", labelsize=10)
    plt.rc("ytick", labelsize=10)
    plt.rc("legend", fontsize=10)

    # Remove class 0 from evaluation and plotting.
    mask = labels != 0
    filtered_labels = labels[mask]
    filtered_preds = preds[mask]
    filtered_probs = probs[mask, 1:]

    ############################################################################################################
    # Confusion matrix
    ############################################################################################################

    cm = confusion_matrix(
        filtered_labels,
        filtered_preds,
        labels=np.arange(1, num_classes),
    )

    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 5.0))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=np.arange(1, num_classes),
    )

    # Blues colormap usually gives a clean scientific-plot style.
    disp.plot(cmap="Blues", ax=ax_cm, colorbar=True)

    ax_cm.set_title("Confusion matrix")
    ax_cm.set_xlabel("Predicted label")
    ax_cm.set_ylabel("True label")
    ax_cm.xaxis.set_tick_params(rotation=0)

    # Improve text readability inside the cells by adapting text color to background intensity.
    cm_max = cm.max()
    thresh = cm_max / 2.0 if cm_max > 0 else 0.0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            ax_cm.text(
                j,
                i,
                f"{value}",
                ha="center",
                va="center",
                color="white" if value > thresh else "black",
                fontsize=11,
            )

    fig_cm.tight_layout()
    plt.show()

    ############################################################################################################
    # ROC curves with inset zoom
    ############################################################################################################

    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    # Use a standard tab10 colormap to keep class curves visually distinct.
    colors = plt.cm.tab10(np.linspace(0, 1, num_classes - 1))

    for i in range(1, num_classes):
        fpr, tpr, _ = roc_curve(filtered_labels == i, filtered_probs[:, i - 1])
        roc_auc = auc(fpr, tpr)

        ax.plot(
            fpr,
            tpr,
            color=colors[i - 1],
            linewidth=2,
            label=f"Class {i} (AUC = {roc_auc:.3f})",
        )

    # Random baseline for reference.
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="Random")

    ax.set_title("ROC curves with zoomed low–false-positive region")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.legend(loc="lower right", frameon=False)

    # Inset plot focusing on the low-FPR region,
    # where differences between strong classifiers are often more visible.
    axins = inset_axes(ax, width="45%", height="45%", loc="lower right")

    for i in range(1, num_classes):
        fpr, tpr, _ = roc_curve(filtered_labels == i, filtered_probs[:, i - 1])
        axins.plot(fpr, tpr, color=colors[i - 1], linewidth=1)

    # Zoom interval chosen to highlight the small false-positive regime.
    axins.set_xlim(0.0, 0.05)
    axins.set_ylim(0.8, 1.0)
    axins.grid(True, linestyle="--", alpha=0.7)

    # Simplified tick marks to avoid clutter.
    axins.tick_params(axis="both", labelsize=8)
    axins.set_xticks([0.00, 0.02, 0.04])
    axins.set_yticks([0.80, 0.90, 1.00])
    axins.set_xlabel("")
    axins.set_ylabel("")

    fig.tight_layout()
    plt.show()


def plot_metrics_log(labels, preds, probs, num_classes):
    """
    Plot the confusion matrix and ROC curves using log-log axes for ROC.

    This can be useful when performance in very small error regimes is important
    and a linear ROC scale does not make those differences visible enough.

    Parameters
    ----------
    labels : np.ndarray
        Ground-truth labels.
    preds : np.ndarray
        Predicted labels.
    probs : np.ndarray
        Predicted probabilities.
    num_classes : int
        Total number of classes.
    """

    # Remove class 0 from the evaluation plots.
    mask = labels != 0
    filtered_labels = labels[mask]
    filtered_preds = preds[mask]
    filtered_probs = probs[mask, 1:]

    ############################################################################################################
    # Confusion matrix
    ############################################################################################################

    cm = confusion_matrix(
        filtered_labels,
        filtered_preds,
        labels=np.arange(1, num_classes),
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=np.arange(1, num_classes),
    )

    fig, ax = plt.subplots(figsize=(10, 10))
    disp.plot(cmap="viridis", ax=ax, xticks_rotation=45)
    ax.set_xlabel("Predicted label", fontsize=15)
    ax.set_ylabel("True label", fontsize=15)
    plt.title("Confusion Matrix", fontsize=20)
    plt.show()

    ############################################################################################################
    # ROC curves in log-log scale
    ############################################################################################################

    plt.figure(figsize=(10, 8))

    for i in range(1, num_classes):
        fpr, tpr, _ = roc_curve(filtered_labels == i, filtered_probs[:, i - 1])
        roc_auc = auc(fpr, tpr)

        RocCurveDisplay(
            fpr=fpr,
            tpr=tpr,
            roc_auc=roc_auc,
            estimator_name=f"Class {i}",
        ).plot(ax=plt.gca())

    # Logarithmic scales make the low-error region easier to inspect.
    plt.xscale("log")
    plt.yscale("log")

    plt.title("ROC Curves (log-log scale)", fontsize=20)
    plt.xlabel("False Positive Rate (log)", fontsize=15)
    plt.ylabel("True Positive Rate (log)", fontsize=15)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.show()