"""
luma_pipeline.py

Pipeline module for the LUMA CNN workflow.
This file coordinates the full workflow:
1. load the training dataset,
2. build or load the CNN,
3. evaluate it on the selected dataset,
4. plot metrics,
5. run the final statistical analysis.

Version: 1.0.0 beta.3
Date: 13/05/2026
State: refactored
"""

########################################################################################################################
# Standard Libraries
########################################################################################################################
# Here we import general-purpose Python libraries and third-party packages
# used throughout the script.

import json
import os
import warnings
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from torchsummary import summary
from torchvision import transforms

########################################################################################################################
# LUMA Libraries
########################################################################################################################
import luma


########################################################################################################################
# Function: Load configuration
########################################################################################################################
@luma.trace(label="Load Setting")
def load_config(config_path="settings.json"):
    """
    Load the pipeline configuration from a JSON file.

    Parameters
    ----------
    config_path : str, optional
        Path to the JSON configuration file.

    Returns
    -------
    dict
        Dictionary containing all runtime settings.
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Configuration File Not Found: {config_path}") from e
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {config_path}") from e

    if not isinstance(cfg, dict):
        raise TypeError("The configuration must be a JSON file.")
    return cfg


########################################################################################################################
# Function: Resolve configuration defaults
########################################################################################################################
@luma.trace(label="Load Standard Config")
def resolve_config_defaults(config):
    """
    Fill missing configuration fields with project defaults.

    Parameters
    ----------
    config : dict
        Configuration dictionary loaded from JSON.

    Returns
    -------
    dict
        Normalized configuration dictionary with all required defaults.
    """
    config = dict(config or {})

    # --------------------------------------------------------------------------------------------------
    # Top-level defaults
    # --------------------------------------------------------------------------------------------------
    config.setdefault("decorator_debug", False)
    config.setdefault("DO_STAT_ANALYSIS", 1)
    config.setdefault("model_path", "NN_training_2026.pth")
    config.setdefault("train_folder", "TRAINING-2026")
    config.setdefault("test_mode", "kids")
    config.setdefault("kids_folder", "KiDSlens-large")
    config.setdefault("two_class_folder", "EARLY-2026")

    # --------------------------------------------------------------------------------------------------
    # Training hyperparameter defaults
    # --------------------------------------------------------------------------------------------------
    train_params = dict(config.get("train_params", {}))
    train_params.setdefault("epochs", 80)
    train_params.setdefault("lr", 7e-4)
    train_params.setdefault("patience", 7)
    train_params.setdefault("use_class_weights", False)
    train_params.setdefault("use_augmentation", True)
    config["train_params"] = train_params

    # --------------------------------------------------------------------------------------------------
    # Preprocessing defaults
    # --------------------------------------------------------------------------------------------------
    preprocessing = dict(config.get("preprocessing", {}))

    training_cfg = dict(preprocessing.get("training", {}))
    training_cfg.setdefault("mode", "fits_default")
    training_cfg.setdefault("percentile", 99)
    training_cfg.setdefault("gamma", 0.5)
    training_cfg.setdefault("blur_kernelsize", 2)
    training_cfg.setdefault("blur_method", "median")

    kids_cfg = dict(preprocessing.get("kids", {}))
    kids_cfg.setdefault("mode", "percentile")
    kids_cfg.setdefault("percentile", 97.5)
    kids_cfg.setdefault("clahe_clip", 1.5)
    kids_cfg.setdefault("clahe_tile", [4, 4])
    kids_cfg.setdefault("clahe_blur", 3)
    kids_cfg.setdefault("clahe_use_log", True)

    two_class_cfg = dict(preprocessing.get("two_class", {}))
    two_class_cfg.setdefault("mode", "fits_default")
    two_class_cfg.setdefault("percentile", 99)
    two_class_cfg.setdefault("gamma", 0.5)
    two_class_cfg.setdefault("blur_kernelsize", 2)
    two_class_cfg.setdefault("blur_method", "median")

    internal_eval_cfg = dict(preprocessing.get("internal_eval", {}))
    internal_eval_cfg.setdefault("mode", "same_as_training")

    preprocessing["training"] = training_cfg
    preprocessing["kids"] = kids_cfg
    preprocessing["two_class"] = two_class_cfg
    preprocessing["internal_eval"] = internal_eval_cfg
    config["preprocessing"] = preprocessing

    return config


########################################################################################################################
# Function: Prepare training data
########################################################################################################################
@luma.trace(label="Prepare Training Dataset")
def prepare_training_data(train_folder, train_pre_cfg, use_augmentation=True):
    """
    Load the simulated training dataset and build the data loaders.

    Parameters
    ----------
    train_folder : str
        Path to the folder containing the simulated training FITS files.
    train_pre_cfg : dict
        Preprocessing configuration applied to the training images.

    Returns
    -------
    dict
        Dictionary containing images, labels, normalization statistics,
        transforms, and train/test data loaders.
    """
    # --------------------------------------------------------------------------------------------------
    # This helper groups everything related to the main simulated dataset.
    # Keeping this code outside run_pipeline() makes the main orchestration
    # much easier to read and prepares the project for a future package / CLI.
    # --------------------------------------------------------------------------------------------------
    # Load the training dataset
    # --------------------------------------------------------------------------------------------------
    # The expected image shape is (60, 60, 1), meaning grayscale
    # images with one channel and spatial size 60x60.
    images, labels = luma.load_fits_from_folder(
        train_folder,
        image_shape=(60, 60, 1),
        preprocess_cfg=train_pre_cfg,
    )

    # These print statements provide a quick overview of the loaded data:
    # - array shape
    # - minimum/maximum pixel values
    # - unique labels present
    # - how many examples per class
    print("Shape images (simulated):", images.shape)
    print("Simulated raw min/max:", images.min(), images.max())
    print("Simulated unique labels:", np.unique(labels))
    print("Simulated class counts:", Counter(labels))

    # Compute global mean and standard deviation of the simulated dataset.
    # These are useful for normalization and for comparing the simulated
    # data distribution with the KiDSlens dataset later.
    mean_sim = images.mean()
    std_sim = images.std()
    print(f"Simulated dataset: mean = {mean_sim:.5f}, std = {std_sim:.5f}")

    # Display a few example images for each class, to visually inspect
    # whether data loading is working correctly.
    class_names = ["None", "NoLens", "Lens"]
    luma.show_sample_images(images, labels, class_names, num_examples=4)

    # Compute dataset statistics using the helper function.
    # Then create train/test transforms and split the dataset into
    # train_loader and test_loader.
    mean, std = luma.compute_dataset_statistics(images)
    train_transform, test_transform = luma.create_transforms(mean, std, use_augmentation=use_augmentation)
    train_loader, test_loader = luma.create_data_loaders(images, labels, train_transform, test_transform)

    # Print how many total images were loaded and how many ended up
    # in the train/test partitions.
    print("Total number of images (simulated):", len(images))
    print("Train set size:", len(train_loader.dataset))
    print("Test set size:", len(test_loader.dataset))

    # Get the first training batch to verify that batching works
    # and to inspect the effective batch size.
    first_batch, _ = next(iter(train_loader))
    print("Batch size train:", first_batch.size(0))

    return {
        "images": images,
        "labels": labels,
        "mean_sim": mean_sim,
        "std_sim": std_sim,
        "train_transform": train_transform,
        "test_transform": test_transform,
        "train_loader": train_loader,
        "test_loader": test_loader,
    }


########################################################################################################################
# Function: Compare statistics with KiDSlens
########################################################################################################################
@luma.trace(label="Compare stats")
def compare_kids_statistics(kids_folder, mean_sim, std_sim):
    """
    Compare the global statistics of the simulated dataset with KiDSlens.

    Parameters
    ----------
    kids_folder : str
        Path to the KiDSlens folder.
    mean_sim : float
        Mean pixel value computed on the simulated dataset.
    std_sim : float
        Standard deviation computed on the simulated dataset.

    Returns
    -------
    None
        The function prints the comparison and does not return anything.
    """
    if os.path.isdir(kids_folder):
        print(f"\nLoading KiDSlens images from: {kids_folder}")

        # Try to use the dedicated inference loader for KiDS data.
        # If that loader is unavailable, fall back to the standard loader.
        try:
            kids_images, kids_labels, _ = luma.load_fits_from_folder_inference(
                kids_folder,
                image_shape=(60, 60, 1),
                assigned_label=2,
            )
        except Exception:
            kids_images, kids_labels = luma.load_fits_from_folder(
                kids_folder,
                image_shape=(60, 60, 1),
            )

        # Print summary statistics of the KiDSlens dataset.
        print("KiDS raw min/max:", kids_images.min(), kids_images.max())
        print("KiDS unique labels (loader):", np.unique(kids_labels))
        print("KiDS class counts (loader):", Counter(kids_labels))

        # Compute KiDS global statistics.
        mean_kids = kids_images.mean()
        std_kids = kids_images.std()

        # Compare simulated vs KiDS distributions.
        print(f"KiDSlens dataset: mean = {mean_kids:.5f}, std = {std_kids:.5f}")
        print("\n=== GLOBAL STATS COMPARISON ===")
        print(f"Simulated: mean = {mean_sim:.5f}, std = {std_sim:.5f}")
        print(f"KiDS : mean = {mean_kids:.5f}, std = {std_kids:.5f}\n")
    else:
        print(f"\nKiDSlens folder not found at {kids_folder}, skipping stats comparison.")


########################################################################################################################
# Function: Build model context
########################################################################################################################
@luma.trace(label="Build model")
def build_model_context(labels, device):
    """
    Build the CNN model and compute class weights.

    Parameters
    ----------
    labels : array-like
        Class labels of the simulated training dataset.
    device : str or torch.device
        Target device used to place the model.

    Returns
    -------
    dict
        Dictionary containing the CNN model and the computed class weights.
    """

    # --------------------------------------------------------------------------------------------------
    # Class weights and model building
    # --------------------------------------------------------------------------------------------------
    # Compute class weights to handle class imbalance.
    # These weights are typically passed to the training function so that
    # underrepresented classes contribute more to the loss.
    class_weights = luma.compute_class_weights(labels, num_classes=3)
    print("Class weights:", class_weights)

    # Build the CNN architecture and move it to the selected device.
    cnn = luma.build_cnn_model().to(device)
    # Print the model summary to inspect layers, tensor sizes,
    # and total parameter counts.
    summary(cnn, (1, 60, 60), device=str(device))

    # Silence UndefinedMetricWarning from sklearn.
    # This warning can happen when precision/recall are undefined for
    # a class with zero predicted samples.
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

    return {
        "cnn": cnn,
        "class_weights": class_weights,
    }


########################################################################################################################
# Function: Load or train model
########################################################################################################################
@luma.trace(label="Load or train model")
def load_or_train_model(cnn, model_path, train_loader, test_loader, train_params, device, class_weights):
    """
    Load an existing model from disk or train a new one.

    The purpose of this helper is to centralize the decision:
    - if weights already exist, load them and skip training;
    - otherwise train the model and save the learned parameters.

    Parameters
    ----------
    cnn : torch.nn.Module
        CNN model instance to load or train.
    model_path : str
        Path to the saved model weights.
    train_loader : torch.utils.data.DataLoader
        DataLoader containing the training split.
    test_loader : torch.utils.data.DataLoader
        DataLoader containing the validation or test split.
    train_params : dict
        Dictionary of training hyperparameters such as epochs, learning rate,
        and patience.
    device : str or torch.device
        Device used for training or inference.
    class_weights : torch.Tensor
        Tensor of class weights passed to the loss function.

    Returns
    -------
    dict
        Dictionary containing the training state, metric histories, best labels,
        best predictions, best probabilities, and final accuracy if available.
    """
    train_losses = None
    test_accuracies = None
    best_labels, best_preds, best_probs = None, None, None
    acc = None
    # --------------------------------------------------------------------------------------------------
    # Load model or train
    # --------------------------------------------------------------------------------------------------
    # If the model weights already exist on disk, load them and run
    # evaluation only. Otherwise, train the model from scratch.
    if os.path.exists(model_path):
        cnn.load_state_dict(torch.load(model_path, map_location=device))
        cnn.eval()
        print("Model loaded from disk.")
        trained_now = False
    else:
        # If no saved model exists, train the CNN from scratch.
        # The train() function returns loss history, accuracy history,
        # and the best predictions/probabilities collected during training.
        train_losses, test_accuracies, best_labels, best_preds, best_probs = luma.train(
            cnn,
            train_loader,
            test_loader,
            epochs=train_params["epochs"],
            lr=train_params["lr"],
            patience=train_params["patience"],
            device=device,
            class_weight=class_weights,
        )
        print("Model trained and saved.")
        torch.save(cnn.state_dict(), model_path)
        trained_now = True

        if best_labels is not None and best_preds is not None:
            acc = np.mean(best_preds == best_labels) * 100.0

    return {
        "trained_now": trained_now,
        "train_losses": train_losses,
        "test_accuracies": test_accuracies,
        "best_labels": best_labels,
        "best_preds": best_preds,
        "best_probs": best_probs,
        "acc": acc,
    }


########################################################################################################################
# Function: Preprocess KiDSlens images
########################################################################################################################
@luma.trace(label="Preprocess KiDS")
def preprocess_kids_images(kids_images, kids_pre_cfg):
    """
    Apply the selected preprocessing strategy to KiDS images.

    KiDS preprocessing is kept in a dedicated helper because it is the
    most experimental part of the pipeline and may evolve independently
    rom the training preprocessing.

    Parameters
    ----------
    kids_images : numpy.ndarray
        Array containing the raw KiDSlens images.
    kids_pre_cfg : dict
        Configuration dictionary specifying the preprocessing mode and its
        related parameters.

    Returns
    -------
    numpy.ndarray
        Preprocessed KiDSlens images ready for resizing and inference.
    """
    kids_preproc = kids_pre_cfg.get("mode", "percentile")
    kids_clahe_clip = kids_pre_cfg.get("clahe_clip", 1.5)
    kids_clahe_tile = tuple(kids_pre_cfg.get("clahe_tile", [4, 4]))
    kids_clahe_blur = kids_pre_cfg.get("clahe_blur", 3)
    kids_clahe_use_log = kids_pre_cfg.get("clahe_use_log", True)

    if kids_preproc == "percentile":
        kids_percentile = kids_pre_cfg.get("percentile", 100)
        kids_images_proc = np.zeros_like(kids_images)
        print(f"Normalizing each image with its own p{kids_percentile}...")

        for i in range(len(kids_images)):
            img = kids_images[i]
            pval = np.percentile(img, kids_percentile)

            if pval > 0:
                kids_images_proc[i] = np.clip(img / pval, 0.0, 1.0)
            else:
                max_val = img.max()
                if max_val > 0:
                    kids_images_proc[i] = np.clip(img / max_val, 0.0, 1.0)
                else:
                    kids_images_proc[i] = img.copy()
                    print(f"Warning: image {i} is completely zero!")

    elif kids_preproc == "arcsinh":
        print("Applying KiDS preprocessing: arcsinh")
        kids_images_proc = np.zeros_like(kids_images, dtype=np.float32)

        for i in range(len(kids_images)):
            img2d = kids_images[i, :, :, 0] if kids_images[i].ndim == 3 else kids_images[i]
            proc = luma.preprocess_kids_image(img2d)
            if proc.ndim == 2:
                proc = proc[:, :, None]
            kids_images_proc[i] = proc

    elif kids_preproc == "clahe":
        print(
            f"Applying KiDS preprocessing: clahe "
            f"(clip={kids_clahe_clip}, tile={kids_clahe_tile}, blur={kids_clahe_blur}, log={kids_clahe_use_log})"
        )
        kids_images_proc = np.zeros_like(kids_images, dtype=np.float32)

        for i in range(len(kids_images)):
            img2d = kids_images[i, :, :, 0] if kids_images[i].ndim == 3 else kids_images[i]
            proc = luma.preprocess_kids_image_clahe(
                img2d,
                clip_limit=kids_clahe_clip,
                tile_grid_size=kids_clahe_tile,
                blur_ksize=kids_clahe_blur,
                use_log=kids_clahe_use_log,
            )
            if proc.ndim == 2:
                proc = proc[:, :, None]
            kids_images_proc[i] = proc

    else:
        raise ValueError(
            f"Unknown kids preprocessing mode '{kids_preproc}'. "
            "Use 'percentile', 'arcsinh', or 'clahe'."
        )

    print("KiDS processed min/max:", kids_images_proc.min(), kids_images_proc.max())
    print("KiDS processed mean/std:", kids_images_proc.mean(), kids_images_proc.std())

    return kids_images_proc


########################################################################################################################
# Function: Evaluate on KiDSlens
########################################################################################################################
@luma.trace(label="Evaluate on KiDS")
def evaluate_on_kids(cnn, kids_folder, device, kids_pre_cfg):
    """
    Evaluate the CNN on KiDSlens using the dedicated inference branch.

    This is the most custom evaluation branch in the project.
    It differs from the generic evaluation path because it uses:
    - dedicated KiDS preprocessing,
    - adaptive resizing to 60x60,
    - test-time augmentation,
    - threshold sweep on class 2 probability,
    - export of failed detections for later inspection.

    Parameters
    ----------
    cnn : torch.nn.Module
    Trained CNN model used for inference.
    kids_folder : str
    Path to the KiDSlens dataset folder.
    device : str or torch.device
    Device used for inference.
    kids_pre_cfg : dict
    Configuration dictionary controlling KiDSlens preprocessing.

    Returns
    -------
    dict or None
    Dictionary containing evaluation outputs such as loss, accuracy,
    labels, predictions, probabilities, filenames, and evaluation folder.
    Returns None if the KiDSlens folder is not available.
    """

    if not os.path.isdir(kids_folder):
        print(f"KiDSlens folder not found at {kids_folder}. Using internal test set.")
        return None

    print(f"Testing on KiDSlens folder: {kids_folder}")

    # Load KiDS evaluation images.
    # image_shape=None lets the loader read the native size
    try:
        kids_images, kids_labels, kids_filenames = luma.load_fits_from_folder_inference(
            kids_folder,
            image_shape=None,
            assigned_label=2,
        )
    except Exception:
        kids_images, kids_labels = luma.load_fits_from_folder(
            kids_folder,
            image_shape=None,
        )
        kids_filenames = [f"kids_{i}.fits" for i in range(len(kids_images))]

    # Print raw KiDS data statistics before preprocessing.
    print("KiDS raw min/max:", kids_images.min(), kids_images.max())
    print("KiDS raw mean/std:", kids_images.mean(), kids_images.std())
    print("KiDS unique labels (loader):", np.unique(kids_labels))
    print("KiDS class counts (loader):", Counter(kids_labels))

    kids_images_proc = preprocess_kids_images(kids_images, kids_pre_cfg)

    input_shape = kids_images_proc.shape
    print(f"KiDS input shape: {input_shape}")

    # ------------------------------------------------------------------
    # Adaptive resizing: handle any input image size (e.g. 100x100 KiDS)
    # ------------------------------------------------------------------
    # The CNN expects exactly (60, 60, 1) as input. This module:
    # - Uses nearest-neighbor interpolation for integer scale (no aliasing)
    # - Uses bilinear interpolation for non-integer scales (smoother)
    # - Preserves all pixels if the input is already 60x60
    if input_shape[1] == 60 and input_shape[2] == 60:
        print(" -> Images already at CNN target size (60x60). Skipping resize.")
        kids_images_resized = kids_images_proc.copy()
    else:
        print(f" -> Resizing from {input_shape[1]}x{input_shape[2]} to 60x60 for CNN compatibility...")
        kids_images_resized = luma.resize_to_fixed(
            target_h=60,
            target_w=60,
            images=kids_images_proc,
            method="auto",
        )
        print(f" -> Resized to: {kids_images_resized.shape}")
        print(f" -> New min/max: {kids_images_resized.min():.6f} / {kids_images_resized.max():.6f}")

    # Convert each image to a torch tensor and reorder dimensions from HWC to CHW
    kids_transform = transforms.Lambda(lambda x: torch.tensor(x, dtype=torch.float32).permute(2, 0, 1))

    # --------------------------------------------------------------------------------------------------
    # TTA: Test-Time Augmentation
    # ------------------------------------------------------------------
    # This list defines multiple transformations of the same image:
    # flips and rotations.
    #
    # During inference, the model predicts on all augmented versions,
    # then the probabilities are averaged. This should give more robust
    # predictions than a single forward pass.
    # --------------------------------------------------------------------------------------------------
    tta_augmentations = [
        lambda x: x,
        lambda x: torch.flip(x, dims=[1]),
        lambda x: torch.flip(x, dims=[2]),
        lambda x: torch.rot90(x, 1, dims=[1, 2]),
        lambda x: torch.rot90(x, 2, dims=[1, 2]),
        lambda x: torch.rot90(x, 3, dims=[1, 2]),
        lambda x: torch.flip(torch.rot90(x, 1, dims=[1, 2]), dims=[1]),
        lambda x: torch.flip(torch.rot90(x, 1, dims=[1, 2]), dims=[2]),
        lambda x: torch.flip(torch.rot90(x, 2, dims=[1, 2]), dims=[1]),
        lambda x: torch.flip(torch.rot90(x, 2, dims=[1, 2]), dims=[2]),
        lambda x: torch.flip(torch.rot90(x, 3, dims=[1, 2]), dims=[1]),
        lambda x: torch.flip(torch.rot90(x, 3, dims=[1, 2]), dims=[2]),
    ]

    print("Running TTA inference on KiDSlens...")
    cnn.eval()
    all_probs = []

    # --------------------------------------------------------------------------------------------------
    # Loop over all KiDS images.
    # For each image:
    # 1. create the base tensor,
    # 2. apply all augmentations,
    # 3. run the model,
    # 4. average predicted probabilities.
    # NOTE: Uses kids_images_resized (already resized to 60x60)
    # --------------------------------------------------------------------------------------------------
    for img in kids_images_resized:
        base_tensor = kids_transform(img)
        aug_probs = []

        with torch.no_grad():
            for aug in tta_augmentations:
                x = aug(base_tensor.clone()).unsqueeze(0).to(device)
                out = cnn(x)
                p = torch.softmax(out, dim=1).cpu().numpy()[0]
                aug_probs.append(p)

        mean_prob = np.mean(aug_probs, axis=0)
        all_probs.append(mean_prob)

    # Convert results to numpy arrays and extract final predictions.
    best_probs = np.array(all_probs)
    best_labels = np.array(kids_labels)
    best_preds = np.argmax(best_probs, axis=1)

    print("TTA completed.")
    print("True label counts:", Counter(best_labels))
    print("Pred label counts (TTA argmax):", Counter(best_preds))
    print("Mean probs:", best_probs.mean(axis=0))
    print("Mean probs on true class 2:", best_probs[best_labels == 2].mean(axis=0))

    # Use only the probability of class 2 ("Lens") and scan
    # multiple thresholds to maximize recall on that class.
    p_lens = best_probs[:, 2]
    true = best_labels

    print("\n--- Threshold sweep on P(class=2) [KiDSlens TTA] ---")
    best_t = None
    best_recall = -1.0
    best_stats = None

    # Sweep thresholds from 0.05 to 0.95 and compute
    # recall, precision and F1 for class 2.
    for t in np.linspace(0.05, 0.95, 19):
        pred_t = np.where(p_lens >= t, 2, 1)
        recall_2 = recall_score(true, pred_t, labels=[2], average="macro", zero_division=0)
        precision_2 = precision_score(true, pred_t, labels=[2], average="macro", zero_division=0)
        f1_2 = f1_score(true, pred_t, labels=[2], average="macro", zero_division=0)

        print(
            f"t = {t:.2f} -> recall_2 = {recall_2:.3f}, "
            f"precision_2 = {precision_2:.3f}, F1_2 = {f1_2:.3f}"
        )

        if recall_2 > best_recall:
            best_recall = recall_2
            best_t = t
            best_stats = (precision_2, f1_2)

    print(f"\n[KiDSlens TTA] Best threshold by recall : t = {best_t:.2f}")
    print(
        f"Recall_2 = {best_recall:.3f}, "
        f"Precision_2 = {best_stats[0]:.3f}, "
        f"F1_2 = {best_stats[1]:.3f}"
    )

    # Report the best threshold and apply it to get final predictions.
    best_preds = np.where(p_lens >= best_t, 2, 1)
    print(f"Pred label counts (TTA + threshold t={best_t:.2f}):", Counter(best_preds))

    # Since this branch uses custom TTA inference instead of
    # the generic evaluation function, validation loss is set manually.
    val_loss = 0.0
    acc = np.mean(best_preds == best_labels) * 100.0
    print(f"Accuracy (TTA + threshold): {acc:.2f}%")

    # Call the function export_failed_kis_cases to analyze the wrong prediction
    luma.export_failed_kids_cases(
        kids_folder=kids_folder,
        kids_filenames=kids_filenames,
        kids_images=kids_images,
        kids_images_proc=kids_images_proc,
        best_labels=best_labels,
        best_preds=best_preds,
        best_probs=best_probs,
        norm=1,
        output_root="failed_norm",
        cmap="inferno",
    )

    return {
        "val_loss": val_loss,
        "acc": acc,
        "best_labels": best_labels,
        "best_preds": best_preds,
        "best_probs": best_probs,
        "kids_filenames": kids_filenames,
        "eval_folder": kids_folder,
    }

########################################################################################################################
# Function: Build evaluation loader
########################################################################################################################
@luma.trace(label="Evaluation loader")
def build_evaluation_context(
    test_mode,
    kids_folder,
    two_class_folder,
    train_folder,
    test_loader,
    test_transform,
    cnn,
    device,
    kids_pre_cfg,
    two_class_pre_cfg,
):
    """
    Select and prepare the evaluation dataset according to the chosen mode.

    This helper decides which evaluation branch to use:
    - custom KiDS branch,
    - external two-class branch,
    - internal validation split.
    It returns a small context dictionary so the caller can continue
    with a uniform interface regardless of the selected mode.

    Parameters
    ----------
    test_mode : str
    Evaluation mode selected in the configuration.
    kids_folder : str
    Path to the KiDSlens folder.
    two_class_folder : str
    Path to the external two-class evaluation folder.
    train_folder : str
    Path to the main training folder, used as fallback evaluation source.
    test_loader : torch.utils.data.DataLoader
    Internal test DataLoader built from the simulated dataset.
    test_transform : callable
    Transform applied to evaluation images.
    cnn : torch.nn.Module
    CNN model used by the KiDSlens evaluation branch.
    device : str or torch.device
    Device used for inference.
    kids_pre_cfg : dict
    Preprocessing configuration for KiDSlens images.
    two_class_pre_cfg : dict
    Preprocessing configuration for the external two-class dataset.

    Returns
    -------
    dict
    Dictionary describing the selected evaluation branch, including the
    evaluation loader or prediction outputs depending on the mode.
    """
    # ----------------------------------------------------------------------------------------------
    # Choose evaluation dataset
    # ----------------------------------------------------------------------------------------------
    # This block selects which dataset to evaluate on, according to test_mode.
    if test_mode == "kids":
        kids_result = evaluate_on_kids(
            cnn=cnn,
            kids_folder=kids_folder,
            device=device,
            kids_pre_cfg=kids_pre_cfg,
        )

        if kids_result is not None:
            return {
                "mode": "kids",
                "eval_loader": None,
                "eval_folder": kids_result["eval_folder"],
                "kids_filenames": kids_result["kids_filenames"],
                "val_loss": kids_result["val_loss"],
                "acc": kids_result["acc"],
                "best_labels": kids_result["best_labels"],
                "best_preds": kids_result["best_preds"],
                "best_probs": kids_result["best_probs"],
            }

        return {
            "mode": "internal_fallback",
            "eval_loader": test_loader,
            "eval_folder": train_folder,
            "kids_filenames": None,
            "val_loss": None,
            "acc": None,
            "best_labels": None,
            "best_preds": None,
            "best_probs": None,
        }

    # This branch evaluates on a separate external two-class dataset.
    if test_mode == "two_class":
        if os.path.isdir(two_class_folder):
            print(f"Testing on 2-class folder: {two_class_folder}")
            ext_images, ext_labels = luma.load_fits_from_folder(
                two_class_folder,
                image_shape=(60, 60, 1),
                preprocess_cfg=two_class_pre_cfg,
            )

            print("2-class folder unique labels:", np.unique(ext_labels))
            print("2-class folder class counts:", Counter(ext_labels))

            # Wrap the external data in a PyTorch DataLoader.
            eval_loader = DataLoader(
                luma.CustomDataset(ext_images, ext_labels, transform=test_transform),
                batch_size=64,
                shuffle=False,
            )
            eval_folder = two_class_folder
        else:
            # Default branch: evaluate on the internal test split.
            print(f"2-class folder not found at {two_class_folder}. Using internal test set.")
            eval_loader = test_loader
            eval_folder = train_folder

        return {
            "mode": "loader",
            "eval_loader": eval_loader,
            "eval_folder": eval_folder,
            "kids_filenames": None,
            "val_loss": None,
            "acc": None,
            "best_labels": None,
            "best_preds": None,
            "best_probs": None,
        }

    print("Using internal test set.")
    return {
        "mode": "loader",
        "eval_loader": test_loader,
        "eval_folder": train_folder,
        "kids_filenames": None,
        "val_loss": None,
        "acc": None,
        "best_labels": None,
        "best_preds": None,
        "best_probs": None,
    }


########################################################################################################################
# Function: Evaluate with standard loader
########################################################################################################################
@luma.trace(label="Standard Loader")
def evaluate_with_selected_loader(cnn, eval_loader, device):
    """
    Evaluate the CNN on a standard DataLoader.

    This helper wraps the standard evaluation path used for:
    - the internal test split,
    - the external two-class dataset,
    - any future evaluation branch that can be represented by a DataLoader.

    Parameters
    ----------
    cnn : torch.nn.Module
        Trained CNN model used for evaluation.
    eval_loader : torch.utils.data.DataLoader
        DataLoader containing the evaluation dataset.
    device : str or torch.device
        Device used for inference.

    Returns
    -------
    dict
        Dictionary containing validation loss, accuracy, labels, predictions,
        and class probabilities.
    """
    val_loss, acc, best_labels, best_preds, best_probs = luma.evaluate_with_metrics(
        cnn,
        eval_loader,
        num_classes=3,
        device=device,
    )

    print("Evaluation completed.")
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Accuracy (argmax): {acc:.2f}%")
    print("True label counts:", Counter(best_labels))
    print("Pred label counts (argmax):", Counter(best_preds))
    print("Mean probs:", best_probs.mean(axis=0))

    # If class 2 is present in the ground truth, also report
    # the average predicted probabilities for those true lenses.
    if np.any(best_labels == 2):
        print("Mean probs on true class 2:", best_probs[best_labels == 2].mean(axis=0))

    return {
        "val_loss": val_loss,
        "acc": acc,
        "best_labels": best_labels,
        "best_preds": best_preds,
        "best_probs": best_probs,
    }


########################################################################################################################
# Function: Plot training curves
########################################################################################################################
@luma.trace(label="Training Curves")
def plot_training_curves_if_needed(train_losses, test_accuracies):
    """
    Plot training curves if training history is available.

    These plots are useful only when the current run actually performed
    training. If the model was loaded from disk, there is no new history
    to plot, so the function exits immediately.

    Parameters
    ----------
    train_losses : list or numpy.ndarray or None
        Sequence of training-loss values collected across epochs.
    test_accuracies : list or numpy.ndarray or None
        Sequence of evaluation accuracies collected across epochs.

    Returns
    -------
    None
        The function shows the plots if histories are available and does not
        return anything.
    """
    # If the model was trained during this run, plot:
    # - training loss over epochs
    # - test accuracy over epochs
    if train_losses is None or test_accuracies is None:
        return

    epochs_axis = np.arange(1, len(train_losses) + 1)

    plt.rc("font", size=11)
    plt.rc("axes", titlesize=13, labelsize=12)
    plt.rc("xtick", labelsize=10)
    plt.rc("ytick", labelsize=10)

    # Plot training loss
    plt.figure(figsize=(5.5, 4.5))
    plt.plot(epochs_axis, train_losses, color="tab:blue", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training loss over epochs")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.xlim(1, epochs_axis[-1])
    plt.tight_layout()
    plt.show()

    # Plot test accuracy
    plt.figure(figsize=(5.5, 4.5))
    plt.plot(epochs_axis, test_accuracies, color="tab:green", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Test accuracy over epochs")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.xlim(1, epochs_axis[-1])
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.show()

    print(f"Overall accuracy at the end of training: {test_accuracies[-1]:.2f}%")


########################################################################################################################
# Function: Plot final outputs
########################################################################################################################
@luma.trace(label="Plot final outputs")
def plot_final_outputs(cnn, train_loader, best_labels, best_preds, best_probs, device):
    """
    Plot training curves if training history is available.

    This helper keeps all final visual outputs together:
    - confusion matrix / ROC / summary plots through plot_metrics_rev(),
    - feature-map visualization for a qualitative look inside the CNN.

    Parameters
    ----------
    train_losses : list or numpy.ndarray or None
        Sequence of training-loss values collected across epochs.
    test_accuracies : list or numpy.ndarray or None
        Sequence of evaluation accuracies collected across epochs.

    Returns
    -------
    None
        The function shows the plots if histories are available and does not
        return anything.
    """
    # --------------------------------------------------------------------------------------------------
    # Plot metrics and feature maps
    # --------------------------------------------------------------------------------------------------
    # If predictions/probabilities are available, plot the final
    # classification metrics and visualize some CNN feature maps.
    if best_labels is None or best_preds is None or best_probs is None:
        return

    luma.plot_metrics_rev(best_labels, best_preds, best_probs, num_classes=3)
    luma.display_feature_maps(cnn, train_loader.dataset.images, device)


########################################################################################################################
# Function: Run statistical analysis
########################################################################################################################
@luma.trace(label="Statistical analysis")
########################################################################################################################
# Function: Run statistical analysis
########################################################################################################################
@luma.trace(label="Stat analysis")
def run_statistical_analysis(eval_folder, best_labels, best_preds, test_mode, kids_filenames=None):
    """
    Run the final metadata-based statistical analysis.

    This helper builds a tabular DataFrame from FITS headers for
    lens objects, balances correct and wrong predictions, trains
    classical tabular models, plots feature importance, and prints
    descriptive statistics.

    Parameters
    ----------
    eval_folder : str
    Folder containing the FITS files used in the current evaluation.
    best_labels : np.ndarray
    Ground-truth labels associated with the evaluation samples.
    best_preds : np.ndarray
    Predicted labels associated with the evaluation samples.
    test_mode : str
    Evaluation mode selected in the configuration.
    kids_filenames : list of str or None, optional
    Explicit FITS filenames aligned with best_labels and best_preds.
    This is especially important for the KiDSlens branch, where we
    want to preserve the exact inference order rather than relying
    on a fresh sorted folder traversal.

    Returns
    -------
    None
    The function prints and plots the analysis results.
    """

    print("\nSTARTING DATA ANALYSIS ON WRONG-CORRECT PREDICTIONS...")

    # ----------------------------------------------------------------------------------------------
    # Build the lens-only tabular dataset from FITS headers.
    # For KiDS mode, pass the explicit filenames tracked during inference
    # so that metadata rows stay aligned with labels and predictions.
    # ----------------------------------------------------------------------------------------------
    df_lens = luma.build_lens_param_dataframe(
        eval_folder,
        best_labels,
        best_preds,
        default_class=2 if test_mode == "kids" else None,
        filenames=kids_filenames if test_mode == "kids" else None,
    )

    if df_lens.empty:
        print("No class-2 lens objects available for statistical analysis.")
        return

    print("\nLens dataframe preview:")
    print(df_lens.head())
    print(f"\nNumber of lens rows: {len(df_lens)}")

    # ----------------------------------------------------------------------------------------------
    # Balance correct and wrong predictions so that the downstream
    # tabular classifiers are not dominated by the majority class.
    # ----------------------------------------------------------------------------------------------
    df_lens_bal = luma.balance_correct_wrong(df_lens, ratio=3)

    print("\nBalanced lens dataframe preview:")
    print(df_lens_bal.head())
    print(f"\nBalanced lens rows: {len(df_lens_bal)}")

    # ----------------------------------------------------------------------------------------------
    # Select the target column.
    # Here the tabular models predict whether the CNN was correct.
    # ----------------------------------------------------------------------------------------------
    target_col = "correct"

    # Exclude non-feature columns explicitly.
    # - idx is only an identifier
    # - filename is a string identifier added for robust alignment/debugging
    # - correct is the target
    feature_cols = [c for c in df_lens_bal.columns if c not in ["idx", "filename", target_col]]

    print("\nFeature columns used for tabular models:")
    print(feature_cols)

    # ----------------------------------------------------------------------------------------------
    # Train a set of classical tabular models on the FITS metadata.
    # ----------------------------------------------------------------------------------------------
    for model_type in ["logreg", "rf", "xgb", "svc", "knn", "gb", "hgb"]:
        print(f"\nRunning tabular model: {model_type}")

        clf, scaler, used_feature_cols, importances = luma.tabular_models_on_lens_params(
            df_lens_bal,
            model_type=model_type,
        )

        if importances is not None:
            luma.plot_feature_importances(
                used_feature_cols,
                importances,
                title_suffix=model_type.upper(),
                top_k=10,
            )

    # ----------------------------------------------------------------------------------------------
    # Print descriptive statistics for correctly classified lens objects.
    # ----------------------------------------------------------------------------------------------
    luma.analyze_correct_lens_stats(df_lens)


########################################################################################################################
# Function: Run pipeline
########################################################################################################################
@luma.trace(label="Run pipeline")
def run_pipeline(config):
    """
    Run the final statistical analysis on lens metadata.

    This is the high-level coordinator of the whole workflow.
    The goal is not to contain every implementation detail, but to read
    almost like a table of contents for the pipeline:
    1. setup,
    2. load data,
    3. compare stats,
    4. build model,
    5. load or train,
    6. evaluate,
    7. plot,
    8. run statistical analysis.

    Parameters
    ----------
    eval_folder : str
        Path to the folder used for the final evaluation dataset.
    best_labels : array-like
        Ground-truth labels associated with the evaluation samples.
    best_preds : array-like
        Predicted labels associated with the evaluation samples.
    test_mode : str
        Evaluation mode used in the current run.

    Returns
    -------
    None
        The function performs the statistical analysis, generates tabular-model
        outputs, and does not return anything.
    """

    # --------------------------------------------------------------------------------------------------
    # Setup
    # --------------------------------------------------------------------------------------------------
    # model_path:
    #   path of the saved neural network weights.
    #
    # device:
    #   chooses GPU ("cuda") if available, otherwise CPU.
    #   This is important because both inference and training use PyTorch tensors.
    model_path = config["model_path"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    do_stat_analysis = config["DO_STAT_ANALYSIS"]

    # --------------------------------------------------------------------------------------------------
    # Dataset paths
    # --------------------------------------------------------------------------------------------------
    # train_folder:
    #   folder containing the main training dataset.
    #
    # test_mode:
    #   selects which evaluation dataset to use:
    #   - "internal": the internal test split from the training dataset
    #   - "kids": external KiDSlens dataset
    #   - "two_class": external 2-class dataset
    #
    # kids_folder / two_class_folder:
    #   folders for external evaluation datasets.
    #
    # eval_folder:
    #   keeps track of the folder currently being used for the final
    #   analysis of predicted lenses.
    train_folder = config["train_folder"]
    test_mode = config["test_mode"]
    kids_folder = config["kids_folder"]
    two_class_folder = config["two_class_folder"]

    # --------------------------------------------------------------------------------------------------
    # Training hyperparameters and preprocessing blocks
    # --------------------------------------------------------------------------------------------------
    # This block loads the training images and their labels from the
    # training folder. The expected image shape is (60, 60, 1),
    # meaning grayscale 60x60 images with one channel.
    train_params = config["train_params"]
    pre_cfg = config["preprocessing"]
    train_pre_cfg = pre_cfg["training"]
    kids_pre_cfg = pre_cfg["kids"]
    two_class_pre_cfg = pre_cfg["two_class"]

    # --------------------------------------------------------------------------------------------------
    # Load training data
    # --------------------------------------------------------------------------------------------------
    # Load the simulated training dataset, compute normalization statistics
    # and build train/test loaders.
    use_augmentation = train_params.get("use_augmentation", True)
    train_bundle = prepare_training_data(train_folder, train_pre_cfg, use_augmentation)
    labels = train_bundle["labels"]
    mean_sim = train_bundle["mean_sim"]
    std_sim = train_bundle["std_sim"]
    train_loader = train_bundle["train_loader"]
    test_loader = train_bundle["test_loader"]
    test_transform = train_bundle["test_transform"]

    # --------------------------------------------------------------------------------------------------
    # Optional comparison with KiDSlens statistics
    # --------------------------------------------------------------------------------------------------
    # This block checks whether the KiDSlens folder exists.
    # If it exists, the script loads the KiDS images and compares their
    # global mean/std with the simulated dataset.
    #
    # This is useful to understand how different the real external data
    # distribution is from the simulated training data.
    compare_kids_statistics(kids_folder, mean_sim, std_sim)

    # --------------------------------------------------------------------------------------------------
    # Build model and either load it or train it
    # --------------------------------------------------------------------------------------------------
    # Prepare the neural-network side of the pipeline.
    model_bundle = build_model_context(labels, device)
    cnn = model_bundle["cnn"]
    class_weights = model_bundle["class_weights"]

    # Decide whether to reuse a saved model or train a fresh one.
    model_state = load_or_train_model(
        cnn=cnn,
        model_path=model_path,
        train_loader=train_loader,
        test_loader=test_loader,
        train_params=train_params,
        device=device,
        class_weights=class_weights,
    )

    train_losses = model_state["train_losses"]
    test_accuracies = model_state["test_accuracies"]
    best_labels = model_state["best_labels"]
    best_preds = model_state["best_preds"]
    best_probs = model_state["best_probs"]
    acc = model_state["acc"]
    eval_folder = train_folder

    eval_context = build_evaluation_context(
        test_mode=test_mode,
        kids_folder=kids_folder,
        two_class_folder=two_class_folder,
        train_folder=train_folder,
        test_loader=test_loader,
        test_transform=test_transform,
        cnn=cnn,
        device=device,
        kids_pre_cfg=kids_pre_cfg,
        two_class_pre_cfg=two_class_pre_cfg,
    )

    # --------------------------------------------------------------------------------------------------
    # If the model was loaded from disk, run a separate evaluation step
    # --------------------------------------------------------------------------------------------------
    if not model_state["trained_now"]:
        # When the model is loaded from disk, we still need to evaluate it
        # on the dataset selected by the configuration.
        eval_context = build_evaluation_context(
            test_mode=test_mode,
            kids_folder=kids_folder,
            two_class_folder=two_class_folder,
            train_folder=train_folder,
            test_loader=test_loader,
            test_transform=test_transform,
            cnn=cnn,
            device=device,
            kids_pre_cfg=kids_pre_cfg,
            two_class_pre_cfg=two_class_pre_cfg,
        )

        eval_folder = eval_context["eval_folder"]

        if eval_context["mode"] == "kids":
            best_labels = eval_context["best_labels"]
            best_preds = eval_context["best_preds"]
            best_probs = eval_context["best_probs"]
            acc = eval_context["acc"]
        else:
            # Generic loader-based evaluation branch.
            eval_result = evaluate_with_selected_loader(
                cnn=cnn,
                eval_loader=eval_context["eval_loader"],
                device=device,
            )
            best_labels = eval_result["best_labels"]
            best_preds = eval_result["best_preds"]
            best_probs = eval_result["best_probs"]
            acc = eval_result["acc"]

    # --------------------------------------------------------------------------------------------------
    # Plot training curves only if model trained now
    # --------------------------------------------------------------------------------------------------
    # If the model was trained during this run, plot:
    # - training loss over epochs
    # - test accuracy over epochs
    plot_training_curves_if_needed(train_losses, test_accuracies)

    # --------------------------------------------------------------------------------------------------
    # Plot final metrics and feature maps
    # --------------------------------------------------------------------------------------------------
    # Plot final classification outputs and a qualitative feature-map view.
    plot_final_outputs(cnn, train_loader, best_labels, best_preds, best_probs, device)

    # --------------------------------------------------------------------------------------------------
    # Statistical analysis
    # --------------------------------------------------------------------------------------------------
    # This final block builds a tabular dataset of lens parameters and
    # explores whether metadata/features help explain correct vs wrong
    # CNN classifications.
    # ----------------------------------------------------------------------------------------------
    # Run final statistical analysis if requested
    # ----------------------------------------------------------------------------------------------
    kids_filenames = None

    if do_stat_analysis == 1:
        if test_mode == "kids":
            kids_filenames = eval_context.get("kids_filenames")

        # Launch the tabular statistical analysis on FITS metadata.
        run_statistical_analysis(
            eval_folder,
            best_labels,
            best_preds,
            test_mode,
            kids_filenames=kids_filenames,
        )
    else:
        print("Skipping DATA ANALYSIS...")

    return {
        "acc": acc,
        "best_labels": best_labels,
        "best_preds": best_preds,
        "best_probs": best_probs,
        "eval_folder": eval_folder,
    }

########################################################################################################################
# Function: Load runtime configuration
########################################################################################################################
@luma.trace(label="Load runtime config")
def load_runtime_config(config_path="settings.json", debug=None, verbose=0):
    """
    Load the runtime configuration, resolve defaults, and apply CLI overrides.

    This helper extends the original configuration-loading logic already
    used by the legacy pipeline entry point. The goal is to centralize
    every runtime-level adjustment in a single place so that:
    - the historical full pipeline can still run exactly as before,
    - the new CLI subcommands can reuse the same normalized config,
    - command-line flags such as debug and verbose can override the
      JSON configuration without duplicating logic in main.py.

    Parameters
    ----------
    config_path : str, optional
        Path to the JSON configuration file.
    debug : bool or None, optional
        Optional override for the decorator debug flag.
        If None, the existing value defined in the configuration file
        is preserved.
    verbose : int, optional
        Verbosity level passed from the CLI.
        This value is stored in the runtime configuration so that future
        helpers or workflows can use it to print progressively more
        detailed diagnostic information.

    Returns
    -------
    dict
        Fully normalized runtime configuration dictionary, including:
        - base configuration loaded from disk,
        - resolved project defaults,
        - optional CLI overrides,
        - synchronized decorator tracing flag.
    """
    # --------------------------------------------------------------------------------------------------
    # Load the base JSON configuration from disk.
    # This reuses the original configuration loader already present in the
    # pipeline module so that file reading and validation behavior stay
    # fully consistent with the legacy workflow.
    # --------------------------------------------------------------------------------------------------
    config = load_config(config_path)

    # --------------------------------------------------------------------------------------------------
    # Resolve project defaults so that all downstream helpers can rely on
    # a complete configuration dictionary.
    # --------------------------------------------------------------------------------------------------
    config = resolve_config_defaults(config)

    # --------------------------------------------------------------------------------------------------
    # Apply command-line overrides only when explicitly requested.
    # If debug is None, the value from the JSON configuration remains
    # untouched, preserving the historical behavior of the project.
    # --------------------------------------------------------------------------------------------------
    if debug is not None:
        config["decorator_debug"] = debug

    # Store verbosity inside the runtime configuration.
    # At the moment this value is mostly informational, but keeping it
    # here makes it easy to propagate logging behavior to future helpers.
    config["verbose"] = verbose

    # --------------------------------------------------------------------------------------------------
    # Synchronize the global decorator debug flag used by the LUMA
    # decorators module with the effective runtime configuration.
    # --------------------------------------------------------------------------------------------------
    luma.set_decorator_debug(config["decorator_debug"])

    return config


########################################################################################################################
# Function: Prepare only
########################################################################################################################
@luma.trace(label="Prepare only")
def prepare_only(config):
    """
    Prepare the simulated training dataset without running the full pipeline.

    This helper isolates the data-preparation part of the workflow so that
    CLI subcommands such as:
    - prepare,
    - data inspection,
    - config validation with data access,
    can reuse the exact same preparation logic without triggering model
    building, training, evaluation, plotting, or statistical analysis.

    Parameters
    ----------
    config : dict
        Fully resolved runtime configuration dictionary.

    Returns
    -------
    dict
        Dictionary containing the full prepared training bundle, including:
        images, labels, normalization statistics, transforms, and
        train/test loaders.
    """
    # --------------------------------------------------------------------------------------------------
    # Extract the relevant configuration blocks for the training dataset.
    # The training-preprocessing section is kept separate from the KiDS
    # and two-class evaluation preprocessing settings.
    # --------------------------------------------------------------------------------------------------
    train_params = config["train_params"]
    pre_cfg = config["preprocessing"]
    train_pre_cfg = pre_cfg["training"]

    # Read the data-augmentation flag from the normalized training block.
    use_augmentation = train_params.get("use_augmentation", True)

    # --------------------------------------------------------------------------------------------------
    # Reuse the original helper that loads the simulated FITS dataset,
    # computes normalization statistics, creates transforms, and builds
    # train/test loaders.
    # --------------------------------------------------------------------------------------------------
    train_bundle = prepare_training_data(
        train_folder=config["train_folder"],
        train_pre_cfg=train_pre_cfg,
        use_augmentation=use_augmentation,
    )

    return train_bundle


########################################################################################################################
# Function: Train only
########################################################################################################################
@luma.trace(label="Train only")
def train_only(config):
    """
    Run only the model-building and load/train stage of the workflow.

    This helper is designed for the CLI command dedicated to training.
    Its role is to:
    - prepare the simulated training dataset,
    - build the CNN model and class weights,
    - load an existing checkpoint if available or train from scratch,
    - return the training state without forcing the full downstream
      evaluation, plotting, or statistical-analysis stages.

    Parameters
    ----------
    config : dict
        Fully resolved runtime configuration dictionary.

    Returns
    -------
    dict
        Dictionary containing:
        - training state,
        - metric histories if training happened now,
        - best labels, predictions, and probabilities when available,
        - final accuracy if available,
        - the prepared training bundle,
        - the instantiated CNN model,
        - the selected device.
    """
    # --------------------------------------------------------------------------------------------------
    # Select the device used for model construction and training.
    # CUDA is preferred whenever available, otherwise the code falls back
    # to CPU execution.
    # --------------------------------------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --------------------------------------------------------------------------------------------------
    # Prepare the simulated training dataset.
    # This returns images, labels, normalization statistics, transforms,
    # and train/test loaders.
    # --------------------------------------------------------------------------------------------------
    train_bundle = prepare_only(config)
    labels = train_bundle["labels"]

    # --------------------------------------------------------------------------------------------------
    # Build the model context.
    # This includes:
    # - CNN architecture,
    # - class weights for imbalance handling,
    # - basic model summary and warning setup.
    # --------------------------------------------------------------------------------------------------
    model_bundle = build_model_context(labels, device)
    cnn = model_bundle["cnn"]
    class_weights = model_bundle["class_weights"]

    # --------------------------------------------------------------------------------------------------
    # Either load the existing model from disk or train it from scratch.
    # The original helper already encapsulates this decision and returns
    # the relevant training state.
    # --------------------------------------------------------------------------------------------------
    model_state = load_or_train_model(
        cnn=cnn,
        model_path=config["model_path"],
        train_loader=train_bundle["train_loader"],
        test_loader=train_bundle["test_loader"],
        train_params=config["train_params"],
        device=device,
        class_weights=class_weights,
    )

    # Attach additional context so the CLI layer and future helpers can
    # continue working without recomputing objects that are already ready.
    model_state["train_bundle"] = train_bundle
    model_state["cnn"] = cnn
    model_state["device"] = device

    return model_state


########################################################################################################################
# Function: Evaluate only
########################################################################################################################
@luma.trace(label="Evaluate only")
def evaluate_only(config):
    """
    Run only the evaluation stage of the workflow.

    This helper focuses on the evaluation logic without executing the
    entire historical pipeline end-to-end. Internally it:
    - prepares the simulated training dataset,
    - builds the CNN model,
    - loads existing weights or trains if no checkpoint is available,
    - selects the appropriate evaluation branch,
    - returns the final evaluation outputs.

    The helper is intentionally designed to support different evaluation
    modes already present in the project:
    - KiDSlens custom evaluation,
    - external two-class dataset evaluation,
    - internal validation-split fallback.

    Parameters
    ----------
    config : dict
        Fully resolved runtime configuration dictionary.

    Returns
    -------
    dict
        Dictionary containing evaluation outputs such as:
        validation loss, accuracy, labels, predictions, probabilities,
        filenames when relevant, evaluation folder, and mode.
    """
    # --------------------------------------------------------------------------------------------------
    # The evaluation workflow still requires a valid model context.
    # For now, we reuse the train-only helper so that model loading /
    # training behavior remains exactly aligned with the original code.
    # --------------------------------------------------------------------------------------------------
    model_state = train_only(config)

    # Recover the objects needed by the evaluation layer.
    train_bundle = model_state["train_bundle"]
    cnn = model_state["cnn"]
    device = model_state["device"]

    # --------------------------------------------------------------------------------------------------
    # Build the evaluation context according to the configured test mode.
    # This helper already knows how to dispatch between:
    # - KiDS custom branch,
    # - two-class external branch,
    # - internal test fallback.
    # --------------------------------------------------------------------------------------------------
    eval_context = build_evaluation_context(
        test_mode=config["test_mode"],
        kids_folder=config["kids_folder"],
        two_class_folder=config["two_class_folder"],
        train_folder=config["train_folder"],
        test_loader=train_bundle["test_loader"],
        test_transform=train_bundle["test_transform"],
        cnn=cnn,
        device=device,
        kids_pre_cfg=config["preprocessing"]["kids"],
        two_class_pre_cfg=config["preprocessing"]["two_class"],
    )

    # --------------------------------------------------------------------------------------------------
    # If the evaluation branch is the dedicated KiDS one, the helper
    # already returns the final predictions and statistics.
    # --------------------------------------------------------------------------------------------------
    if eval_context["mode"] == "kids":
        return eval_context

    # --------------------------------------------------------------------------------------------------
    # Otherwise, evaluation proceeds through the generic loader-based path.
    # This is used for:
    # - the external two-class folder,
    # - the internal validation split,
    # - fallback contexts represented as DataLoaders.
    # --------------------------------------------------------------------------------------------------
    eval_result = evaluate_with_selected_loader(
        cnn=cnn,
        eval_loader=eval_context["eval_loader"],
        device=device,
    )

    # Attach a few contextual fields so that downstream helpers, including
    # the statistical-analysis command, know which folder and branch were
    # effectively used during evaluation.
    eval_result["mode"] = eval_context["mode"]
    eval_result["eval_folder"] = eval_context["eval_folder"]
    eval_result["kids_filenames"] = eval_context.get("kids_filenames")

    return eval_result


########################################################################################################################
# Function: Predict only
########################################################################################################################
@luma.trace(label="Predict only")
def predict_only(config):
    """
    Run the prediction-oriented branch of the workflow.

    At the current stage of the refactor, prediction is represented by the
    same evaluation machinery used to compute final probabilities and class
    assignments. The difference is semantic:
    this helper is intended for CLI usage where the user is primarily
    interested in obtaining predictions rather than training curves or the
    full legacy orchestration.

    Parameters
    ----------
    config : dict
        Fully resolved runtime configuration dictionary.

    Returns
    -------
    dict
        Dictionary containing prediction-oriented outputs such as:
        labels, predicted classes, class probabilities, and contextual
        information about the evaluation branch used.
    """
    # --------------------------------------------------------------------------------------------------
    # Reuse the evaluation helper because it already returns the prediction
    # products that matter for inference-oriented commands.
    # --------------------------------------------------------------------------------------------------
    result = evaluate_only(config)

    return result


########################################################################################################################
# Function: Stats only
########################################################################################################################
@luma.trace(label="Stats only")
def stats_only(config):
    """
    Run only the final metadata-based statistical analysis.

    This helper is intended for CLI usage when the user wants to execute
    the tabular post-analysis stage without explicitly invoking the full
    legacy pipeline command. Internally, it:
    - runs the evaluation branch needed to produce labels and predictions,
    - determines the correct evaluation folder,
    - forwards everything to the existing statistical-analysis helper.

    Parameters
    ----------
    config : dict
        Fully resolved runtime configuration dictionary.

    Returns
    -------
    dict
        Dictionary containing the evaluation outputs used as input for the
        statistical analysis.
    """
    # --------------------------------------------------------------------------------------------------
    # The statistical analysis depends on the final evaluation products:
    # ground-truth labels, predictions, and the effective evaluation
    # folder associated with the selected branch.
    # --------------------------------------------------------------------------------------------------
    result = evaluate_only(config)

    eval_folder = result.get("eval_folder", config["train_folder"])
    best_labels = result["best_labels"]
    best_preds = result["best_preds"]
    kids_filenames = result.get("kids_filenames")

    # --------------------------------------------------------------------------------------------------
    # Launch the original metadata-based statistical analysis using the
    # outputs produced by the evaluation helper.
    # --------------------------------------------------------------------------------------------------
    run_statistical_analysis(
        eval_folder=eval_folder,
        best_labels=best_labels,
        best_preds=best_preds,
        test_mode=config["test_mode"],
        kids_filenames=kids_filenames,
    )

    return result


########################################################################################################################
# Main
########################################################################################################################
def main(config_path="settings.json"):
    """
    Run the configuration-driven pipeline entry point.

    Parameters
    ----------
    config_path : str, optional
        Path to the JSON configuration file.

    Returns
    -------
    None
        The function loads the configuration, resolves defaults, runs the
        pipeline, and does not return anything.
    """
    config = load_config(config_path)
    config = resolve_config_defaults(config)

    luma.set_decorator_debug(config["decorator_debug"])
    run_pipeline(config)


if __name__ == "__main__":
    main()