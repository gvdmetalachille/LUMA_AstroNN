"""
luma_data_utils.py

Data-loading and preprocessing utilities for the LUMA project.

This module provides:
- loading FITS images from folders,
- preprocessing of astronomical images,
- inference-time FITS loading,
- image enhancement and normalization helpers,
- test-time augmentation,
- dataset statistics for normalization,
- torchvision transforms,
- a custom PyTorch Dataset,
- dataloaders for train/test splits,
- sample visualization utilities,
- loading of alternative FITS datasets.
"""

__version__ = "1.0.0-beta.3"

########################################################################################################################
# Libraries
########################################################################################################################

# os is used for directory traversal and path creation.
import os

# Matplotlib is used to visualize example images from the dataset.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# NumPy is used for numerical operations and array manipulation.
import numpy as np

# FITS files are opened through astropy.
from astropy.io import fits

# train_test_split is used to generate train/test subsets.
from sklearn.model_selection import train_test_split

# PyTorch Dataset and DataLoader are used for model training pipelines.
from torch.utils.data import DataLoader, Dataset

# torchvision transforms are used for augmentation and normalization.
import torchvision.transforms as transforms

# cv2
import cv2

from .luma_decorators import set_decorator_debug, helper, trace, default


########################################################################################################################
# Function: Load FITS dataset from folder
########################################################################################################################
def load_fits_from_folder(folder_path, image_shape=(60, 60, 1), preprocess_cfg=None):
    """
    Load FITS images and labels from a folder and preprocess them for training.

    For each FITS file, the function:
    - reads the primary HDU image,
    - preprocesses the image,
    - center-crops it to 60x60 if needed,
    - expands the channel dimension,
    - reads the class label from the FITS header.

    Parameters
    ----------
    folder_path : str
        Path to the folder containing FITS files.
    image_shape : tuple, optional
        Expected output shape. The current implementation effectively uses
        a single-channel 60x60 output.
    preprocess_cfg : dict or None, optional
        Optional preprocessing configuration dictionary. If omitted,
        the function falls back to the historical project defaults.

    Returns
    -------
    tuple
        A tuple containing:
        - images : np.ndarray of shape [N, 60, 60, 1]
        - labels : np.ndarray of shape [N]
    """

    images, labels = [], []

    # If no preprocessing configuration is provided, use the same
    # default values that were historically hardcoded in this loader.
    preprocess_cfg = preprocess_cfg or {}

    # Extract preprocessing parameters with safe defaults.
    gamma = preprocess_cfg.get("gamma", 0.5)
    percentile = preprocess_cfg.get("percentile", 99)
    blur_kernelsize = preprocess_cfg.get("blur_kernelsize", 2)
    blur_method = preprocess_cfg.get("blur_method", "median")

    # Iterate over files in the folder.
    # Iterate over files in the folder.
    for fname in os.listdir(folder_path):

        # Keep only FITS-like files.
        if not fname.lower().endswith((".fits", ".fit", ".fz")):
            continue

        # Full path for the current file.
        fpath = os.path.join(folder_path, fname)

        try:
            # Read image data and metadata from the primary HDU.
            with fits.open(fpath) as hdul:
                hdu = hdul[0]
                kids_image = hdu.data
                header = hdu.header

            # Skip files with empty image data.
            if kids_image is None:
                print(f"Warning: empty image data in {fpath}. Skipping file.")
                continue

            # Ensure the class label is present.
            if "CLASS" not in header:
                print(f"Warning: missing CLASS keyword in {fpath}. Skipping file.")
                continue

            # Apply the project-specific preprocessing pipeline.
            img = preprocess_fits_image(
                kids_image,
                gamma=gamma,
                percentile=percentile,
                blur_kernelsize=blur_kernelsize,
                blur_method=blur_method,
            )

            ########################################################################################################
            # Ensure spatial size is 60x60
            ########################################################################################################
            if img.shape != (60, 60):
                h, w = img.shape
                start_y = max((h - 60) // 2, 0)
                start_x = max((w - 60) // 2, 0)
                img = img[start_y:start_y + 60, start_x:start_x + 60]

            # Skip files that still do not match the expected shape.
            if img.shape != (60, 60):
                print(f"Warning: unexpected image shape {img.shape} in {fpath}. Skipping file.")
                continue

            # Add the explicit single-channel axis: (H, W) -> (H, W, 1)
            img = img[:, :, None]

            # Store the image as float32.
            images.append(img.astype(np.float32))

            # Read the class label from the FITS header.
            label = int(str(header["CLASS"]).strip())
            labels.append(label)

        except Exception as e:
            print(f"Warning: could not process FITS file {fpath}: {e}")
            continue

    # Stack all images into a single array.
    images = np.stack(images, axis=0).astype(np.float32)

    # Convert labels to NumPy int64 array.
    labels = np.array(labels, dtype=np.int64)

    # Print a short diagnostic summary.
    print("After preprocess, min/max:", images.min(), images.max())
    print("Shape images:", images.shape)
    print("Unique labels:", np.unique(labels))

    return images, labels


########################################################################################################################
# Function: Load FITS data for inference
########################################################################################################################
def load_fits_from_folder_inference(folder_path, image_shape=(60, 60, 1), assigned_label=2):
    """
    Load FITS images for inference-time processing.

    Unlike the training loader, this function:
    - loads images without the full preprocessing pipeline,
    - assigns the same label to all images,
    - keeps track of filenames,
    - reshapes images if needed.

    Parameters
    ----------
    folder_path : str
        Directory containing FITS files.
    image_shape : tuple, optional
        Desired output shape.
    assigned_label : int, optional
        Label assigned to all loaded images.

    Returns
    -------
    tuple
        A tuple containing:
        - images : np.ndarray
        - labels : np.ndarray
        - filenames : list of str
    """

    images = []
    labels = []
    filenames = []

    for filename in os.listdir(folder_path):
        if not filename.lower().endswith(".fits"):
            continue

        file_path = os.path.join(folder_path, filename)

        try:
            with fits.open(file_path) as hdul:
                data = hdul[0].data

            # Skip empty HDUs.
            if data is None:
                print(f"Warning: empty image data in {file_path}. Skipping file.")
                continue

            data = np.array(data, dtype=np.float32)

            # If the image is 2D, add a channel axis.
            if data.ndim == 2:
                data = np.expand_dims(data, axis=-1)

            # Resize to the requested shape if needed.
            if image_shape is not None and data.shape != image_shape:
                if len(image_shape) == 3:
                    target_h, target_w, _ = image_shape
                else:
                    target_h, target_w = image_shape

                data = resize_to_fixed(
                    target_h=target_h,
                    target_w=target_w,
                    images=data,
                    method="auto",
                )[0]

            images.append(data)
            labels.append(assigned_label)
            filenames.append(filename)

        except Exception as e:
            print(f"Warning: could not process FITS file {file_path}: {e}")
            continue

    return (
        np.array(images, dtype=np.float32),
        np.array(labels, dtype=np.int64),
        filenames,
    )


########################################################################################################################
# Function: Convert image to 8-bit
########################################################################################################################
def convert_image_8bit(img_float):
    """
    Convert a floating-point grayscale image to 8-bit range [0, 255].

    Parameters
    ----------
    img_float : np.ndarray
        Input image as floating-point values.

    Returns
    -------
    np.ndarray
        8-bit image.
    """

    img = img_float.astype(np.float32)
    min_val = img.min()
    max_val = img.max()

    # Normalize only if the image is not already in the [0, 1] range.
    if max_val > 1.0 or min_val < 0.0:
        img = (img - min_val) / (max_val - min_val + 1e-12)

    img_8bit = (img * 255).clip(0, 255).astype(np.uint8)
    return img_8bit

########################################################################################################################
# Function: Resize to fixed
########################################################################################################################

def resize_to_fixed(target_h, target_w, images, method='auto'):
    """
    Resize a batch of grayscale images to a fixed spatial size.
    Supports shapes: (N, H, W, 1), (N, H, W), or single (H, W).
    """
    import numpy as np
    import cv2

    # ------------------------------------------------------------------
    # Normalize input: single image or single 2D array
    # ------------------------------------------------------------------
    if images.ndim == 2:
        # Single image (H, W)
        images = images[np.newaxis, :, :, np.newaxis]  # (1, H, W, 1)
    elif images.ndim == 3:
        # Could be (N, H, W) or (H, W, 1)
        if images.shape[2] == 1:
            # (H, W, 1) -> treat as single image
            images = images[np.newaxis, :, :, :]  # (1, H, W, 1)
        # else: (N, H, W) -> already correct, convert to (N, H, W, 1)
        else:
            images = images[:, :, :, np.newaxis]  # (N, H, W, 1)
    elif images.ndim == 4 and images.shape[3] == 1:
        # (N, H, W, 1) -> already correct
        pass
    else:
        raise ValueError(
            f"Unsupported input shape: {images.shape}. "
            "Expected (H, W), (N, H, W), or (N, H, W, 1)."
        )

    n_imgs = images.shape[0]
    resized = np.zeros((n_imgs, target_h, target_w, 1), dtype=images.dtype)

    for i in range(n_imgs):
        img = images[i, :, :, 0]  # (H_in, W_in)
        h_in, w_in = img.shape

        if h_in == target_h and w_in == target_w:
            resized[i, :, :, 0] = img
            continue

        scale_h = float(target_h) / float(h_in)
        scale_w = float(target_w) / float(w_in)
        is_integer = (np.isclose(scale_h, int(round(scale_h))) and
                      np.isclose(scale_w, int(round(scale_w))))

        if method == 'auto':
            interp = cv2.INTER_NEAREST if is_integer else cv2.INTER_LINEAR
        elif method == 'nearest':
            interp = cv2.INTER_NEAREST
        elif method == 'bilinear':
            interp = cv2.INTER_LINEAR
        elif method == 'bicubic':
            interp = cv2.INTER_CUBIC
        else:
            raise ValueError(f"Unsupported method: {method}")

        img_resized = cv2.resize(img, (target_w, target_h),
                                 interpolation=interp)
        img_resized = np.clip(img_resized, 0.0, 1.0)
        resized[i, :, :, 0] = img_resized

    return resized


########################################################################################################################
# Function: Resize to target
########################################################################################################################

def resize_to_target(images, target_shape, method='auto'):
    """
    Convenience wrapper: resize a batch of images to a target shape.

    Parameters
    ----------
    images : np.ndarray
        Input batch of images
    target_shape : tuple
        Target shape (H, W) or (H, W, 1)
    method : str, default='auto'
        Interpolation method

    Returns
    -------
    np.ndarray, shape (N, H, W, 1)
    """
    if len(target_shape) == 3:
        target_h, target_w, _ = target_shape
    else:
        target_h, target_w = target_shape

    return resize_to_fixed(
        target_h=target_h, target_w=target_w,
        images=images, method=method
    )

########################################################################################################################
# Function: Resize square
########################################################################################################################

def resize_square(images, target_size, method='auto'):
    """
    Convenience wrapper: resize images to a square target_size x target_size.

    Parameters
    ----------
    images : np.ndarray
        Input batch of images
    target_size : int
        Size of the square output
    method : str, default='auto'
        Interpolation method

    Returns
    -------
    np.ndarray, shape (N, target_size, target_size, 1)
    """
    return resize_to_fixed(
        target_h=target_size, target_w=target_size,
        images=images, method=method
    )


########################################################################################################################
# Function: Recommend resize method
########################################################################################################################

def recommend_resize_method(images, target_h, target_w):
    """
    Analyze input image shapes and recommend the best resize method.

    Parameters
    ----------
    images : np.ndarray
        Input batch
    target_h : int
        Target height
    target_w : int
        Target width

    Returns
    -------
    dict
        Dictionary with recommendations:
        {
            'recommended_method': str,
            'is_integer_scale': bool,
            'scale_factor': tuple (scale_h, scale_w),
            'data_loss_estimate': str
        }
    """
    img = images[0]
    if img.ndim == 3 and img.shape[2] == 1:
        h_in, w_in = img.shape[:2]
    else:
        h_in, w_in = img.shape[:2]

    scale_h = float(target_h) / float(h_in)
    scale_w = float(target_w) / float(w_in)

    is_integer = (np.isclose(scale_h, int(round(scale_h))) and
                  np.isclose(scale_w, int(round(scale_w))))

    if is_integer:
        method = 'nearest'
        loss = 'None (exact pixel replication, no interpolation)'
    elif scale_h < 0.5 or scale_w < 0.5:
        # Downsampling >>2 rischia aliasing, bicubico è più smooth
        method = 'bicubic'
        loss = 'Moderate (significant downsampling, bicubic to reduce aliasing)'
    else:
        method = 'bilinear'
        loss = 'Low (mild scale change, bilinear preserves edges)'

    return {
        'recommended_method': method,
        'is_integer_scale': is_integer,
        'scale_factor': (scale_h, scale_w),
        'data_loss_estimate': loss,
        'input_shape': (h_in, w_in),
        'output_shape': (target_h, target_w)
    }

########################################################################################################################
# Function: Blur image
########################################################################################################################
def blur_image(image, kernelsize=3, method="median"):
    """
    Apply a smoothing filter to an image.

    Parameters
    ----------
    image : np.ndarray
        Input image.
    kernelsize : int, optional
        Size of the filtering kernel.
    method : str, optional
        Blur method: 'median' or 'mean'.

    Returns
    -------
    np.ndarray
        Smoothed image.

    Raises
    ------
    ValueError
        If the selected method is not supported.
    """

    from scipy.ndimage import median_filter, uniform_filter

    method = method.lower()

    if method == "median":
        return median_filter(image, size=kernelsize, mode="reflect")
    elif method == "mean":
        return uniform_filter(image, size=kernelsize, mode="reflect")
    else:
        raise ValueError("Unknown method. Use 'median' or 'mean'.")


########################################################################################################################
# Function: Enhance weak structures
########################################################################################################################
def enhance_weak_structures(image, method="power", gamma=0.5, percentile=90):
    """
    Enhance faint structures in an image using percentile stretching and non-linear scaling.

    Parameters
    ----------
    image : np.ndarray
        Input image.
    method : str, optional
        Enhancement type: 'power' or 'log'.
    gamma : float, optional
        Gamma exponent used when method='power'.
    percentile : int or float, optional
        Percentile-based clipping control.

    Returns
    -------
    np.ndarray
        Enhanced image.

    Raises
    ------
    ValueError
        If the selected method is not supported.
    """

    # Build a symmetric clipping interval around the central portion of the distribution.
    lower_percentile = (100 - percentile) // 2
    upper_percentile = 100 - lower_percentile

    pmin = np.percentile(image, lower_percentile)
    pmax = np.percentile(image, upper_percentile)

    img = image.astype(np.float32)

    # Normalize the image into [0, 1] inside the selected percentile range.
    normalized_image = (img - pmin) / (pmax - pmin + 1e-12)

    # Clip values outside the range explicitly.
    normalized_image[img < pmin] = 0
    normalized_image[img > pmax] = 1

    # Apply non-linear enhancement.
    if method == "power":
        enhanced_image = np.power(normalized_image, gamma)
    elif method == "log":
        enhanced_image = np.log1p(normalized_image) / np.log1p(1.0)
    else:
        raise ValueError('Unknown method. Use "power" or "log".')

    return enhanced_image


########################################################################################################################
# Function: Preprocess a FITS image
########################################################################################################################
def preprocess_fits_image(
    kids_image,
    gamma=0.5,
    percentile=90,
    blur_kernelsize=5,
    blur_method="mean",
):
    """
    Preprocess a raw FITS image for CNN input.

    Processing steps
    ----------------
    - convert to float32,
    - replace NaN values with 0,
    - clip negative values to 0,
    - enhance faint structures,
    - smooth the image,
    - convert to 8-bit,
    - rescale again to [0, 1].

    Parameters
    ----------
    kids_image : np.ndarray
        Raw FITS image.
    gamma : float, optional
        Gamma used in the enhancement step.
    percentile : int or float, optional
        Percentile span used for contrast stretching.
    blur_kernelsize : int, optional
        Kernel size for the blur step.
    blur_method : str, optional
        Blur method: 'mean' or 'median'.

    Returns
    -------
    np.ndarray
        Preprocessed image as float32 in the [0, 1] range.
    """

    img = kids_image.astype(np.float32)

    # Replace missing values with zero.
    img[np.isnan(img)] = 0.0

    # Negative values are clipped to zero.
    img[img < 0.0] = 0.0

    # Enhance weak astronomical structures.
    img = enhance_weak_structures(
        img,
        method="power",
        gamma=gamma,
        percentile=percentile,
    )

    # Apply smoothing to reduce local noise.
    img = blur_image(
        img,
        kernelsize=blur_kernelsize,
        method=blur_method,
    )

    # Convert to 8-bit then back to float [0, 1].
    img_8bit = convert_image_8bit(img)
    img_float = img_8bit.astype(np.float32) / 255.0

    return img_float


########################################################################################################################
# Function: Alternative KiDS preprocessing
########################################################################################################################
def preprocess_kids_image(img, eps=1e-8):
    """
    Apply an alternative preprocessing based on percentile scaling and arcsinh stretch.

    Parameters
    ----------
    img : np.ndarray
        Input image.
    eps : float, optional
        Small numerical constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        Rescaled image in the [0, 1] range.
    """

    x = img.astype(np.float32)

    # Estimate a robust background and scale from percentiles.
    p50 = np.percentile(x, 50)
    p99 = np.percentile(x, 99)

    x = x - p50
    scale = max(p99 - p50, eps)
    x = x / scale

    # arcsinh stretch is often useful in astronomy because it preserves faint structure
    # while compressing bright peaks.
    x = np.arcsinh(3.0 * x)

    x_min, x_max = x.min(), x.max()

    # Normalize into [0, 1].
    if x_max > x_min:
        x = (x - x_min) / (x_max - x_min)
    else:
        x = np.zeros_like(x)

    return x


########################################################################################################################
# Function: Preprocess KiDS image with log + CLAHE
########################################################################################################################
def preprocess_kids_image_clahe(
    img,
    clip_limit=1.5,
    tile_grid_size=(4, 4),
    blur_ksize=3,
    use_log=True,
    eps=1e-8,
):
    """
    Apply a KiDS-only preprocessing based on light denoising,
    optional log compression and local contrast enhancement (CLAHE).

    Parameters
    ----------
    img : np.ndarray
        Input image.
    clip_limit : float, optional
        CLAHE clip limit.
    tile_grid_size : tuple, optional
        CLAHE tile grid size.
    blur_ksize : int, optional
        Gaussian blur kernel size.
    use_log : bool, optional
        If True, apply log1p compression before CLAHE.
    eps : float, optional
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray
        Preprocessed image in the [0, 1] range.
    """
    x = img.astype(np.float32)
    x[np.isnan(x)] = 0.0
    x[x < 0.0] = 0.0

    if blur_ksize and blur_ksize >= 3:
        if blur_ksize % 2 == 0:
            blur_ksize += 1
        x = cv2.GaussianBlur(x, (blur_ksize, blur_ksize), 0)

    x = x - np.min(x)

    if use_log:
        x = np.log1p(x)

    x_min, x_max = x.min(), x.max()
    if x_max > x_min + eps:
        x = (x - x_min) / (x_max - x_min)
    else:
        return np.zeros_like(x, dtype=np.float32)

    x_8bit = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    x_8bit = clahe.apply(x_8bit)

    return x_8bit.astype(np.float32) / 255.0


########################################################################################################################
# Function: Predict with test-time augmentation
########################################################################################################################
def predict_with_tta(model, image_tensor, device, n_aug=8):
    """
    Predict with test-time augmentation (TTA).

    The image is transformed through a set of geometric augmentations,
    each augmented version is passed through the model, and the resulting
    probabilities are averaged.

    Parameters
    ----------
    model : torch.nn.Module
        Trained PyTorch model.
    image_tensor : torch.Tensor
        Input image tensor with shape [C, H, W].
    device : str or torch.device
        Inference device.
    n_aug : int, optional
        Number of augmentations to use from the predefined list.

    Returns
    -------
    np.ndarray
        Mean predicted probability vector across augmentations.
    """

    import torch

    # Symmetry-based augmentations commonly useful for image classification.
    augmentations = [
        lambda x: x,
        lambda x: torch.flip(x, dims=[1]),
        lambda x: torch.flip(x, dims=[2]),
        lambda x: torch.rot90(x, 1, dims=[1, 2]),
        lambda x: torch.rot90(x, 2, dims=[1, 2]),
        lambda x: torch.rot90(x, 3, dims=[1, 2]),
        lambda x: torch.flip(torch.rot90(x, 1, dims=[1, 2]), dims=[1]),
        lambda x: torch.flip(torch.rot90(x, 1, dims=[1, 2]), dims=[2]),
    ]

    probs_list = []

    model.eval()
    with torch.no_grad():
        for aug in augmentations[:n_aug]:
            x = aug(image_tensor.clone()).unsqueeze(0).to(device)
            out = model(x)
            probs_list.append(torch.softmax(out, dim=1).cpu().numpy())

    return np.mean(probs_list, axis=0)


########################################################################################################################
# Function: Compute dataset statistics
########################################################################################################################
def compute_dataset_statistics(images):
    """
    Compute dataset mean and standard deviation for normalization.

    Parameters
    ----------
    images : np.ndarray
        Image array of shape [N, H, W, C].

    Returns
    -------
    tuple
        Mean and standard deviation per channel.
    """

    mean = np.mean(images, axis=(0, 1, 2))
    std = np.std(images, axis=(0, 1, 2))
    return mean, std


########################################################################################################################
# Function: Create transforms
########################################################################################################################
def create_transforms(mean, std, use_augmentation=True):
    """
    Create torchvision transforms for training and testing.

    Training transform includes:
    - conversion to PIL,
    - random horizontal flip,
    - small random rotation,
    - tensor conversion,
    - normalization.

    Test transform includes:
    - conversion to PIL,
    - tensor conversion,
    - normalization only.

    Parameters
    ----------
    mean : np.ndarray
        Per-channel mean.
    std : np.ndarray
        Per-channel standard deviation.

    Returns
    -------
    tuple
        train_transform, test_transform
    """

    if use_augmentation:
        train_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean.tolist(), std=std.tolist()),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean.tolist(), std=std.tolist()),
        ])

    test_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean.tolist(), std=std.tolist()),
    ])

    return train_transform, test_transform


########################################################################################################################
# Class: CustomDataset
########################################################################################################################
class CustomDataset(Dataset):
    """
    Custom PyTorch Dataset for image classification.

    Parameters
    ----------
    images : array-like
        Input images.
    labels : array-like
        Target labels.
    transform : callable or None, optional
        Optional transform applied to each image.
    """

    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        """
        Return the total number of samples in the dataset.
        """
        return len(self.images)

    def __getitem__(self, idx):
        """
        Retrieve one image-label pair by index.

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        tuple
            image, label
        """

        image = self.images[idx]
        label = self.labels[idx]

        # Apply transform if one is provided.
        if self.transform:
            image = self.transform(image)

        return image, label


########################################################################################################################
# Function: Create data loaders
########################################################################################################################
def create_data_loaders(images, labels, train_transform, test_transform):
    """
    Split the dataset and create PyTorch dataloaders.

    Parameters
    ----------
    images : np.ndarray
        Input images.
    labels : np.ndarray
        Input labels.
    train_transform : callable
        Transform used for training samples.
    test_transform : callable
        Transform used for validation/test samples.

    Returns
    -------
    tuple
        train_loader, test_loader
    """

    images_train, images_test, y_train, y_test = train_test_split(
        images,
        labels,
        train_size=0.6,
    )

    train_ds = CustomDataset(images_train, y_train, transform=train_transform)
    test_ds = CustomDataset(images_test, y_test, transform=test_transform)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    return train_loader, test_loader


########################################################################################################################
# Function: Show sample images
########################################################################################################################
def show_sample_images(images, labels, class_names, num_examples=4):
    """
    Plot a few sample images for each class.

    Parameters
    ----------
    images : array-like
        Dataset images.
    labels : array-like
        Dataset labels.
    class_names : list
        Human-readable names for classes.
    num_examples : int, optional
        Maximum number of examples shown per class.
    """

    images = np.asarray(images)
    labels = np.asarray(labels)

    unique_labels = np.unique(labels)
    n_classes = len(unique_labels)

    # Layout: num_examples rows, one column per class.
    plt.figure(figsize=(n_classes * 3, num_examples * 3))

    for col, class_label in enumerate(unique_labels):
        class_images = images[labels == class_label]

        if len(class_images) == 0:
            continue

        # If fewer images are available than requested, show all available.
        n_show = min(num_examples, len(class_images))
        idxs = np.random.choice(len(class_images), n_show, replace=False)

        for row in range(n_show):
            plt_idx = row * n_classes + col + 1
            plt.subplot(num_examples, n_classes, plt_idx)

            img = class_images[idxs[row]]

            # Accept both [H, W, 1] and [H, W].
            if img.ndim == 3 and img.shape[-1] == 1:
                img = img.squeeze(-1)

            plt.imshow(img, cmap="viridis")

            name = (
                class_names[class_label]
                if class_label < len(class_names)
                else str(class_label)
            )

            if row == 0:
                plt.title(name)

            plt.axis("off")

    plt.suptitle("Sample images from the dataset", fontsize=16)
    plt.tight_layout()
    plt.show()


########################################################################################################################
# Function: Load new dataset
########################################################################################################################
def load_new_dataset(file_path, image_shape=(101, 101, 1)):
    """
    Load a new FITS dataset from a multi-HDU FITS file.

    For each HDU containing image data, the function:
    - reshapes the image to the requested shape,
    - reads the label from the 'TYPE' header field,
    - normalizes image values to [0, 1] by dividing by 255.

    Parameters
    ----------
    file_path : str
        Path to the FITS file.
    image_shape : tuple, optional
        Shape used to reshape each image.

    Returns
    -------
    tuple
        images, labels
    """

    images, labels = [], []

    with fits.open(file_path) as hdul:
        for hdu in hdul:
            if hdu.data is not None:
                images.append(hdu.data.reshape(image_shape))
                label = hdu.header["TYPE"].strip()
                labels.append(int(label))

    images = np.array(images).astype("float32") / 255.0
    labels = np.array(labels, dtype="int64")

    return images, labels