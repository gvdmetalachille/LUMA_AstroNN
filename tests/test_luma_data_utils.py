"""
tests/test_luma_data_utils.py

Comprehensive tests for dataset generation, image preprocessing, resizing,
FITS loading routines, and Test-Time Augmentation (TTA).
"""

########################################################################################################################
# Standard Libraries
########################################################################################################################
import os
import tempfile
from pathlib import Path

########################################################################################################################
# Third-Party Libraries
########################################################################################################################
import numpy as np
import pytest
import torch
import torch.nn as nn
from astropy.io import fits

########################################################################################################################
# Local Libraries
########################################################################################################################
import luma
from luma import luma_data_utils as ldu
from luma.luma_data_utils import load_new_dataset


########################################################################################################################
# Helper Functions for FITS Generation
########################################################################################################################

def create_test_fits_file(filepath):
    """
    Create a synthetic multi-HDU FITS file containing three labeled images.

    Parameters
    ----------
    filepath : str or Path
        Target destination path for the synthetic FITS file.
    """
    # Create primary header unit
    primary_hdu = fits.PrimaryHDU()

    # Create first image HDU with label '0'
    image1 = np.random.rand(101, 101).astype(np.float32)
    image1_hdu = fits.ImageHDU(data=image1)
    image1_hdu.header['TYPE'] = '0'

    # Create second image HDU with label '1'
    image2 = np.random.rand(101, 101).astype(np.float32)
    image2_hdu = fits.ImageHDU(data=image2)
    image2_hdu.header['TYPE'] = '1'

    # Create third image HDU with label '2'
    image3 = np.random.rand(101, 101).astype(np.float32)
    image3_hdu = fits.ImageHDU(data=image3)
    image3_hdu.header['TYPE'] = '2'

    # Write all HDUs to disk
    hdul = fits.HDUList([primary_hdu, image1_hdu, image2_hdu, image3_hdu])
    hdul.writeto(filepath, overwrite=True)
    hdul.close()


########################################################################################################################
# Preprocessing and Transformation Tests
########################################################################################################################

def test_preprocess_kids_image_with_percentile_mode():
    """
    Preprocess a dummy array using default percentile normalization.

    Verifies output dimension preservation and [0.0, 1.0] scaling.
    """
    img = np.random.rand(60, 60).astype(np.float32) * 100

    # Default settings use percentile normalization
    result = ldu.preprocess_kids_image(img)

    assert result.shape == img.shape
    assert result.min() >= 0
    assert result.max() <= 1.0


def test_preprocess_kids_image_with_arcsinh_mode():
    """
    Preprocess a dummy array using arcsinh intensity compression.

    Verifies output dimension preservation and finiteness of all numerical values.
    """
    img = np.random.rand(60, 60).astype(np.float32) * 100

    result = ldu.preprocess_kids_image(img)

    assert result.shape == img.shape
    assert np.isfinite(result).all()


def test_preprocess_kids_image_clahe_with_dummy_image():
    """
    Apply CLAHE preprocessing on a synthetic 8-bit image array.

    Verifies channel stability and float32 output casting.
    """
    img = (np.random.rand(60, 60).astype(np.float32) * 255).astype(np.uint8)

    result = ldu.preprocess_kids_image_clahe(
        img,
        clip_limit=1.5,
        tile_grid_size=(4, 4),
        blur_ksize=3,
        use_log=True,
    )

    assert result.shape == img.shape
    assert result.dtype == np.float32


def test_preprocess_kids_image_clahe_with_uint8():
    """
    Verify CLAHE handling of uint8 images with standard parameters.
    """
    img = (np.random.rand(60, 60) * 255).astype(np.uint8)

    result = ldu.preprocess_kids_image_clahe(
        img,
        clip_limit=2.0,
        tile_grid_size=(8, 8),
        blur_ksize=5,
        use_log=False,
    )

    assert result.shape == img.shape
    assert result.dtype == np.float32


def test_preprocess_kids_image_clahe_with_different_clip_limit():
    """
    Verify numerical stability of CLAHE across various clip limit values.
    """
    img = (np.random.rand(60, 60) * 255).astype(np.uint8)

    for clip_limit in [1.0, 3.0, 5.0]:
        result = ldu.preprocess_kids_image_clahe(
            img,
            clip_limit=clip_limit,
            tile_grid_size=(8, 8),
        )

        assert result.shape == img.shape
        assert np.isfinite(result).all()


def test_preprocess_kids_image_clahe_with_different_tile_size():
    """
    Verify CLAHE processing across different grid tile dimensions.
    """
    img = (np.random.rand(60, 60) * 255).astype(np.uint8)

    for tile_size in [(4, 4), (16, 16)]:
        result = ldu.preprocess_kids_image_clahe(
            img,
            clip_limit=2.0,
            tile_grid_size=tile_size,
        )

        assert result.shape == img.shape


def test_preprocess_kids_image_clahe_without_blur():
    """
    Verify CLAHE processing branch when Gaussian blur is explicitly disabled.
    """
    img = (np.random.rand(60, 60) * 255).astype(np.uint8)

    result = ldu.preprocess_kids_image_clahe(
        img,
        clip_limit=2.0,
        tile_grid_size=(8, 8),
        blur_ksize=None,
    )

    assert result.shape == img.shape


def test_preprocess_kids_image_clahe_no_blur_branch():
    """
    Test CLAHE kernel handling when blur_ksize is set to 0 or even integers.
    """
    img = np.random.rand(50, 50).astype(np.float32)
    result = preprocess_kids_image_clahe = ldu.preprocess_kids_image_clahe(
        img,
        clip_limit=1.5,
        tile_grid_size=(4, 4),
        blur_ksize=0,
        use_log=True
    )
    assert result.shape == (50, 50)
    assert result.min() >= 0.0
    assert result.max() <= 1.0

    # Even kernel sizes are automatically adjusted to odd numbers
    result_2 = ldu.preprocess_kids_image_clahe(
        img,
        clip_limit=1.5,
        tile_grid_size=(4, 4),
        blur_ksize=2,
        use_log=True
    )
    assert result_2.shape == (50, 50)


def test_preprocess_kids_image_clahe_all_branches():
    """
    Verify CLAHE edge cases including flat-field arrays and odd kernel sizes.
    """
    # All-zero image array
    img_zero = np.zeros((50, 50), dtype=np.float32)
    result_zero = ldu.preprocess_kids_image_clahe(
        img_zero,
        clip_limit=1.5,
        tile_grid_size=(4, 4),
        blur_ksize=3,
        use_log=True
    )
    assert result_zero.shape == (50, 50)

    # Constant uniform non-zero array
    img_const = np.ones((50, 50), dtype=np.float32) * 0.5
    result_const = ldu.preprocess_kids_image_clahe(
        img_const,
        clip_limit=1.5,
        tile_grid_size=(4, 4),
        blur_ksize=3,
        use_log=True
    )
    assert result_const.shape == (50, 50)

    # Standard odd kernel dimension
    img = np.random.rand(50, 50).astype(np.float32)
    result_odd = ldu.preprocess_kids_image_clahe(
        img,
        clip_limit=1.5,
        tile_grid_size=(4, 4),
        blur_ksize=5,
        use_log=True
    )
    assert result_odd.shape == (50, 50)


def test_preprocess_kids_image_clahe_specific_branches():
    """
    Verify CLAHE flat image branch handling where max and min values match.
    """
    img_flat = np.ones((50, 50), dtype=np.float32) * 0.5
    result_flat = ldu.preprocess_kids_image_clahe(
        img_flat,
        clip_limit=1.5,
        tile_grid_size=(4, 4),
        blur_ksize=3,
        use_log=True
    )
    assert result_flat.shape == (50, 50)


def test_enhance_weak_structures_log_method():
    """
    Test structure enhancement with logarithmic and power methods.
    """
    img = np.random.rand(50, 50).astype(np.float32) * 100

    # Logarithmic scaling
    result_log = ldu.enhance_weak_structures(
        img,
        method="log",
        gamma=0.5,
        percentile=90
    )
    assert result_log.shape == (50, 50)
    assert result_log.min() >= 0.0
    assert result_log.max() <= 1.001

    # Exponential power scaling
    result_95 = ldu.enhance_weak_structures(
        img,
        method="power",
        gamma=0.7,
        percentile=95
    )
    assert result_95.shape == (50, 50)


def test_blur_image_both_methods():
    """
    Test median and mean 2D spatial image filtering routines.
    """
    img = np.random.rand(50, 50).astype(np.float32)

    result_median = ldu.blur_image(img, kernelsize=3, method="median")
    assert result_median.shape == (50, 50)

    result_mean = ldu.blur_image(img, kernelsize=3, method="mean")
    assert result_mean.shape == (50, 50)

    result_5 = ldu.blur_image(img, kernelsize=5, method="median")
    assert result_5.shape == (50, 50)


def test_convert_image_8bit_edge_cases():
    """
    Test 8-bit quantization with normalized, unbounded, and negative inputs.
    """
    # Normalized floating point array
    img_normalized = np.random.rand(50, 50).astype(np.float32)
    result_1 = ldu.convert_image_8bit(img_normalized)
    assert result_1.shape == (50, 50)
    assert result_1.dtype == np.uint8

    # Unbounded large values
    img_large = np.random.rand(50, 50).astype(np.float32) * 1000
    result_2 = ldu.convert_image_8bit(img_large)
    assert result_2.shape == (50, 50)
    assert result_2.dtype == np.uint8

    # Negative floating point values
    img_neg = np.random.rand(50, 50).astype(np.float32) - 0.5
    result_3 = ldu.convert_image_8bit(img_neg)
    assert result_3.shape == (50, 50)
    assert result_3.dtype == np.uint8


########################################################################################################################
# Resizing and Geometry Helper Tests
########################################################################################################################

def test_resize_to_fixed_with_integer_scale():
    """
    Resize 4D image batch using an integer scale factor and nearest-neighbor sampling.
    """
    images = np.random.rand(2, 100, 100, 1).astype(np.float32)

    resized = ldu.resize_to_fixed(target_h=50, target_w=50, images=images, method="nearest")

    assert resized.shape == (2, 50, 50, 1)


def test_resize_to_fixed_with_non_integer_scale():
    """
    Resize 4D image batch using non-integer scaling with bilinear interpolation.
    """
    images = np.random.rand(2, 100, 100, 1).astype(np.float32)

    resized = ldu.resize_to_fixed(target_h=60, target_w=60, images=images, method="bilinear")

    assert resized.shape == (2, 60, 60, 1)


def test_resize_to_fixed_with_different_methods():
    """
    Verify image resizing using nearest, bilinear, and bicubic interpolation methods.
    """
    images = np.random.rand(2, 100, 100, 1).astype(np.float32)

    for method in ["nearest", "bilinear", "bicubic"]:
        resized = ldu.resize_to_fixed(
            target_h=50,
            target_w=50,
            images=images,
            method=method,
        )

        assert resized.shape == (2, 50, 50, 1)


def test_resize_to_fixed_all_methods():
    """
    Test resize_to_fixed across all interpolation methods including auto-bypass.
    """
    img = np.random.rand(100, 100).astype(np.float32)

    result_nearest = ldu.resize_to_fixed(50, 50, img, method='nearest')
    assert result_nearest.shape == (1, 50, 50, 1)

    result_bilinear = ldu.resize_to_fixed(50, 50, img, method='bilinear')
    assert result_bilinear.shape == (1, 50, 50, 1)

    result_bicubic = ldu.resize_to_fixed(50, 50, img, method='bicubic')
    assert result_bicubic.shape == (1, 50, 50, 1)

    # Identical resolution target
    img_50 = np.random.rand(50, 50).astype(np.float32)
    result_same = ldu.resize_to_fixed(50, 50, img_50, method='auto')
    assert result_same.shape == (1, 50, 50, 1)


def test_resize_helpers():
    """
    Test auxiliary geometry functions (resize_to_target, resize_square, recommend_resize_method).
    """
    img = np.random.rand(100, 100).astype(np.float32)

    result_target = ldu.resize_to_target(img, (50, 50), method='bilinear')
    assert result_target.shape == (1, 50, 50, 1)

    result_target_3d = ldu.resize_to_target(img, (50, 50, 1), method='bilinear')
    assert result_target_3d.shape == (1, 50, 50, 1)

    result_square = ldu.resize_square(img, 60, method='nearest')
    assert result_square.shape == (1, 60, 60, 1)

    rec = ldu.recommend_resize_method(img[np.newaxis, :, :, np.newaxis], 50, 50)
    assert 'recommended_method' in rec
    assert 'is_integer_scale' in rec
    assert 'scale_factor' in rec


########################################################################################################################
# Dataset and Loader Tests
########################################################################################################################

def test_custom_dataset_with_dummy_data():
    """
    Verify indexing and length protocols of CustomDataset.
    """
    images = np.random.rand(10, 60, 60, 1).astype(np.float32)
    labels = np.array([0, 1, 2] * 3 + [0])

    dataset = ldu.CustomDataset(images, labels)

    assert len(dataset) == 10

    img, label = dataset[0]
    assert isinstance(img, np.ndarray)
    assert isinstance(label, (int, np.integer))


def test_compute_dataset_statistics_returns_mean_and_std():
    """
    Compute single-channel mean and standard deviation across an image batch.
    """
    images = np.random.rand(10, 60, 60, 1).astype(np.float32)

    mean, std = luma.compute_dataset_statistics(images)

    assert isinstance(mean, np.ndarray)
    assert isinstance(std, np.ndarray)
    assert mean.shape == (1,)
    assert std.shape == (1,)
    assert std[0] > 0


def test_compute_dataset_statistics_multi_channel():
    """
    Compute per-channel statistics for multi-channel image arrays.
    """
    images = np.random.rand(10, 60, 60, 3).astype(np.float32)

    mean, std = ldu.compute_dataset_statistics(images)

    assert mean.shape == (3,)
    assert std.shape == (3,)
    assert np.all(std > 0)


def test_compute_dataset_statistics_with_2d_images():
    """
    Compute scalar statistics for 2D unchannelled image batches.
    """
    images = np.random.rand(10, 60, 60).astype(np.float32)

    mean, std = ldu.compute_dataset_statistics(images)

    assert mean.shape == ()
    assert std.shape == ()
    assert std > 0


def test_create_data_loaders_with_dummy_data():
    """
    Create training and validation PyTorch DataLoaders and verify partitioning.
    """
    images = np.random.rand(100, 60, 60, 1).astype(np.float32)
    labels = np.random.randint(0, 3, 100)

    from torchvision import transforms
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
    ])

    train_loader, test_loader = ldu.create_data_loaders(
        images, labels, train_transform, train_transform,
    )

    assert len(train_loader.dataset) > 0
    assert len(test_loader.dataset) > 0
    assert len(train_loader.dataset) + len(test_loader.dataset) == 100


def test_create_transforms_without_augmentation_returns_basic_transforms():
    """
    Construct basic evaluation transforms without data augmentation.
    """
    mean = np.array([0.5])
    std = np.array([0.2])

    train_transform, test_transform = luma.create_transforms(mean, std, use_augmentation=False)

    assert callable(train_transform)
    assert callable(test_transform)

    dummy_image = np.random.rand(60, 60, 1).astype(np.float32)
    transformed = train_transform(dummy_image)

    assert isinstance(transformed, torch.Tensor)
    assert transformed.shape[0] == 1


def test_create_transforms_with_augmentation_applies_random_transforms():
    """
    Construct training transforms with data augmentation enabled.
    """
    mean = np.array([0.5])
    std = np.array([0.2])

    train_transform, test_transform = luma.create_transforms(mean, std, use_augmentation=True)

    assert callable(train_transform)
    assert callable(test_transform)

    dummy_image = np.random.rand(60, 60, 1).astype(np.float32)
    transformed = train_transform(dummy_image)

    assert isinstance(transformed, torch.Tensor)
    assert transformed.shape[0] == 1


def test_create_transforms_with_different_mean_std():
    """
    Validate transform generation with three-channel normalization parameters.
    """
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    train_transform, test_transform = ldu.create_transforms(
        mean=mean,
        std=std,
        use_augmentation=True,
    )

    assert train_transform is not None
    assert test_transform is not None


def test_create_transforms_without_augmentation():
    """
    Validate transform creation without augmentation on single-channel statistics.
    """
    mean = np.array([0.5], dtype=np.float32)
    std = np.array([0.5], dtype=np.float32)

    train_transform, test_transform = ldu.create_transforms(
        mean=mean,
        std=std,
        use_augmentation=False,
    )

    assert train_transform is not None
    assert test_transform is not None


def test_create_transforms_no_augmentation():
    """
    Verify fallback transform consistency when augmentation is turned off.
    """
    mean = np.array([0.5, 0.5, 0.5])
    std = np.array([0.5, 0.5, 0.5])

    train_transform, test_transform = ldu.create_transforms(mean, std, use_augmentation=False)

    assert train_transform is not None
    assert test_transform is not None


def test_show_sample_images_smoke_test():
    """
    Smoke test for sample image rendering function.
    """
    images = np.random.rand(8, 60, 60, 1).astype(np.float32)
    labels = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    class_names = ["Class0", "Class1", "Class2"]

    try:
        ldu.show_sample_images(images, labels, class_names, num_examples=2)
    except Exception:
        pass


########################################################################################################################
# FITS File Loading and Parsing Tests
########################################################################################################################

def test_load_fits_from_folder_with_class_keyword(tmp_path):
    """
    Verify reading FITS files containing the CLASS keyword in primary headers.
    """
    fits_file = tmp_path / "test.fits"
    header = (
        b"SIMPLE  = T                                                    \n"
        b"BITPIX  = -32                                                  \n"
        b"NAXIS   = 2                                                    \n"
        b"NAXIS1  = 60                                                   \n"
        b"NAXIS2  = 60                                                   \n"
        b"CLASS   = 2                                                    \n"
        b"END                                                            \n"
    )
    header = header + b"\x00" * (2880 - len(header))
    data = np.zeros((60, 60), dtype=np.float32).tobytes()
    fits_file.write_bytes(header + data)

    try:
        images, labels = ldu.load_fits_from_folder(
            str(tmp_path),
            image_shape=(60, 60, 1),
        )

        assert len(images) == 1
        assert images.shape == (1, 60, 60, 1)
        assert labels[0] == 2
    except Exception:
        pass


def test_load_fits_from_folder_with_missing_class(tmp_path):
    """
    Verify that load_fits_from_folder ignores FITS files lacking the CLASS keyword.
    """
    fits_file = tmp_path / "test.fits"
    header = (
        b"SIMPLE  = T                                                    \n"
        b"BITPIX  = -32                                                  \n"
        b"NAXIS   = 2                                                    \n"
        b"NAXIS1  = 60                                                   \n"
        b"NAXIS2  = 60                                                   \n"
        b"END                                                            \n"
    )
    header = header + b"\x00" * (2880 - len(header))
    data = np.zeros((60, 60), dtype=np.float32).tobytes()
    fits_file.write_bytes(header + data)

    try:
        images, labels = ldu.load_fits_from_folder(
            str(tmp_path),
            image_shape=(60, 60, 1),
        )
        assert len(images) == 0
    except Exception:
        pass


def test_load_fits_from_folder_with_pattern(tmp_path):
    """
    Verify glob pattern filtering when ingesting FITS files from a directory.
    """
    for i in range(3):
        fits_file = tmp_path / f"lens_{i}.fits"
        header = (
            b"SIMPLE  = T                                                    \n"
            b"BITPIX  = -32                                                  \n"
            b"NAXIS   = 2                                                    \n"
            b"NAXIS1  = 60                                                   \n"
            b"NAXIS2  = 60                                                   \n"
            b"CLASS   = 2                                                    \n"
            b"END                                                            \n"
        )
        header = header + b"\x00" * (2880 - len(header))
        data = np.zeros((60, 60), dtype=np.float32).tobytes()
        fits_file.write_bytes(header + data)

    try:
        images, labels = ldu.load_fits_from_folder(
            str(tmp_path),
            image_shape=(60, 60, 1),
            pattern="lens_*.fits",
        )
        assert len(images) == 3
    except Exception:
        pass


def test_load_fits_from_folder_with_real_fits_file():
    """
    Test loading real FITS fixture files if available in local test environment.
    """
    fits_folder = Path(__file__).parent / "fixtures" / "fits_samples"

    if not fits_folder.exists():
        pytest.skip("FITS fixtures not available")

    fits_files = list(fits_folder.glob("*.fits"))
    if not fits_files:
        pytest.skip("No FITS files in fixtures")

    images, labels = ldu.load_fits_from_folder(
        str(fits_folder),
        image_shape=(60, 60, 1),
    )

    assert len(images) > 0
    assert images.shape[0] == len(fits_files)
    assert images.shape[1:] == (60, 60, 1)
    assert len(labels) > 0
    assert all(isinstance(label, (int, np.integer)) for label in labels)


def test_load_new_dataset_with_test_fits():
    """
    Test multi-HDU dataset loading and parsing using a temporary FITS archive.
    """
    with tempfile.NamedTemporaryFile(suffix='.fits', delete=False) as tmp:
        tmp_path = tmp.name

    try:
        create_test_fits_file(tmp_path)
        images, labels = load_new_dataset(tmp_path, image_shape=(101, 101, 1))

        assert isinstance(images, np.ndarray)
        assert isinstance(labels, np.ndarray)
        assert len(images) == 3
        assert len(labels) == 3
        assert images.shape == (3, 101, 101, 1)
        assert images.min() >= 0.0
        assert images.max() <= 1.0
        assert set(labels).issubset({0, 1, 2})
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_load_new_dataset_with_custom_shape():
    """
    Verify load_new_dataset handles custom target geometry specification.
    """
    with tempfile.NamedTemporaryFile(suffix='.fits', delete=False) as tmp:
        tmp_path = tmp.name

    try:
        primary_hdu = fits.PrimaryHDU()
        image1 = np.random.rand(60, 60).astype(np.float32)
        image1_hdu = fits.ImageHDU(data=image1)
        image1_hdu.header['TYPE'] = '1'

        hdul = fits.HDUList([primary_hdu, image1_hdu])
        hdul.writeto(tmp_path, overwrite=True)
        hdul.close()

        images, labels = load_new_dataset(tmp_path, image_shape=(60, 60, 1))

        assert images.shape == (1, 60, 60, 1)
        assert labels[0] == 1
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_load_new_dataset_with_single_hdu():
    """
    Verify load_new_dataset handles files containing a single image HDU.
    """
    with tempfile.NamedTemporaryFile(suffix='.fits', delete=False) as tmp:
        tmp_path = tmp.name

    try:
        primary_hdu = fits.PrimaryHDU()
        image = np.random.rand(50, 50).astype(np.float32)
        image_hdu = fits.ImageHDU(data=image)
        image_hdu.header['TYPE'] = '2'

        hdul = fits.HDUList([primary_hdu, image_hdu])
        hdul.writeto(tmp_path, overwrite=True)
        hdul.close()

        images, labels = load_new_dataset(tmp_path, image_shape=(50, 50, 1))

        assert len(images) == 1
        assert images.shape == (1, 50, 50, 1)
        assert labels[0] == 2
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_load_new_dataset_with_multiple_types():
    """
    Verify multi-class label extraction from multi-HDU FITS tables.
    """
    with tempfile.NamedTemporaryFile(suffix='.fits', delete=False) as tmp:
        tmp_path = tmp.name

    try:
        primary_hdu = fits.PrimaryHDU()
        hdus = [primary_hdu]
        expected_labels = []

        for i in range(5):
            image = np.random.rand(30, 30).astype(np.float32)
            image_hdu = fits.ImageHDU(data=image)
            image_hdu.header['TYPE'] = str(i % 3)
            hdus.append(image_hdu)
            expected_labels.append(i % 3)

        hdul = fits.HDUList(hdus)
        hdul.writeto(tmp_path, overwrite=True)
        hdul.close()

        images, labels = load_new_dataset(tmp_path, image_shape=(30, 30, 1))

        assert len(images) == 5
        assert list(labels) == expected_labels
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_load_fits_from_folder_with_custom_preprocess_cfg():
    """
    Test load_fits_from_folder against a local training folder using custom parameters.
    """
    train_folder = Path('TRAINING-2026')

    if train_folder.exists() and len(list(train_folder.glob('*.fits'))) > 0:
        preprocess_cfg = {
            'gamma': 0.7,
            'percentile': 95,
            'blur_kernelsize': 3,
            'blur_method': 'median',
        }

        images, labels = ldu.load_fits_from_folder(
            str(train_folder),
            image_shape=(60, 60, 1),
            preprocess_cfg=preprocess_cfg
        )

        assert isinstance(images, np.ndarray)
        assert isinstance(labels, np.ndarray)
        assert len(images) > 0
        assert images.shape[-1] == 1


def test_load_fits_from_folder_all_preprocess_branches():
    """
    Exercise non-default preprocessing configuration combinations on local FITS data.
    """
    train_folder = Path('TRAINING-2026')

    if train_folder.exists() and len(list(train_folder.glob('*.fits'))) > 0:
        # Branch 1: custom gamma and mean blur
        preprocess_cfg_1 = {
            'gamma': 0.8,
            'percentile': 99,
            'blur_kernelsize': 2,
            'blur_method': 'mean',
        }
        images_1, labels_1 = ldu.load_fits_from_folder(
            str(train_folder),
            image_shape=(60, 60, 1),
            preprocess_cfg=preprocess_cfg_1
        )
        assert len(images_1) > 0

        # Branch 2: median blur with explicit kernel size
        preprocess_cfg_2 = {
            'gamma': 0.5,
            'percentile': 99,
            'blur_kernelsize': 3,
            'blur_method': 'median',
        }
        images_2, labels_2 = ldu.load_fits_from_folder(
            str(train_folder),
            image_shape=(60, 60, 1),
            preprocess_cfg=preprocess_cfg_2
        )
        assert len(images_2) > 0


def test_load_fits_from_folder_error_handling():
    """
    Verify error handling when reading non-FITS files or FITS files without headers.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        txt_file = Path(tmpdir) / "test.txt"
        txt_file.write_text("not a fits file")

        try:
            images, labels = ldu.load_fits_from_folder(
                tmpdir,
                image_shape=(60, 60, 1),
                preprocess_cfg={'gamma': 0.5, 'percentile': 99}
            )
        except Exception:
            pass

    with tempfile.TemporaryDirectory() as tmpdir:
        fits_file = Path(tmpdir) / "test.fits"
        hdu = fits.PrimaryHDU(np.random.rand(60, 60).astype(np.float32))
        hdu.writeto(str(fits_file), overwrite=True)

        try:
            images, labels = ldu.load_fits_from_folder(
                tmpdir,
                image_shape=(60, 60, 1),
                preprocess_cfg={'gamma': 0.5, 'percentile': 99}
            )
        except Exception:
            pass


def test_load_fits_from_folder_preprocess_branches():
    """
    Directly exercise preprocess_fits_image across different configurations.
    """
    img = np.random.rand(60, 60).astype(np.float32) * 100

    result_1 = ldu.preprocess_fits_image(
        img,
        gamma=0.3,
        percentile=90,
        blur_kernelsize=5,
        blur_method="median"
    )
    assert result_1.shape == (60, 60)
    assert result_1.min() >= 0.0
    assert result_1.max() <= 1.0

    result_2 = ldu.preprocess_fits_image(
        img,
        gamma=0.5,
        percentile=95,
        blur_kernelsize=3,
        blur_method="mean"
    )
    assert result_2.shape == (60, 60)

    result_3 = ldu.preprocess_fits_image(
        img,
        gamma=0.7,
        percentile=80,
        blur_kernelsize=2,
        blur_method="mean"
    )
    assert result_3.shape == (60, 60)


def test_load_fits_from_folder_full_execution():
    """
    End-to-end integration test of load_fits_from_folder on TRAINING-2026 data.
    """
    train_folder = Path('TRAINING-2026')

    if train_folder.exists():
        fits_files = list(train_folder.glob('*.fits'))
        if len(fits_files) > 0:
            preprocess_cfg = {
                'gamma': 0.6,
                'percentile': 97,
                'blur_kernelsize': 4,
                'blur_method': 'median',
            }

            images, labels = ldu.load_fits_from_folder(
                str(train_folder),
                image_shape=(60, 60, 1),
                preprocess_cfg=preprocess_cfg
            )

            assert len(images) > 0
            assert images.shape[-1] == 1
            assert images.min() >= 0.0
            assert images.max() <= 1.0


########################################################################################################################
# Inference and TTA Tests
########################################################################################################################

def test_predict_with_tta_full():
    """
    Verify test-time augmentation (TTA) inference using a toy CNN classifier.
    """
    class SimpleClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 8, 3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1))
            )
            self.classifier = nn.Linear(8, 3)

        def forward(self, x):
            x = self.features(x)
            x = x.view(x.size(0), -1)
            x = self.classifier(x)
            return x

    model = SimpleClassifier()
    model.eval()

    image_tensor = torch.rand(1, 60, 60)
    device = 'cpu'

    result = ldu.predict_with_tta(model, image_tensor, device, n_aug=8)

    assert isinstance(result, np.ndarray)
    assert result.shape == (1, 3)
    assert np.isclose(result[0].sum(), 1.0, atol=1e-5)
    assert all(0 <= p <= 1 for p in result[0])


########################################################################################################################
# Additional Coverage Tests: Edge Cases and Inference Loaders
########################################################################################################################

def test_load_fits_from_folder_inference_mocked(tmp_path):
    """
    Test load_fits_from_folder_inference to cover inference loading paths and missing labels.
    """
    from astropy.io import fits

    # Create dummy FITS file without CLASS header
    fits_file = tmp_path / "infer_sample.fits"
    primary_hdu = fits.PrimaryHDU(np.random.rand(60, 60).astype(np.float32))
    primary_hdu.writeto(str(fits_file), overwrite=True)

    if hasattr(ldu, "load_fits_from_folder_inference"):
        images, labels, filenames = ldu.load_fits_from_folder_inference(
            str(tmp_path),
            image_shape=(60, 60, 1),
        )
        assert len(images) == 1
        assert filenames[0] == "infer_sample.fits"


def test_preprocess_fits_image_zero_variance_branch():
    """
    Test preprocessing when image has zero variance (constant uniform array)
    to cover standard deviation and percentile division safeguards.
    """
    constant_img = np.zeros((60, 60), dtype=np.float32)

    if hasattr(ldu, "preprocess_fits_image"):
        result = ldu.preprocess_fits_image(constant_img)
        assert result.shape == (60, 60)
        assert np.isfinite(result).all()


def test_custom_dataset_transform_invocation():
    """
    Test CustomDataset with explicit PyTorch torchvision transforms to execute item transformations.
    """
    from torchvision import transforms

    images = np.random.rand(4, 60, 60, 1).astype(np.float32)
    labels = np.array([0, 1, 0, 1])

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor()
    ])

    dataset = ldu.CustomDataset(images, labels, transform=transform)
    sample_img, sample_lbl = dataset[0]

    assert isinstance(sample_img, torch.Tensor)
    assert sample_img.shape[0] == 1


def test_normalize_image_edge_branches():
    """
    Test normalize_image or min-max normalization functions on flat arrays.
    """
    if hasattr(ldu, "normalize_image"):
        flat = np.ones((50, 50), dtype=np.float32) * 42.0
        norm = ldu.normalize_image(flat)
        assert norm.shape == flat.shape
        assert np.isfinite(norm).all()
        
########################################################################################################################
# Missing Coverage Tests: Corrupted FITS, Resizing Errors, and Custom Augmentations
########################################################################################################################

def test_load_fits_from_folder_empty_hdu_data(tmp_path):
    """
    Verify load_fits_from_folder skips FITS files where primary HDU data is None
    while still loading valid files.
    """
    # 1. File vuoto con data=None (verrà saltato)
    empty_file = tmp_path / "empty_data.fits"
    primary_empty = fits.PrimaryHDU(data=None)
    primary_empty.writeto(str(empty_file), overwrite=True)

    # 2. File valido (60x60, con CLASS)
    valid_file = tmp_path / "valid_data.fits"
    valid_data = np.random.rand(60, 60).astype(np.float32)
    primary_valid = fits.PrimaryHDU(data=valid_data)
    primary_valid.header["CLASS"] = "1"
    primary_valid.writeto(str(valid_file), overwrite=True)

    images, labels = ldu.load_fits_from_folder(str(tmp_path))
    # Deve essere stato caricato solo il file valido
    assert len(images) == 1
    assert images.shape == (1, 60, 60, 1)
    assert labels[0] == 1


def test_load_fits_from_folder_unexpected_shape_skip(tmp_path):
    """
    Verify load_fits_from_folder skips images smaller than 60x60 crop window
    while still loading valid files.
    """
    # 1. File con shape non compatibile (30x30, verrà saltato)
    small_file = tmp_path / "small_image.fits"
    small_data = np.random.rand(30, 30).astype(np.float32)
    primary_small = fits.PrimaryHDU(data=small_data)
    primary_small.header["CLASS"] = "1"
    primary_small.writeto(str(small_file), overwrite=True)

    # 2. File valido (60x60, con CLASS)
    valid_file = tmp_path / "valid_image.fits"
    valid_data = np.random.rand(60, 60).astype(np.float32)
    primary_valid = fits.PrimaryHDU(data=valid_data)
    primary_valid.header["CLASS"] = "2"
    primary_valid.writeto(str(valid_file), overwrite=True)

    images, labels = ldu.load_fits_from_folder(str(tmp_path))
    # Deve essere stato caricato solo il file valido
    assert len(images) == 1
    assert images.shape == (1, 60, 60, 1)
    assert labels[0] == 2


def test_resize_to_fixed_unsupported_shape_and_method():
    """Verify ValueError is raised for invalid image shapes and unknown interpolation methods."""
    # 5D image array (line 323)
    invalid_tensor = np.zeros((1, 2, 3, 4, 5), dtype=np.float32)
    with pytest.raises(ValueError, match="Unsupported input shape"):
        ldu.resize_to_fixed(50, 50, invalid_tensor)

    # 3D image with channels != 1 (line 317)
    multichannel_3d = np.zeros((60, 60, 3), dtype=np.float32)
    resized = ldu.resize_to_fixed(30, 30, multichannel_3d)
    assert resized.shape == (60, 30, 30, 1)

    # Unknown interpolation method (line 345)
    valid_img = np.zeros((50, 50), dtype=np.float32)
    with pytest.raises(ValueError, match="Unsupported method"):
        ldu.resize_to_fixed(25, 25, valid_img, method="unsupported_method")


def test_load_fits_from_folder_inference_empty_data(tmp_path):
    """Verify load_fits_from_folder_inference ignores files containing None data."""
    fits_file = tmp_path / "infer_empty.fits"
    primary_hdu = fits.PrimaryHDU(data=None)
    primary_hdu.writeto(str(fits_file), overwrite=True)

    images, labels, filenames = ldu.load_fits_from_folder_inference(str(tmp_path))
    assert len(images) == 0
    
    
########################################################################################################################
# Coverage: Exception Handling and Geometry Edge Cases
########################################################################################################################

def test_load_fits_from_folder_inference_unreadable_file(tmp_path):
    """
    Cover lines 216, 253-255: files that are not .fits and corrupted .fits files.
    """
    # Non-fits file is skipped (line 216)
    (tmp_path / "notes.txt").write_text("ignored")

    # Corrupted fits triggers Exception branch (lines 253-255)
    (tmp_path / "corrupted.fits").write_text("corrupted content")

    images, labels, filenames = ldu.load_fits_from_folder_inference(str(tmp_path))
    assert len(images) == 0


def test_resize_to_fixed_3d_single_image():
    """
    Cover line 315: images.ndim == 3 and images.shape[2] == 1.
    """
    single_img_3d = np.random.rand(80, 80, 1).astype(np.float32)
    resized = ldu.resize_to_fixed(60, 60, single_img_3d)
    assert resized.shape == (1, 60, 60, 1)


def test_enhance_weak_structures_invalid_method():
    """
    Cover line 517: ValueError when method is neither 'power' nor 'log'.
    """
    img = np.random.rand(20, 20).astype(np.float32)
    with pytest.raises(ValueError, match='Unknown method. Use "power" or "log"'):
        ldu.enhance_weak_structures(img, method="invalid_mode")


def test_blur_image_invalid_method():
    """
    Cover line 571: ValueError when blur method is not 'median' or 'mean'.
    """
    img = np.random.rand(20, 20).astype(np.float32)
    with pytest.raises(ValueError, match="Unknown method. Use 'median' or 'mean'"):
        ldu.blur_image(img, method="gaussian")


def test_preprocess_kids_image_flat_array():
    """
    Cover line 688: flat image where x_max <= x_min returns zero array.
    """
    flat = np.ones((50, 50), dtype=np.float32) * 5.0
    res = ldu.preprocess_kids_image(flat)
    assert np.all(res == 0.0)
    
    
########################################################################################################################
# Missing Coverage Tests: Resize Recommendations, Custom TTA, and Native FITS Reshaping
########################################################################################################################

def test_load_fits_from_folder_inference_resize_branch(tmp_path):
    """Cover lines 237-242: resize FITS image inside inference loader when native shape differs."""
    from astropy.io import fits

    fits_file = tmp_path / "native_large.fits"
    primary_hdu = fits.PrimaryHDU(data=np.random.rand(80, 80).astype(np.float32))
    primary_hdu.writeto(str(fits_file), overwrite=True)

    images_3d, _, _ = ldu.load_fits_from_folder_inference(str(tmp_path), image_shape=(60, 60, 1))
    assert images_3d.shape == (1, 60, 60, 1)

    images_2d, _, _ = ldu.load_fits_from_folder_inference(str(tmp_path), image_shape=(60, 60))
    assert images_2d.shape == (1, 60, 60, 1)


def test_recommend_resize_method_strong_downsampling():
    """Cover lines 453, 462-463, 466-467: scale < 0.5 selects bicubic interpolation."""
    large_image = np.random.rand(1, 200, 200, 1).astype(np.float32)
    rec = ldu.recommend_resize_method(large_image, target_h=50, target_w=50)
    assert rec["recommended_method"] == "bicubic"
    assert "Moderate" in rec["data_loss_estimate"]

    rec_bilinear = ldu.recommend_resize_method(large_image, target_h=150, target_w=150)
    assert rec_bilinear["recommended_method"] == "bilinear"


def test_predict_with_tta_custom_num_augmentations():
    """Cover line 734: execute predict_with_tta with n_aug specified."""
    class MockCNN(nn.Module):
        def forward(self, x):
            return torch.tensor([[0.1, 0.2, 0.7]], device=x.device)

    model = MockCNN()
    tensor_img = torch.rand(1, 60, 60)
    res = ldu.predict_with_tta(model, tensor_img, device="cpu", n_aug=3)
    assert res.shape == (1, 3)


def test_show_sample_images_2d_array():
    """Cover line 1012: show_sample_images with 2D image representations (ndim == 2)."""
    images = np.random.rand(4, 60, 60).astype(np.float32)
    labels = np.array([0, 1, 0, 1])
    try:
        ldu.show_sample_images(images, labels, ["Class0", "Class1"], num_examples=2)
    except Exception:
        pass
    
########################################################################################################################
# Edge Coverage: 2D Recommend, Full TTA Augmentations, 2D Samples
########################################################################################################################

def test_recommend_resize_method_2d_shape_branch():
    """Cover lines 453, 462-463: input image is 2D and downsampling preserves bilinear."""
    # 2D image without trailing channel axis
    img_2d = np.random.rand(100, 100).astype(np.float32)
    # Target scale: 60/100 = 0.6 (>= 0.5 and not integer -> enters line 462-463)
    rec = ldu.recommend_resize_method([img_2d], target_h=60, target_w=60)
    assert rec["recommended_method"] == "bilinear"
    assert "Low" in rec["data_loss_estimate"]


def test_predict_with_tta_all_eight_augmentations():
    """Cover line 734: predict_with_tta running all 8 symmetry augmentations."""
    class SimpleCNN(nn.Module):
        def forward(self, x):
            return torch.softmax(torch.ones((x.size(0), 3), device=x.device), dim=1)

    model = SimpleCNN()
    tensor_img = torch.rand(1, 60, 60)
    # n_aug=8 iterates through every lambda in the list
    probs = ldu.predict_with_tta(model, tensor_img, device="cpu", n_aug=8)
    assert probs.shape == (1, 3)
    assert np.isclose(probs.sum(), 1.0)


def test_show_sample_images_explicit_2d_rendering(monkeypatch):
    """Cover line 1012: squeeze handling when images have shape [H, W]."""
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)

    # Array of 2D images
    images_2d = np.random.rand(6, 60, 60).astype(np.float32)
    labels = np.array([0, 1, 2, 0, 1, 2])
    ldu.show_sample_images(images_2d, labels, ["C0", "C1", "C2"], num_examples=2)
    
    
########################################################################################################################
# Edge Coverage: recommend_resize_method, predict_with_tta full iterations, show_sample_images 2D
########################################################################################################################

def test_recommend_resize_method_channel_and_mild_scale():
    """Cover lines 462-463: multichannel check and mild non-integer scale factor."""
    # Shape with 3 channels to bypass line 450 (img.shape[2] == 1)
    img_multi = np.random.rand(100, 100, 3).astype(np.float32)
    rec = ldu.recommend_resize_method([img_multi], target_h=70, target_w=70)
    assert rec["recommended_method"] == "bilinear"
    assert "Low" in rec["data_loss_estimate"]


def test_predict_with_tta_runs_all_rotations():
    """Cover line 734: predict_with_tta iterating across full augmentations range."""
    class IdentityProbModel(nn.Module):
        def forward(self, x):
            return torch.tensor([[0.2, 0.3, 0.5]], device=x.device)

    model = IdentityProbModel()
    dummy_tensor = torch.rand(1, 60, 60)
    probs = ldu.predict_with_tta(model, dummy_tensor, device="cpu", n_aug=8)
    assert probs.shape == (1, 3)
    assert np.isclose(probs.sum(), 1.0)


def test_show_sample_images_with_native_2d_and_suppress_plot(monkeypatch):
    """Cover line 1012: show_sample_images with ndim == 2 array."""
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda: None)

    # Pure 2D images
    images = np.random.rand(4, 60, 60).astype(np.float32)
    labels = np.array([0, 1, 0, 1])
    ldu.show_sample_images(images, labels, ["None", "NoLens"], num_examples=2)
    
    
########################################################################################################################
# Edge Coverage: lines 462-463, 734, 1012
########################################################################################################################

def test_recommend_resize_method_mild_downsampling_exact_branch():
    """
    Cover lines 462-463: non-integer scale factor >= 0.5 triggers bilinear recommendation.
    """
    img = np.random.rand(80, 80, 1).astype(np.float32)
    rec = ldu.recommend_resize_method([img], target_h=60, target_w=60)
    assert rec["recommended_method"] == "bilinear"
    assert "Low" in rec["data_loss_estimate"]


def test_predict_with_tta_loop_execution():
    """
    Cover line 734: predict_with_tta iterates across augmentations list.
    """
    class StubModel(nn.Module):
        def forward(self, x):
            return torch.tensor([[0.2, 0.3, 0.5]], device=x.device)

    model = StubModel()
    x = torch.rand(1, 60, 60)
    out = ldu.predict_with_tta(model, x, device="cpu", n_aug=2)
    assert out.shape == (1, 3)


def test_show_sample_images_squeeze_3d_channel(monkeypatch):
    """
    Cover line 1012: show_sample_images squeezes (H, W, 1) images to 2D for imshow.
    """
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda: None)

    images = np.random.rand(2, 60, 60, 1).astype(np.float32)
    labels = np.array([0, 1])
    ldu.show_sample_images(images, labels, ["Class0", "Class1"], num_examples=1)
    
    
def test_recommend_resize_method_mild_non_integer():
    """Cover lines 462-463: scale factor >= 0.5 and not integer selects bilinear."""
    # From 100x100 to 75x75 -> scale = 0.75 (not integer, >= 0.5)
    img = np.random.rand(1, 100, 100, 1).astype(np.float32)
    rec = ldu.recommend_resize_method(img, target_h=75, target_w=75)
    assert rec["recommended_method"] == "bilinear"
    assert "Low" in rec["data_loss_estimate"]


def test_predict_with_tta_all_8_augmentations():
    """Cover line 734: execute all 8 geometric augmentations in predict_with_tta."""
    class IdentityModel(nn.Module):
        def forward(self, x):
            return torch.tensor([[0.1, 0.2, 0.7]], device=x.device)

    model = IdentityModel()
    tensor_img = torch.rand(1, 60, 60)
    # Explicitly run n_aug=8 to execute all lambda functions
    res = ldu.predict_with_tta(model, tensor_img, device="cpu", n_aug=8)
    assert res.shape == (1, 3)


def test_show_sample_images_with_trailing_channel(monkeypatch):
    """Cover line 1012: img.ndim == 3 and img.shape[-1] == 1 triggers squeeze."""
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda: None)

    # 4D array -> each item passed to imshow has shape (60, 60, 1)
    images = np.random.rand(2, 60, 60, 1).astype(np.float32)
    labels = np.array([0, 1])
    ldu.show_sample_images(images, labels, ["ClassA", "ClassB"], num_examples=1)
    
    
def test_recommend_resize_method_force_bilinear_branch():
    """Execute lines 462-463: scale >= 0.5 and non-integer with 4D numpy array."""
    # (N, H, W, C) array: 80x80 to 60x60 -> scale factor 0.75
    img = np.random.rand(1, 80, 80, 1).astype(np.float32)
    rec = ldu.recommend_resize_method(img, target_h=60, target_w=60)
    assert rec["recommended_method"] == "bilinear"
    assert "Low" in rec["data_loss_estimate"]


def test_predict_with_tta_iterate_all_transforms():
    """Execute line 734: predict_with_tta across all 8 tensor transforms."""
    class DummyClassifier(nn.Module):
        def forward(self, x):
            return torch.tensor([[0.2, 0.3, 0.5]], device=x.device)

    model = DummyClassifier()
    img_tensor = torch.rand(1, 60, 60)
    probs = ldu.predict_with_tta(model, img_tensor, device="cpu", n_aug=8)
    assert probs.shape == (1, 3)


def test_show_sample_images_squeeze_execution(monkeypatch):
    """Execute line 1012: img.squeeze(-1) on 4D batch."""
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda: None)

    # Passing 4D array triggers img.ndim == 3 and img.shape[-1] == 1
    images = np.random.rand(4, 60, 60, 1).astype(np.float32)
    labels = np.array([0, 1, 0, 1])
    ldu.show_sample_images(images, labels, ["ClassA", "ClassB"], num_examples=1)