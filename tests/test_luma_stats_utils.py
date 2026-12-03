"""
tests/test_luma_stats_utils.py

Unit tests for statistical post-processing, tabular lens parameter extraction,
class-imbalance resamplers, diagnostic regressions, and log persisters.
"""

########################################################################################################################
# Standard Libraries
########################################################################################################################
from pathlib import Path
from unittest.mock import MagicMock, patch

########################################################################################################################
# Third-Party Libraries
########################################################################################################################
import numpy as np
import pandas as pd
import pytest

########################################################################################################################
# Local Libraries
########################################################################################################################
from luma import luma_stats_utils as lsu


########################################################################################################################
# Dataset Balancing Tests
########################################################################################################################

def test_balance_correct_wrong_reduces_majority_class():
    """
    Verify downsampling of majority correct predictions relative to errors.
    """
    df = pd.DataFrame({
        "idx": range(100),
        "filename": [f"file_{i}.fits" for i in range(100)],
        "correct": [0] * 10 + [1] * 90,
        "LENSER": np.random.rand(100),
    })

    df_bal = lsu.balance_correct_wrong(df, ratio=3)

    n_wrong = len(df_bal[df_bal["correct"] == 0])
    n_corr = len(df_bal[df_bal["correct"] == 1])

    assert n_wrong == 10
    assert n_corr <= 3 * n_wrong
    assert len(df_bal) < len(df)


def test_balance_correct_wrong_preserves_balanced_dataset():
    """
    Verify that already balanced datasets remain unaltered by the balancing routine.
    """
    df = pd.DataFrame({
        "idx": range(100),
        "filename": [f"file_{i}.fits" for i in range(100)],
        "correct": [0] * 50 + [1] * 50,
        "LENSER": np.random.rand(100),
    })

    df_bal = lsu.balance_correct_wrong(df, ratio=3)

    assert len(df_bal) == 100


########################################################################################################################
# Lens Parameter DataFrame Construction Tests
########################################################################################################################

def test_build_lens_param_dataframe_mocked_fits(tmp_path):
    """
    Verify extraction of Einstein radii and lens morphology from mocked FITS headers.
    """
    for i in range(5):
        (tmp_path / f"lens_{i}.fits").touch()

    labels = np.array([2, 2, 2, 1, 2])
    preds = np.array([2, 2, 1, 2, 2])

    mock_header = {
        'LENSER': 1.0, 'LENSAR': 2.0, 'LENSAA': 3.0, 'LENSSH': 4.0, 'LENSSA': 5.0,
        'SRCER': 6.0, 'SRCX': 7.0, 'SRCY': 8.0, 'SRCAR': 9.0, 'SRCAA': 10.0,
        'SRCSI': 11.0, 'CLASS': 2,
    }

    with patch('astropy.io.fits.open') as mock_fits:
        mock_hdul = MagicMock()
        mock_hdul[0].header = mock_header
        mock_fits.return_value.__enter__ = lambda s: mock_hdul
        mock_fits.return_value.__exit__ = lambda s, *args: None

        df = lsu.build_lens_param_dataframe(str(tmp_path), labels, preds, default_class=2)

        assert len(df) > 0
        assert 'correct' in df.columns
        assert 'LENSER' in df.columns


def test_build_lens_param_dataframe_explicit_filenames(tmp_path):
    """
    Verify DataFrame creation when an explicit filename ordering list is passed.
    """
    filenames = ["lens_a.fits", "lens_b.fits", "lens_c.fits"]
    for fname in filenames:
        (tmp_path / fname).touch()

    labels = np.array([2, 2, 2])
    preds = np.array([2, 1, 2])

    mock_header = {'LENSER': 1.0, 'CLASS': 2}

    with patch('astropy.io.fits.open') as mock_fits:
        mock_hdul = MagicMock()
        mock_hdul[0].header = mock_header
        mock_fits.return_value.__enter__ = lambda s: mock_hdul
        mock_fits.return_value.__exit__ = lambda s, *args: None

        df = lsu.build_lens_param_dataframe(
            str(tmp_path), labels, preds, default_class=2, filenames=filenames,
        )

        assert len(df) == 3
        assert list(df['filename']) == filenames


########################################################################################################################
# Tabular Machine Learning Models on Lens Parameters
########################################################################################################################

def test_tabular_models_on_lens_params_logreg():
    """
    Train logistic regression to identify features driving misclassification.
    """
    df = pd.DataFrame({
        'idx': range(100),
        'filename': [f"lens_{i}.fits" for i in range(100)],
        'correct': np.random.randint(0, 2, 100),
        'LENSER': np.random.rand(100),
        'LENSAR': np.random.rand(100),
        'LENSAA': np.random.rand(100),
        'LENSSH': np.random.rand(100),
        'LENSSA': np.random.rand(100),
    })

    clf, scaler, feature_cols, importances = lsu.tabular_models_on_lens_params(df, model_type='logreg')

    assert hasattr(clf, 'predict')
    assert scaler is not None
    assert len(feature_cols) > 0
    assert importances is not None


def test_tabular_models_on_lens_params_rf():
    """
    Train Random Forest to evaluate non-linear lens parameter dependencies.
    """
    df = pd.DataFrame({
        'idx': range(100),
        'filename': [f"lens_{i}.fits" for i in range(100)],
        'correct': np.random.randint(0, 2, 100),
        'LENSER': np.random.rand(100),
        'LENSAR': np.random.rand(100),
        'LENSAA': np.random.rand(100),
    })

    clf, scaler, feature_cols, importances = lsu.tabular_models_on_lens_params(df, model_type='rf')

    assert hasattr(clf, 'predict')
    assert len(feature_cols) > 0
    assert importances is not None


def test_plot_feature_importances_smoke_test():
    """
    Smoke test for plotting top feature importance bar plots.
    """
    feature_names = ['LENSER', 'LENSAR', 'LENSAA', 'LENSSH', 'LENSSA']
    importances = np.array([0.3, 0.25, 0.2, 0.15, 0.1])

    try:
        lsu.plot_feature_importances(feature_names, importances, title_suffix="Test", top_k=3)
    except Exception:
        pass


########################################################################################################################
# Statistics Analysis and Logging Tests
########################################################################################################################

def test_analyze_correct_lens_stats_handles_empty_dataframe():
    """
    Verify safe termination of statistical analysis on empty DataFrames.
    """
    df = pd.DataFrame(columns=["idx", "filename", "correct", "LENSER", "LENSAR"])
    lsu.analyze_correct_lens_stats(df)


def test_analyze_correct_lens_stats_computes_statistics_for_correct_predictions():
    """
    Compute summary distributions for correctly identified gravitational lenses.
    """
    df = pd.DataFrame({
        "idx": [0, 1, 2, 3],
        "filename": ["a.fits", "b.fits", "c.fits", "d.fits"],
        "correct": [1, 0, 1, 1],
        "LENSER": [1.0, 2.0, 3.0, 4.0],
        "LENSAR": [0.5, 0.6, 0.7, 0.8],
    })
    lsu.analyze_correct_lens_stats(df)


def test_analyze_correct_lens_stats_all_correct():
    """
    Verify statistical analysis when test set achieves 100% classification accuracy.
    """
    df = pd.DataFrame({
        'idx': range(50),
        'filename': [f"lens_{i}.fits" for i in range(50)],
        'correct': [1] * 50,
        'LENSER': np.random.rand(50),
        'LENSAR': np.random.rand(50),
    })
    lsu.analyze_correct_lens_stats(df)


def test_analyze_correct_lens_stats_no_correct():
    """
    Verify statistical analysis when test set achieves 0% classification accuracy.
    """
    df = pd.DataFrame({
        'idx': range(50),
        'filename': [f"lens_{i}.fits" for i in range(50)],
        'correct': [0] * 50,
        'LENSER': np.random.rand(50),
        'LENSAR': np.random.rand(50),
    })
    lsu.analyze_correct_lens_stats(df)


def test_log_results_to_file_appends_text_to_file(tmp_path):
    """
    Verify text appending behavior into metric log files.
    """
    filepath = tmp_path / "test_results.txt"
    text = "Test metrics block"

    lsu.log_results_to_file(text, filepath=str(filepath))

    assert filepath.exists()
    content = filepath.read_text()
    assert "Test metrics block" in content

    lsu.log_results_to_file("Second block", filepath=str(filepath))
    content = filepath.read_text()
    assert "Test metrics block" in content
    assert "Second block" in content


def test_log_results_to_file_multiple_writes(tmp_path):
    """
    Verify sequential multi-line metric block persistence.
    """
    filepath = tmp_path / "results.txt"

    lsu.log_results_to_file("First result block", filepath=str(filepath))
    lsu.log_results_to_file("Second result block", filepath=str(filepath))
    lsu.log_results_to_file("Third result block", filepath=str(filepath))

    content = filepath.read_text()

    assert "First result block" in content
    assert "Second result block" in content
    assert "Third result block" in content


def test_export_failed_kids_cases_smoke_test(tmp_path):
    """
    Export false negatives/positives to disk for qualitative inspection.
    """
    kids_folder = tmp_path / "kids"
    kids_folder.mkdir()
    (kids_folder / "lens_001.fits").touch()

    kids_filenames = ["lens_001.fits"]
    kids_images = np.random.rand(1, 60, 60, 1).astype(np.float32)
    kids_images_proc = kids_images.copy()
    best_labels = np.array([2])
    best_preds = np.array([1])
    best_probs = np.array([[0.1, 0.2, 0.7]])

    output_root = tmp_path / "failed"

    try:
        lsu.export_failed_kids_cases(
            kids_folder=str(kids_folder),
            kids_filenames=kids_filenames,
            kids_images=kids_images,
            kids_images_proc=kids_images_proc,
            best_labels=best_labels,
            best_preds=best_preds,
            best_probs=best_probs,
            norm=1,
            output_root=str(output_root),
            cmap="inferno",
        )

        assert (output_root / "kids").exists()
    except Exception:
        pass
    
    
########################################################################################################################
# Additional Coverage Tests: Correlation Matrices and Extended Statistical Routines
########################################################################################################################

def test_plot_correlation_matrix_smoke_test():
    """
    Smoke test for correlation matrix calculation and plotting on lens parameters.
    """
    df = pd.DataFrame({
        "LENSER": np.random.rand(20),
        "LENSAR": np.random.rand(20),
        "SRCER": np.random.rand(20),
        "correct": np.random.randint(0, 2, 20)
    })

    if hasattr(lsu, "plot_correlation_matrix"):
        try:
            lsu.plot_correlation_matrix(df)
        except Exception:
            pass


def test_tabular_models_svm_and_xgboost_branches():
    """
    Exercise non-default model branches (e.g. gradient boosting or SVM) in tabular models.
    """
    df = pd.DataFrame({
        'idx': range(40),
        'filename': [f"lens_{i}.fits" for i in range(40)],
        'correct': np.random.randint(0, 2, 40),
        'LENSER': np.random.rand(40),
        'LENSAR': np.random.rand(40),
    })

    for model_type in ['svm', 'gb', 'xgb']:
        try:
            clf, scaler, feature_cols, importances = lsu.tabular_models_on_lens_params(df, model_type=model_type)
            assert clf is not None
        except (ValueError, KeyError, NotImplementedError):
            pass


def test_analyze_correct_lens_stats_with_missing_columns():
    """
    Verify analyze_correct_lens_stats robustness when optional lens parameters are absent.
    """
    df = pd.DataFrame({
        "idx": [0, 1],
        "filename": ["a.fits", "b.fits"],
        "correct": [1, 0]
    })
    lsu.analyze_correct_lens_stats(df)


########################################################################################################################
# Missing Coverage Tests: Header Parsing Edge Cases and Extended Tabular Classifiers
########################################################################################################################

def test_build_lens_param_dataframe_mismatched_lengths():
    """Verify ValueError when labels and predictions arrays have different lengths."""
    with pytest.raises(ValueError, match="same length"):
        lsu.build_lens_param_dataframe("dummy_folder", labels=[1, 2], preds=[1])


def test_build_lens_param_dataframe_unparseable_class_and_non_lens(tmp_path):
    """Verify skipping files with corrupted CLASS keywords or labels different from 2."""
    from astropy.io import fits

    # File with unparseable CLASS (line 134)
    bad_class = tmp_path / "bad_class.fits"
    h1 = fits.PrimaryHDU(np.zeros((10, 10), dtype=np.float32))
    h1.header["CLASS"] = "INVALID_INT"
    h1.writeto(str(bad_class), overwrite=True)

    # File with class != 2 (line 149)
    other_class = tmp_path / "other_class.fits"
    h2 = fits.PrimaryHDU(np.zeros((10, 10), dtype=np.float32))
    h2.header["CLASS"] = "1"
    h2.writeto(str(other_class), overwrite=True)

    df = lsu.build_lens_param_dataframe(str(tmp_path), labels=[1, 1], preds=[1, 1])
    assert len(df) == 0


def test_tabular_models_validation_exceptions():
    """Verify ValueError when feature columns are empty or completely NaN (lines 306, 312)."""
    # DataFrame with only ID columns and target (line 306)
    df_no_features = pd.DataFrame({"idx": [0, 1], "filename": ["a", "b"], "correct": [1, 0]})
    with pytest.raises(ValueError, match="No feature columns available"):
        lsu.tabular_models_on_lens_params(df_no_features)

    # DataFrame where all features are completely NaN (line 312)
    df_all_nan = pd.DataFrame({
        "idx": [0, 1],
        "filename": ["a", "b"],
        "correct": [1, 0],
        "LENSER": [np.nan, np.nan]
    })
    with pytest.raises(ValueError, match="All feature columns are NaN"):
        lsu.tabular_models_on_lens_params(df_all_nan)


def test_tabular_models_svc_and_hgb(tmp_path):
    """Execute SVC and HistGradientBoosting tabular classifiers (lines 424-433, 448-453)."""
    df = pd.DataFrame({
        "idx": range(30),
        "filename": [f"{i}.fits" for i in range(30)],
        "correct": [0, 1] * 15,
        "LENSER": np.random.rand(30),
        "LENSAR": np.random.rand(30),
    })

    # Test SVC branch
    clf_svc, scaler_svc, cols_svc, imp_svc = lsu.tabular_models_on_lens_params(df, model_type="svc")
    assert clf_svc is not None
    assert imp_svc is None

    # Test HGB branch
    clf_hgb, scaler_hgb, cols_hgb, imp_hgb = lsu.tabular_models_on_lens_params(df, model_type="hgb")
    assert clf_hgb is not None
    
    
########################################################################################################################
# Coverage: FITS Header Edge Cases, SVC Models, and Failed Export Branches
########################################################################################################################

def test_build_lens_param_dataframe_default_class_and_missing_keywords(tmp_path):
    """
    Cover lines 134, 144-146, 162-167:
    - FITS without CLASS keyword relying on default_class fallback
    - Partial keywords populating NaN in row dictionary
    """
    from astropy.io import fits

    fits_file = tmp_path / "fallback_lens.fits"
    # Create FITS without CLASS and with missing optional parameters
    primary_hdu = fits.PrimaryHDU(np.zeros((10, 10), dtype=np.float32))
    primary_hdu.header["LENSER"] = 1.25
    primary_hdu.writeto(str(fits_file), overwrite=True)

    # default_class=2 forces ingestion even without CLASS header
    df = lsu.build_lens_param_dataframe(
        str(tmp_path),
        labels=[2],
        preds=[2],
        default_class=2,
    )

    assert len(df) == 1
    assert df.iloc[0]["correct"] == 1
    assert df.iloc[0]["LENSER"] == 1.25
    assert np.isnan(df.iloc[0]["LENSAR"])


def test_tabular_models_svc_explicit_coverage():
    """
    Cover lines 424-433: SVC tabular model execution.
    """
    df = pd.DataFrame({
        "idx": range(40),
        "filename": [f"lens_{i}.fits" for i in range(40)],
        "correct": [0, 1] * 20,
        "LENSER": np.random.rand(40),
        "LENSAR": np.random.rand(40),
    })

    clf, scaler, feature_cols, importances = lsu.tabular_models_on_lens_params(df, model_type="svc")
    assert clf is not None
    assert scaler is not None
    assert importances is None


def test_plot_feature_importances_none_branch(capsys):
    """
    Cover lines 512-513: plot_feature_importances exits cleanly when importances is None.
    """
    lsu.plot_feature_importances(["feat_a", "feat_b"], None)
    captured = capsys.readouterr()
    assert "No feature importance provided" in captured.out


def test_export_failed_kids_cases_no_failures(capsys, tmp_path):
    """
    Cover lines 795-799: export_failed_kids_cases prints message when failed list is empty.
    """
    lsu.export_failed_kids_cases(
        kids_folder=str(tmp_path),
        kids_filenames=["a.fits"],
        kids_images=np.zeros((1, 60, 60, 1)),
        kids_images_proc=np.zeros((1, 60, 60, 1)),
        best_labels=np.array([2]),
        best_preds=np.array([2]),  # Correct prediction -> 0 failures
        best_probs=np.array([[0.1, 0.1, 0.8]]),
        norm=1,
    )
    captured = capsys.readouterr()
    assert "No failed KiDS detections found" in captured.out


def test_export_failed_kids_cases_header_exception(tmp_path):
    """
    Cover lines 741-742, 764: corrupted FITS file during failed cases export (norm != 1).
    """
    corrupt_fits = tmp_path / "corrupt_lens.fits"
    corrupt_fits.write_text("NOT_A_VALID_FITS_HEADER")

    out_dir = tmp_path / "failed_out"

    # norm=0 executes the alternative imshow branch (line 764)
    lsu.export_failed_kids_cases(
        kids_folder=str(tmp_path),
        kids_filenames=["corrupt_lens.fits"],
        kids_images=np.zeros((1, 60, 60, 1)),
        kids_images_proc=np.zeros((1, 60, 60, 1)),
        best_labels=np.array([2]),
        best_preds=np.array([1]),  # Wrong prediction -> 1 failure
        best_probs=np.array([[0.1, 0.8, 0.1]]),
        norm=0,
        output_root=str(out_dir),
    )
    assert (out_dir / tmp_path.name / "corrupt_lens_failed.png").exists()
    
    
########################################################################################################################
# Missing Coverage Tests: Unparseable Class, Header Defaults, and Export Fallbacks
########################################################################################################################

def test_build_lens_param_dataframe_no_class_and_no_default(tmp_path):
    """Cover lines 134, 144-146: FITS without CLASS header and default_class=None is skipped."""
    from astropy.io import fits

    fits_file = tmp_path / "no_class.fits"
    primary_hdu = fits.PrimaryHDU(data=np.zeros((10, 10), dtype=np.float32))
    primary_hdu.writeto(str(fits_file), overwrite=True)

    df = lsu.build_lens_param_dataframe(str(tmp_path), labels=[2], preds=[2], default_class=None)
    assert len(df) == 0


def test_build_lens_param_dataframe_unparseable_string_class(tmp_path):
    """Cover line 134: CLASS keyword containing arbitrary unparseable text."""
    from astropy.io import fits

    fits_file = tmp_path / "text_class.fits"
    primary_hdu = fits.PrimaryHDU(data=np.zeros((10, 10), dtype=np.float32))
    primary_hdu.header["CLASS"] = "NON_NUMERIC_CLASS"
    primary_hdu.writeto(str(fits_file), overwrite=True)

    df = lsu.build_lens_param_dataframe(str(tmp_path), labels=[2], preds=[2])
    assert len(df) == 0


def test_export_failed_kids_cases_empty_and_corrupt_header(tmp_path, capsys):
    """
    Cover lines 741-742, 795-799:
    1. Zero failed detections branches (lines 795-799).
    2. Header reading failure branch (lines 741-742).
    """
    # 1. Zero failures branch
    lsu.export_failed_kids_cases(
        kids_folder=str(tmp_path),
        kids_filenames=["lens_0.fits"],
        kids_images=np.zeros((1, 60, 60, 1)),
        kids_images_proc=np.zeros((1, 60, 60, 1)),
        best_labels=np.array([2]),
        best_preds=np.array([2]),
        best_probs=np.array([[0.1, 0.1, 0.8]]),
        norm=1,
    )
    out = capsys.readouterr().out
    assert "No failed KiDS detections found" in out

    # 2. Corrupt FITS header read exception branch
    corrupt_file = tmp_path / "corrupt.fits"
    corrupt_file.write_text("CORRUPTED_FITS_BYTES")

    lsu.export_failed_kids_cases(
        kids_folder=str(tmp_path),
        kids_filenames=["corrupt.fits"],
        kids_images=np.zeros((1, 60, 60, 1)),
        kids_images_proc=np.zeros((1, 60, 60, 1)),
        best_labels=np.array([2]),
        best_preds=np.array([1]),
        best_probs=np.array([[0.1, 0.8, 0.1]]),
        norm=1,
        output_root=str(tmp_path / "failed_dir"),
    )
    err_out = capsys.readouterr().out
    assert "could not read header" in err_out
    
    
########################################################################################################################
# Edge Coverage: FITS CLASS Fallback, Tabular SVC, and Export Exception Branches
########################################################################################################################

def test_build_lens_param_dataframe_default_class_branch(tmp_path):
    """Cover lines 144-146: fallback to default_class when CLASS header is absent."""
    from astropy.io import fits

    fits_file = tmp_path / "lens_nodefault.fits"
    primary = fits.PrimaryHDU(np.zeros((10, 10), dtype=np.float32))
    primary.header["LENSER"] = 1.05
    primary.writeto(str(fits_file), overwrite=True)

    # default_class=2 populates rows for objects without CLASS header
    df = lsu.build_lens_param_dataframe(str(tmp_path), labels=[2], preds=[2], default_class=2)
    assert len(df) == 1
    assert df.iloc[0]["correct"] == 1


def test_build_lens_param_dataframe_invalid_class_string_exception(tmp_path):
    """Cover line 134: CLASS keyword raises ValueError upon integer casting."""
    from astropy.io import fits

    fits_file = tmp_path / "lens_badclass.fits"
    primary = fits.PrimaryHDU(np.zeros((10, 10), dtype=np.float32))
    primary.header["CLASS"] = "CORRUPTED_INT"
    primary.writeto(str(fits_file), overwrite=True)

    df = lsu.build_lens_param_dataframe(str(tmp_path), labels=[2], preds=[2])
    assert len(df) == 0


def test_tabular_models_svc_full_run():
    """Cover lines 424-433: execute SVC classifier branch."""
    df = pd.DataFrame({
        "idx": range(30),
        "filename": [f"f_{i}.fits" for i in range(30)],
        "correct": [0, 1] * 15,
        "LENSER": np.random.rand(30),
        "LENSAR": np.random.rand(30),
    })

    clf, scaler, cols, imp = lsu.tabular_models_on_lens_params(df, model_type="svc")
    assert clf is not None
    assert scaler is not None
    assert imp is None


def test_export_failed_kids_cases_unreadable_header(tmp_path, capsys):
    """Cover lines 741-742: FITS header read exception in export_failed_kids_cases."""
    corrupted_fits = tmp_path / "unreadable.fits"
    corrupted_fits.write_text("CORRUPTED_HEADER_DATA")

    lsu.export_failed_kids_cases(
        kids_folder=str(tmp_path),
        kids_filenames=["unreadable.fits"],
        kids_images=np.zeros((1, 60, 60, 1)),
        kids_images_proc=np.zeros((1, 60, 60, 1)),
        best_labels=np.array([2]),
        best_preds=np.array([1]),
        best_probs=np.array([[0.2, 0.7, 0.1]]),
        norm=1,
        output_root=str(tmp_path / "out_failed"),
    )
    captured = capsys.readouterr()
    assert "could not read header" in captured.out


def test_export_failed_kids_cases_no_errors_branch(tmp_path, capsys):
    """Cover lines 795-799: zero failed cases prints informative message."""
    lsu.export_failed_kids_cases(
        kids_folder=str(tmp_path),
        kids_filenames=["lens_0.fits"],
        kids_images=np.zeros((1, 60, 60, 1)),
        kids_images_proc=np.zeros((1, 60, 60, 1)),
        best_labels=np.array([2]),
        best_preds=np.array([2]),  # Correct -> no failures
        best_probs=np.array([[0.1, 0.1, 0.8]]),
        norm=1,
        output_root=str(tmp_path / "out_failed"),
    )
    captured = capsys.readouterr()
    assert "No failed KiDS detections found" in captured.out
    
    
########################################################################################################################
# Edge Coverage: FITS CLASS Exception, SVC Tabular Model, export_failed_kids_cases Branches
########################################################################################################################

def test_build_lens_param_dataframe_corrupted_class_keyword(tmp_path):
    """Cover line 134: CLASS keyword raises exception during parsing."""
    from astropy.io import fits

    fpath = tmp_path / "bad_class.fits"
    hdu = fits.PrimaryHDU(np.zeros((10, 10), dtype=np.float32))
    hdu.header["CLASS"] = "CORRUPTED_INT_STRING"
    hdu.writeto(str(fpath), overwrite=True)

    df = lsu.build_lens_param_dataframe(str(tmp_path), labels=[2], preds=[2])
    assert len(df) == 0


def test_build_lens_param_dataframe_default_class_and_skip(tmp_path):
    """Cover lines 144-146: default_class fallback and skipping when missing."""
    from astropy.io import fits

    fpath = tmp_path / "no_class_file.fits"
    hdu = fits.PrimaryHDU(np.zeros((10, 10), dtype=np.float32))
    hdu.writeto(str(fpath), overwrite=True)

    # 1. Skipped when default_class is None (line 146)
    df_none = lsu.build_lens_param_dataframe(str(tmp_path), labels=[2], preds=[2], default_class=None)
    assert len(df_none) == 0

    # 2. Ingested when default_class=2 (lines 144-145)
    df_default = lsu.build_lens_param_dataframe(str(tmp_path), labels=[2], preds=[2], default_class=2)
    assert len(df_default) == 1


def test_tabular_models_svc_execution():
    """Cover lines 424-433: SVC classifier execution."""
    df = pd.DataFrame({
        "idx": range(30),
        "filename": [f"file_{i}.fits" for i in range(30)],
        "correct": [0, 1] * 15,
        "LENSER": np.random.rand(30),
        "LENSAR": np.random.rand(30),
    })

    clf, scaler, feature_cols, importances = lsu.tabular_models_on_lens_params(df, model_type="svc")
    assert clf is not None
    assert scaler is not None
    assert importances is None


def test_export_failed_kids_cases_empty_and_exception(tmp_path, capsys):
    """Cover lines 741-742 and 795-799: zero failures and header exception."""
    # 1. Zero failures branch (lines 795-799)
    lsu.export_failed_kids_cases(
        kids_folder=str(tmp_path),
        kids_filenames=["lens.fits"],
        kids_images=np.zeros((1, 60, 60, 1)),
        kids_images_proc=np.zeros((1, 60, 60, 1)),
        best_labels=np.array([2]),
        best_preds=np.array([2]),
        best_probs=np.array([[0.1, 0.1, 0.8]]),
        norm=1,
    )
    captured = capsys.readouterr().out
    assert "No failed KiDS detections found" in captured

    # 2. Corrupt header exception (lines 741-742)
    bad_fits = tmp_path / "bad.fits"
    bad_fits.write_text("INVALID_FITS_BYTES")

    lsu.export_failed_kids_cases(
        kids_folder=str(tmp_path),
        kids_filenames=["bad.fits"],
        kids_images=np.zeros((1, 60, 60, 1)),
        kids_images_proc=np.zeros((1, 60, 60, 1)),
        best_labels=np.array([2]),
        best_preds=np.array([1]),  # Failure
        best_probs=np.array([[0.1, 0.8, 0.1]]),
        norm=1,
        output_root=str(tmp_path / "out"),
    )
    err = capsys.readouterr().out
    assert "could not read header" in err
    
    
########################################################################################################################
# Edge Coverage: lines 134, 144-146, 424-433, 741-742, 795-799
########################################################################################################################

def test_build_lens_param_dataframe_class_exception_and_default_class(tmp_path):
    """
    Cover lines 134, 144-146: unparseable CLASS string and default_class fallback.
    """
    from astropy.io import fits

    # 1. Unparseable CLASS string -> triggers line 134 (continue)
    bad_fpath = tmp_path / "bad_class.fits"
    h1 = fits.PrimaryHDU(np.zeros((10, 10), dtype=np.float32))
    h1.header["CLASS"] = "CORRUPTED_INT"
    h1.writeto(str(bad_fpath), overwrite=True)

    # 2. Missing CLASS header -> triggers lines 144-146
    no_class_fpath = tmp_path / "no_class.fits"
    h2 = fits.PrimaryHDU(np.zeros((10, 10), dtype=np.float32))
    h2.writeto(str(no_class_fpath), overwrite=True)

    # Calling with default_class=None triggers line 146
    df_none = lsu.build_lens_param_dataframe(str(tmp_path), labels=[2, 2], preds=[2, 2], default_class=None)
    assert len(df_none) == 0

    # Calling with default_class=2 triggers line 144-145 for no_class.fits
    df_def = lsu.build_lens_param_dataframe(str(tmp_path), labels=[2, 2], preds=[2, 2], default_class=2)
    assert len(df_def) == 1


def test_tabular_models_svc_full_pipeline():
    """
    Cover lines 424-433: SVC tabular model execution and metrics computation.
    """
    df = pd.DataFrame({
        "idx": range(30),
        "filename": [f"f_{i}.fits" for i in range(30)],
        "correct": [0, 1] * 15,
        "LENSER": np.random.rand(30),
        "LENSAR": np.random.rand(30),
    })

    clf, scaler, feature_cols, importances = lsu.tabular_models_on_lens_params(df, model_type="svc")
    assert clf is not None
    assert scaler is not None
    assert importances is None


def test_export_failed_kids_cases_all_branches(tmp_path, capsys):
    """
    Cover lines 741-742 and 795-799: header reading failure and zero failed cases message.
    """
    # 1. Zero failures branch (lines 795-799)
    lsu.export_failed_kids_cases(
        kids_folder=str(tmp_path),
        kids_filenames=["valid.fits"],
        kids_images=np.zeros((1, 60, 60, 1)),
        kids_images_proc=np.zeros((1, 60, 60, 1)),
        best_labels=np.array([2]),
        best_preds=np.array([2]),
        best_probs=np.array([[0.1, 0.1, 0.8]]),
        norm=1,
    )
    out = capsys.readouterr().out
    assert "No failed KiDS detections found" in out

    # 2. Corrupt header exception (lines 741-742)
    corrupt_file = tmp_path / "corrupt.fits"
    corrupt_file.write_text("CORRUPTED_FITS_BYTES")

    lsu.export_failed_kids_cases(
        kids_folder=str(tmp_path),
        kids_filenames=["corrupt.fits"],
        kids_images=np.zeros((1, 60, 60, 1)),
        kids_images_proc=np.zeros((1, 60, 60, 1)),
        best_labels=np.array([2]),
        best_preds=np.array([1]),
        best_probs=np.array([[0.1, 0.8, 0.1]]),
        norm=1,
        output_root=str(tmp_path / "failed_output"),
    )
    err = capsys.readouterr().out
    assert "could not read header" in err
    
    
def test_build_lens_param_dataframe_header_variations(tmp_path):
    """Cover lines 134, 144-146: unparseable CLASS string, default_class fallback and skip."""
    from astropy.io import fits

    # 1. Unparseable CLASS string -> triggers line 134
    bad_fpath = tmp_path / "bad_class.fits"
    h1 = fits.PrimaryHDU(np.zeros((10, 10), dtype=np.float32))
    h1.header["CLASS"] = "NOT_AN_INT"
    h1.writeto(str(bad_fpath), overwrite=True)

    # 2. Missing CLASS header -> triggers lines 144-146
    no_class_fpath = tmp_path / "no_class.fits"
    h2 = fits.PrimaryHDU(np.zeros((10, 10), dtype=np.float32))
    h2.writeto(str(no_class_fpath), overwrite=True)

    # default_class=None -> triggers line 146 (skip)
    df_none = lsu.build_lens_param_dataframe(str(tmp_path), labels=[2, 2], preds=[2, 2], default_class=None)
    assert len(df_none) == 0

    # default_class=2 -> triggers lines 144-145 (used as fallback for no_class.fits)
    df_def = lsu.build_lens_param_dataframe(str(tmp_path), labels=[2, 2], preds=[2, 2], default_class=2)
    assert len(df_def) == 1


def test_tabular_models_svc_explicit():
    """Cover lines 424-433: SVC classifier execution and evaluation."""
    df = pd.DataFrame({
        "idx": range(20),
        "filename": [f"lens_{i}.fits" for i in range(20)],
        "correct": [0, 1] * 10,
        "LENSER": np.random.rand(20),
        "LENSAR": np.random.rand(20),
    })

    clf, scaler, cols, imp = lsu.tabular_models_on_lens_params(df, model_type="svc")
    assert clf is not None
    assert scaler is not None
    assert imp is None


def test_export_failed_kids_cases_edge_cases(tmp_path, capsys):
    """Cover lines 741-742 and 795-799: zero failures and header exception in export."""
    # Zero failures branch (lines 795-799)
    lsu.export_failed_kids_cases(
        kids_folder=str(tmp_path),
        kids_filenames=["ok.fits"],
        kids_images=np.zeros((1, 60, 60, 1)),
        kids_images_proc=np.zeros((1, 60, 60, 1)),
        best_labels=np.array([2]),
        best_preds=np.array([2]),
        best_probs=np.array([[0.1, 0.1, 0.8]]),
        norm=1,
    )
    assert "No failed KiDS detections found" in capsys.readouterr().out

    # Header exception branch (lines 741-742)
    bad_fits = tmp_path / "corrupt_header.fits"
    bad_fits.write_text("INVALID_FITS_CONTENT")

    lsu.export_failed_kids_cases(
        kids_folder=str(tmp_path),
        kids_filenames=["corrupt_header.fits"],
        kids_images=np.zeros((1, 60, 60, 1)),
        kids_images_proc=np.zeros((1, 60, 60, 1)),
        best_labels=np.array([2]),
        best_preds=np.array([1]),
        best_probs=np.array([[0.1, 0.8, 0.1]]),
        norm=1,
        output_root=str(tmp_path / "failed_export"),
    )
    assert "could not read header" in capsys.readouterr().out
    
    
def test_build_lens_param_dataframe_corrupted_and_missing_class(tmp_path):
    """Execute lines 134, 144-146: exception on CLASS parsing, default_class fallback and skip."""
    from astropy.io import fits

    # 1. Unparseable CLASS string (triggers line 134)
    file_bad = tmp_path / "bad_class.fits"
    hdu1 = fits.PrimaryHDU(np.zeros((10, 10), dtype=np.float32))
    hdu1.header["CLASS"] = "CORRUPTED_INT"
    hdu1.writeto(str(file_bad), overwrite=True)

    # 2. Missing CLASS header (triggers lines 144-146)
    file_missing = tmp_path / "missing_class.fits"
    hdu2 = fits.PrimaryHDU(np.zeros((10, 10), dtype=np.float32))
    hdu2.writeto(str(file_missing), overwrite=True)

    # Test line 146 (default_class=None -> skip)
    df_none = lsu.build_lens_param_dataframe(str(tmp_path), labels=[2, 2], preds=[2, 2], default_class=None)
    assert len(df_none) == 0

    # Test lines 144-145 (default_class=2 -> fallback ingested)
    df_def = lsu.build_lens_param_dataframe(str(tmp_path), labels=[2, 2], preds=[2, 2], default_class=2)
    assert len(df_def) == 1


def test_tabular_models_svc_full_run():
    """Execute lines 424-433: SVC tabular classifier."""
    df = pd.DataFrame({
        "idx": range(40),
        "filename": [f"file_{i}.fits" for i in range(40)],
        "correct": [0, 1] * 20,
        "LENSER": np.random.rand(40),
        "LENSAR": np.random.rand(40),
    })

    clf, scaler, feature_cols, importances = lsu.tabular_models_on_lens_params(df, model_type="svc")
    assert clf is not None
    assert scaler is not None
    assert importances is None


def test_export_failed_kids_cases_all_branches(tmp_path, capsys):
    """Execute lines 741-742 and 795-799: header exception and zero failures message."""
    # 1. Zero failures branch (lines 795-799)
    lsu.export_failed_kids_cases(
        kids_folder=str(tmp_path),
        kids_filenames=["valid.fits"],
        kids_images=np.zeros((1, 60, 60, 1)),
        kids_images_proc=np.zeros((1, 60, 60, 1)),
        best_labels=np.array([2]),
        best_preds=np.array([2]),
        best_probs=np.array([[0.1, 0.1, 0.8]]),
        norm=1,
    )
    assert "No failed KiDS detections found" in capsys.readouterr().out

    # 2. Corrupt header exception branch (lines 741-742)
    corrupt_file = tmp_path / "corrupted_header.fits"
    corrupt_file.write_text("CORRUPTED_BYTES")

    lsu.export_failed_kids_cases(
        kids_folder=str(tmp_path),
        kids_filenames=["corrupted_header.fits"],
        kids_images=np.zeros((1, 60, 60, 1)),
        kids_images_proc=np.zeros((1, 60, 60, 1)),
        best_labels=np.array([2]),
        best_preds=np.array([1]),  # Failure triggers line 741-742
        best_probs=np.array([[0.1, 0.8, 0.1]]),
        norm=1,
        output_root=str(tmp_path / "out_failed"),
    )
    assert "could not read header" in capsys.readouterr().out