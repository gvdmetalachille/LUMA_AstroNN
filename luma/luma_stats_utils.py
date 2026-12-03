"""
luma_stats_utils.py

Statistical utilities for the LUMA project.

This module provides tools to:
- build a tabular dataset from FITS headers for class-2 lens objects,
- balance correct and wrong CNN predictions,
- train classical tabular classifiers on header parameters,
- inspect feature importance,
- compute descriptive statistics for correctly classified lenses,
- log textual results to a file.
- analyze wrong predictions in real datasets
"""

__version__ = "1.0.0-beta.3"

########################################################################################################################
# Libraries
########################################################################################################################

# os is used to scan folders and build full file paths.
import os

# Matplotlib is used for feature-importance plots.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# NumPy is used for array conversion, NaN handling, sorting, and numerical utilities.
import numpy as np

# astropy.io.fits is used to open FITS astronomical files and read header metadata.
from astropy.io import fits

# pandas is used to build and manipulate tabular datasets.
import pandas as pd

#csv and pathlib are used for wrong candidates in real datasets
import csv
from pathlib import Path

# sklearn utilities used to prepare and evaluate tabular ML models.
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .luma_decorators import set_decorator_debug, helper, trace, default
########################################################################################################################
# Function: Build lens parameter dataframe
########################################################################################################################
def build_lens_param_dataframe(folder, labels, preds, default_class=None, filenames=None):
    """
    Build a DataFrame containing only class-2 lens objects and their header parameters.

    For each FITS file, the function:
    - reads the FITS header,
    - determines the object class,
    - keeps only objects belonging to class 2,
    - records whether the CNN prediction was correct,
    - extracts a selected set of header parameters.

    Parameters
    ----------
    folder : str
    Directory containing FITS files.
    labels : array-like
    True labels used by the CNN, in the same order as the dataset.
    preds : array-like
    Predicted labels produced by the CNN, in the same order as the dataset.
    default_class : int or None, optional
    If not None and the FITS header does not contain the 'CLASS' keyword,
    this value is used as a fallback class label.
    filenames : list of str or None, optional
    Explicit FITS filenames aligned with labels and preds.
    If provided, these filenames are used instead of scanning the folder
    in sorted order. This is safer when the evaluation pipeline already
    tracks the exact file order.

    Returns
    -------
    pandas.DataFrame
    A DataFrame with one row per lens object and the following fields:
    - idx: global object index,
    - filename: FITS filename,
    - correct: 1 if predicted label equals true label, 0 otherwise,
    - selected FITS header parameters.

    Notes
    -----
    If filenames is None, the function falls back to the historical
    behavior based on sorted folder traversal.
    """

    # Convert inputs to NumPy arrays so that vectorized comparisons work reliably.
    labels = np.asarray(labels)
    preds = np.asarray(preds)

    # Safety check: labels and predictions must have matching length.
    if len(labels) != len(preds):
        raise ValueError("labels and preds must have the same length.")

    # A boolean vector telling whether each prediction is correct.
    correct = preds == labels

    # List of dictionaries that will later become a DataFrame.
    data = []

    # Choose the file traversal strategy.
    # If explicit filenames are provided, trust that order.
    # Otherwise keep the old deterministic folder scan behavior.
    if filenames is None:
        file_list = [
            fname for fname in sorted(os.listdir(folder))
            if fname.lower().endswith((".fits", ".fit", ".fz"))
        ]
    else:
        file_list = list(filenames)

    # Iterate in the same order as labels/preds.
    for idx_global, fname in enumerate(file_list):

        # Safety check in case there are more filenames than label entries.
        if idx_global >= len(labels):
            break

        # Build the full path.
        fpath = os.path.join(folder, fname)

        # Open the FITS file and read the primary header.
        try:
            with fits.open(fpath) as hdul:
                hdu = hdul[0]
                hdr = hdu.header
        except Exception as e:
            print(f"Warning: could not read FITS file {fpath}: {e}")
            continue

        ########################################################################################################
        # Robust class reading
        ########################################################################################################

        # Preferred case: class is explicitly stored in the FITS header.
        if "CLASS" in hdr:
            try:
                label = int(str(hdr["CLASS"]).strip())
            except Exception:
                # If the CLASS keyword exists but cannot be parsed,
                # skip this file.
                continue

        # Fallback case: use a default class if one was provided.
        elif default_class is not None:
            label = default_class

        # If class information is completely unavailable, skip the object.
        else:
            continue

        ########################################################################################################
        # Keep only lens objects
        ########################################################################################################

        # The downstream statistical analysis is explicitly focused on class 2.
        if label != 2:
            continue

        ########################################################################################################
        # Build one output row
        ########################################################################################################

        # Extract the header parameters.
        # If a keyword is missing, store NaN so pandas/scikit-learn can handle it later.
        row = {
            "idx": idx_global,
            "filename": fname,
            "correct": int(correct[idx_global]),
            "LENSER": hdr.get("LENSER", np.nan),
            "LENSAR": hdr.get("LENSAR", np.nan),
            "LENSAA": hdr.get("LENSAA", np.nan),
            "LENSSH": hdr.get("LENSSH", np.nan),
            "LENSSA": hdr.get("LENSSA", np.nan),
            "SRCER": hdr.get("SRCER", np.nan),
            "SRCX": hdr.get("SRCX", np.nan),
            "SRCY": hdr.get("SRCY", np.nan),
            "SRCAR": hdr.get("SRCAR", np.nan),
            "SRCAA": hdr.get("SRCAA", np.nan),
            "SRCSI": hdr.get("SRCSI", np.nan),
        }

        data.append(row)

    # Convert the list of rows into a DataFrame.
    df = pd.DataFrame(data)
    return df


########################################################################################################################
# Function: Balance correct vs wrong cases
########################################################################################################################
def balance_correct_wrong(df, ratio=3):
    """
    Balance the tabular dataset by undersampling correctly classified examples.

    The target variable is the 'correct' column:
    - 0 means the CNN prediction was wrong,
    - 1 means the CNN prediction was correct.

    Since correctly classified examples may be much more frequent, this function
    undersamples them so that their count is at most `ratio` times the number of
    wrong examples.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame containing at least the 'correct' column.
    ratio : int, optional
        Desired maximum ratio between correct and wrong examples.

    Returns
    -------
    pandas.DataFrame
        A shuffled and more balanced DataFrame.
    """

    # Split the dataset into wrong and correct predictions.
    df_wrong = df[df["correct"] == 0]
    df_corr = df[df["correct"] == 1]

    # Number of wrong examples defines how many correct examples we want to keep.
    n_wrong = len(df_wrong)
    n_corr_keep = min(len(df_corr), ratio * n_wrong)

    # Random undersampling with fixed seed for reproducibility.
    df_corr_sample = df_corr.sample(n=n_corr_keep, random_state=42)

    # Merge, shuffle, and reset index.
    df_bal = (
        pd.concat([df_wrong, df_corr_sample], axis=0)
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )

    return df_bal


########################################################################################################################
# Function: Train tabular models on lens parameters
########################################################################################################################
########################################################################################################################
# Function: Train tabular models on lens parameters
########################################################################################################################
def tabular_models_on_lens_params(df, model_type="logreg"):
    """
    Train a classical tabular machine-learning model on FITS-header lens parameters.

    The goal is to predict whether the CNN classification was correct, using only
    tabular parameters extracted from FITS headers.

    Supported model types
    ---------------------
    - 'logreg' : Logistic Regression
    - 'rf' : Random Forest
    - 'xgb' : XGBoost
    - 'svc' : Support Vector Classifier with RBF kernel
    - 'knn' : K-Nearest Neighbors
    - 'gb' : Gradient Boosting
    - 'hgb' : Histogram-based Gradient Boosting

    Parameters
    ----------
    df : pandas.DataFrame
    Input DataFrame containing features and the target column 'correct'.
    model_type : str, optional
    Identifier of the model to train.

    Returns
    -------
    tuple
    A tuple containing:
    - clf : trained classifier,
    - scaler : fitted scaler or None,
    - feature_cols : list of feature names,
    - importances : feature-importance array or None.

    Notes
    -----
    - Missing values are imputed using the median.
    - Standardization is applied only to models that typically benefit from scaling.
    - A validation split is used to print summary metrics.
    """

    # Use all columns except identifiers and target as input features.
    feature_cols = [c for c in df.columns if c not in ["idx", "filename", "correct"]]

    if len(feature_cols) == 0:
        raise ValueError("No feature columns available for tabular modeling.")

    df_model = df[["idx", "correct"] + feature_cols].copy()
    valid_feature_cols = [c for c in feature_cols if not df_model[c].isna().all()]

    if len(valid_feature_cols) == 0:
        raise ValueError("All feature columns are NaN. Cannot train tabular models.")

    # Feature matrix and target vector.
    X = df[valid_feature_cols].values
    y = df["correct"].values

    ####################################################################################################################
    # Missing-value handling
    ####################################################################################################################

    # Median imputation is robust and simple for tabular numeric parameters.
    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(X)

    ####################################################################################################################
    # Train/validation split
    ####################################################################################################################

    # stratify=y preserves the proportion of correct/wrong labels in both subsets.
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )

    # These variables are initialized here because not every model uses scaling
    # and not every model exposes feature importances.
    scaler = None
    importances = None

    ####################################################################################################################
    # Logistic Regression
    ####################################################################################################################
    if model_type == "logreg":
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)

        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_val_s)

        # Absolute value of coefficients is used as a simple feature-importance proxy.
        coef = clf.coef_.ravel()
        importances = np.abs(coef)

    ####################################################################################################################
    # Random Forest
    ####################################################################################################################
    elif model_type == "rf":
        clf = RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            random_state=42,
            class_weight="balanced",
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_val)

        # Tree-based models naturally expose feature importances.
        importances = clf.feature_importances_

    ####################################################################################################################
    # XGBoost
    ####################################################################################################################
    elif model_type == "xgb":
        from xgboost import XGBClassifier

        clf = XGBClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_val)

        # XGBoost exposes feature importance through the underlying booster object.
        booster = clf.get_booster()
        score_dict = booster.get_score(importance_type="gain")

        # Convert the dictionary into an array aligned with valid_feature_cols.
        importances = np.zeros(len(valid_feature_cols), dtype=np.float32)
        for i, _ in enumerate(valid_feature_cols):
            key = f"f{i}"
            importances[i] = score_dict.get(key, 0.0)

    ####################################################################################################################
    # Support Vector Classifier
    ####################################################################################################################
    elif model_type == "svc":
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)

        clf = SVC(kernel="rbf", class_weight="balanced")
        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_val_s)

        # No direct feature importance for a non-linear RBF SVC.
        importances = None

    ####################################################################################################################
    # K-Nearest Neighbors
    ####################################################################################################################
    elif model_type == "knn":
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)

        clf = KNeighborsClassifier(n_neighbors=7)
        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_val_s)

        # KNN does not provide native feature importances.
        importances = None

    ####################################################################################################################
    # Gradient Boosting
    ####################################################################################################################
    elif model_type == "gb":
        clf = GradientBoostingClassifier(random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_val)
        importances = clf.feature_importances_

    ####################################################################################################################
    # Histogram-based Gradient Boosting
    ####################################################################################################################
    elif model_type == "hgb":
        clf = HistGradientBoostingClassifier(random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_val)

        # This model does not expose importances in the same simple way here.
        importances = None

    ####################################################################################################################
    # Invalid model choice
    ####################################################################################################################
    else:
        raise ValueError(
            "model_type must be 'logreg', 'rf', 'xgb', 'svc', 'knn', 'gb' or 'hgb'."
        )

    ####################################################################################################################
    # Metrics and report
    ####################################################################################################################

    acc = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)

    header = f"=== {model_type.upper()} on Lens parameters (class 2, balanced) ==="
    metrics_text = (
        f"{header}\n"
        f"Accuracy: {acc * 100:.2f}% | F1: {f1:.3f}\n"
        f"{classification_report(y_val, y_pred, digits=3)}"
    )

    print(metrics_text)

    # Save results to disk so experiments can be tracked over time.
    log_results_to_file(metrics_text, filepath="../lens_param_models_results.txt")

    return clf, scaler, valid_feature_cols, importances


########################################################################################################################
# Function: Plot feature importances
########################################################################################################################
def plot_feature_importances(feature_names, importances, title_suffix="", top_k=None):
    """
    Plot feature importances as a horizontal bar chart.

    This function can be used with:
    - Logistic Regression, using absolute coefficients,
    - Random Forest,
    - XGBoost,
    - Gradient Boosting.

    Parameters
    ----------
    feature_names : list or array-like
        Names of the input features.
    importances : array-like or None
        Importance values aligned with feature_names.
    title_suffix : str, optional
        Extra text appended to the title.
    top_k : int or None, optional
        If provided, only the top-k most important features are shown.
    """

    # Some models do not provide feature importances.
    if importances is None:
        print("No feature importance provided.")
        return

    # Convert to NumPy arrays for sorting and slicing.
    importances = np.array(importances, dtype=float)
    feature_names = np.array(feature_names)

    # Sort by descending importance.
    idx = np.argsort(importances)[::-1]
    importances = importances[idx]
    feature_names = feature_names[idx]

    # Keep only the top-k features if requested.
    if top_k is not None:
        importances = importances[:top_k]
        feature_names = feature_names[:top_k]

    # y positions for the horizontal bar plot.
    y_pos = np.arange(len(feature_names))

    plt.figure(figsize=(8, 5))
    plt.barh(y_pos, importances[::-1])
    plt.yticks(y_pos, feature_names[::-1])
    plt.xlabel("Relative importance")

    title = "Feature importance"
    if title_suffix:
        title += f" ({title_suffix})"

    plt.title(title)
    plt.tight_layout()
    plt.show()


########################################################################################################################
# Function: Log results to file
########################################################################################################################
def log_results_to_file(text, filepath="lens_param_models_results.txt"):
    """
    Append a block of text to a log file.

    Parameters
    ----------
    text : str
        Text block to write.
    filepath : str, optional
        Destination file path.

    Notes
    -----
    The file is opened in append mode ('a'), so repeated experiments are stored
    one after another instead of overwriting previous results.
    """

    with open(filepath, "a", encoding="utf-8") as f:
        f.write(text + "\n")


########################################################################################################################
# Function: Analyze correctly classified lens statistics
########################################################################################################################
def analyze_correct_lens_stats(df):
    """
    Compute descriptive statistics for correctly classified lens objects.

    The function filters the DataFrame to keep only rows where:
    - the object is already a lens sample in the table,
    - the CNN prediction was correct, i.e. correct == 1.

    Then it prints:
    - the number of correctly classified lenses,
    - descriptive statistics for each numeric parameter.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame produced by build_lens_param_dataframe() or an equivalent table.

    Returns
    -------
    None
        The function prints the descriptive table and does not return anything.
    """

    # Keep only correctly classified cases.
    df_corr = df[df["correct"] == 1]

    print("=== Statistics for correctly classified lenses (CLASS=2, correct=1) ===")
    print(f"Number of correct lenses: {len(df_corr)}")
    print()

    # Exclude non-parameter columns.
    param_cols = [c for c in df_corr.columns if c not in ["idx", "correct"]]

    # If there are no correct examples, stop early.
    if len(df_corr) == 0:
        print("No correctly classified lenses in this dataset.")
        return

    # pandas describe() gives a compact summary of the distribution.
    desc = df_corr[param_cols].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    print(desc)
    print()

########################################################################################################################
# Function: Export failed KiDS case
########################################################################################################################
def export_failed_kids_cases(
    kids_folder,
    kids_filenames,
    kids_images,
    kids_images_proc,
    best_labels,
    best_preds,
    best_probs,
    norm,
    output_root="failed",
    cmap="inferno",
):
    """
    Export KiDS images that the network fails to detect.

    A failed detection is defined here as:
        true label = 2 (Lens)
        predicted label != 2

    For every failed case, the function:
    1. creates the directory failed/<kids_folder_name>/ if it does not exist,
    2. reads the FITS header of the original KiDS file,
    3. extracts all header keywords,
    4. saves a PNG image of the lens using a color map,
    5. writes a CSV file containing:
       - file index,
       - FITS filename,
       - true/predicted labels,
       - class probabilities,
       - exported PNG name,
       - FITS header parameters.

    Parameters
    ----------
    kids_folder : str or pathlib.Path
        Path to the KiDS folder used for inference.
        Example: "KiDSlens"

    kids_filenames : list of str
        List of FITS filenames in the same order as the images passed
        through inference.

    kids_images_proc : np.ndarray
        Array of processed KiDS images used for inference.
        Expected shape: (N, H, W, 1) or compatible.

    best_labels : np.ndarray
        True labels associated with the KiDS images.
        In the current setup, KiDS images are typically assigned label 2.

    best_preds : np.ndarray
        Final predicted labels output by the model.

    best_probs : np.ndarray
        Predicted class probabilities for each image.
        Expected shape: (N, num_classes).

    output_root : str, optional
        Root folder where failed cases will be stored.
        Default is "failed".

    cmap : str, optional
        Matplotlib colormap used to export the PNG image.
        Default is "inferno".

    Returns
    -------
    None
        The function writes files to disk and prints status messages.

    Notes
    -----
    - This function assumes that kids_filenames, kids_images_proc,
      best_labels, best_preds, and best_probs all refer to the same
      images and preserve the same order.
    - If the FITS header cannot be read for one file, the image is still
      exported and the CSV row is written with only the prediction fields.
    """
    # ----------------------------------------------------------------------------------
    # Build the output folder:
    # failed/<name_of_kids_folder>/
    # Example:
    #   kids_folder = "KiDSlens"
    #   --> output folder = failed/KiDSlens/
    # ----------------------------------------------------------------------------------
    kids_folder_name = Path(kids_folder).name
    out_dir = Path(output_root) / kids_folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------------------------
    # Identify failed detections.
    # We define a failed KiDS detection as a true lens (class 2)
    # that is not predicted as class 2.
    # ----------------------------------------------------------------------------------
    failed_idx = np.where((best_labels == 2) & (best_preds != 2))[0]

    print(f"Exporting {len(failed_idx)} failed KiDS detections to: {out_dir}")

    # This list will store one dictionary per failed image.
    # Each dictionary becomes one row in the final CSV.
    rows = []

    # ----------------------------------------------------------------------------------
    # Loop over all failed indices and export both metadata and image.
    # ----------------------------------------------------------------------------------
    for idx in failed_idx:
        # Original FITS filename associated with this failed case.
        filename = kids_filenames[idx]

        # Full path to the FITS file.
        fits_path = Path(kids_folder) / filename

        # Dictionary that will store the FITS header values.
        # If header reading fails, this remains empty.
        header_dict = {}

        # --------------------------------------------------------------------------
        # Read FITS header from the original file.
        # We assume the primary header is in HDU 0.
        # --------------------------------------------------------------------------
        try:
            with fits.open(fits_path) as hdul:
                header = hdul[0].header
                header_dict = dict(header)
        except Exception as e:
            print(f"Warning: could not read header from {fits_path}: {e}")

        # --------------------------------------------------------------------------
        # Build the output PNG filename.
        # Example:
        #   original file: lens_001.fits
        #   exported file: lens_001_failed.png
        # --------------------------------------------------------------------------
        image_name = Path(filename).stem + "_failed.png"
        image_path = out_dir / image_name

        # --------------------------------------------------------------------------
        # Save the processed KiDS image with a color map.
        # The processed image because it is the same one used by the network.
        # It's possible to replace kids_images_proc[idx] with kids_images[idx].
        # --------------------------------------------------------------------------
        plt.figure(figsize=(4, 4))
        if norm==1:
            plt.imshow(kids_images_proc[idx].squeeze(), cmap=cmap, origin="lower")
        else:
            plt.imshow(kids_images[idx].squeeze(), cmap=cmap, origin="lower")
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title(
            f"{filename}\n"
            f"true={best_labels[idx]} pred={best_preds[idx]} "
            f"P1={best_probs[idx, 1]:.3f} P2={best_probs[idx, 2]:.3f}",
            fontsize=8
        )
        plt.tight_layout()
        plt.savefig(image_path, dpi=150, bbox_inches="tight")
        plt.close()

        # --------------------------------------------------------------------------
        # Create the base CSV row with model-related information.
        # --------------------------------------------------------------------------
        row = {
            "index": int(idx),
            "filename": filename,
            "true_label": int(best_labels[idx]),
            "pred_label": int(best_preds[idx]),
            "prob_class_1": float(best_probs[idx, 1]),
            "prob_class_2": float(best_probs[idx, 2]),
            "exported_image": image_name,
        }

        # --------------------------------------------------------------------------
        # Append all FITS header keywords to the row.
        # This makes the CSV very rich, but possibly wide.
        # If needed, later it's possible to filter only a subset of keys.
        # --------------------------------------------------------------------------
        for key, value in header_dict.items():
            key_str = str(key)

            # Avoid overwriting already existing columns.
            if key_str not in row:
                row[key_str] = value

        # Add the final row to the list of failed cases.
        rows.append(row)

    # ----------------------------------------------------------------------------------
    # Write the CSV file only if at least one failed case exists.
    # ----------------------------------------------------------------------------------
    if rows:
        # Collect all keys appearing in any row.
        # This is necessary because some FITS headers may contain
        # slightly different sets of keywords.
        all_keys = set()
        for row in rows:
            all_keys.update(row.keys())

        # Keep the most important prediction fields at the beginning.
        preferred = [
            "index",
            "filename",
            "true_label",
            "pred_label",
            "prob_class_1",
            "prob_class_2",
            "exported_image",
        ]

        # All remaining keys (typically FITS header keywords)
        # are appended in alphabetical order.
        remaining = sorted(k for k in all_keys if k not in preferred)
        fieldnames = preferred + remaining

        # Output CSV path.
        csv_path = out_dir / "failed_kids_detections.csv"

        # Write the table to disk.
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
                extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(rows)

        print(f"CSV saved to: {csv_path}")
    else:
        print("No failed KiDS detections found.")