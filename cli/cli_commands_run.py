"""
cli_commands_run.py

Operational CLI commands for the LUMA workflow.

Version: 1.0.0 beta.5
Date: 06/07/2026
State: working
"""

########################################################################################################################
# Third-Party Libraries
########################################################################################################################
import rich_click as click

########################################################################################################################
# Pipeline Libraries
########################################################################################################################
from luma_pipeline import (
    run_pipeline,
    prepare_only,
    train_only,
    evaluate_only,
    predict_only,
    stats_only,
)

########################################################################################################################
# Common CLI Libraries
########################################################################################################################
from cli.cli_common import DEFAULT_CONFIG, SCRIPT_VERSION, get_cfg, info

########################################################################################################################
# GUI
########################################################################################################################
from luma_gui import start_gui

########################################################################################################################
# Function: Register operational commands
########################################################################################################################
def register_run_commands(cli):
    """
    Register the main operational CLI commands on the root application.

    Parameters
    ----------
    cli : click.Group
        Root click command group.

    Returns
    -------
    None
        The function registers commands and does not return anything.
    """

    ####################################################################################################################
    # Command: Run
    ####################################################################################################################
    @cli.command("run")
    @click.option(
        "--config",
        "config_path",
        type=click.Path(path_type=None, exists=True, dir_okay=False),
        default=str(DEFAULT_CONFIG),
        show_default=True,
        help="Path to the configuration file.",
    )
    @click.pass_context
    def run_cmd(ctx, config_path):
        """
        Run the full legacy LUMA pipeline.
        """
        cfg = get_cfg(ctx, DEFAULT_CONFIG.__class__(config_path))
        info(f"[INFO] Running full pipeline - {SCRIPT_VERSION}", ctx.obj["verbose"], 1)
        run_pipeline(cfg)

    ####################################################################################################################
    # Command: Prepare
    ####################################################################################################################
    @cli.command("prepare")
    @click.option(
        "--config",
        "config_path",
        type=click.Path(path_type=None, exists=True, dir_okay=False),
        default=str(DEFAULT_CONFIG),
        show_default=True,
        help="Path to the configuration file.",
    )
    @click.pass_context
    def prepare_cmd(ctx, config_path):
        """
        Prepare the dataset and loaders only.
        """
        cfg = get_cfg(ctx, DEFAULT_CONFIG.__class__(config_path))
        result = prepare_only(cfg)

        info(f"[INFO] Preparation completed - {SCRIPT_VERSION}", ctx.obj["verbose"], 1)
        info(f"[INFO] Number of samples: {len(result['labels'])}", ctx.obj["verbose"], 1)
        info(f"[INFO] Train set size: {len(result['train_loader'].dataset)}", ctx.obj["verbose"], 2)
        info(f"[INFO] Test set size: {len(result['test_loader'].dataset)}", ctx.obj["verbose"], 2)

    ####################################################################################################################
    # Command: Train
    ####################################################################################################################
    @cli.command("train")
    @click.option(
        "--config",
        "config_path",
        type=click.Path(path_type=None, exists=True, dir_okay=False),
        default=str(DEFAULT_CONFIG),
        show_default=True,
        help="Path to the configuration file.",
    )
    @click.pass_context
    def train_cmd(ctx, config_path):
        """
        Run the training-oriented workflow.
        """
        cfg = get_cfg(ctx, DEFAULT_CONFIG.__class__(config_path))
        result = train_only(cfg)

        info(f"[INFO] Training workflow completed - {SCRIPT_VERSION}", ctx.obj["verbose"], 1)

        if result.get("acc") is not None:
            print(f"Accuracy: {result['acc']:.2f}%")

    ####################################################################################################################
    # Command: Evaluate
    ####################################################################################################################
    @cli.command("evaluate")
    @click.option(
        "--config",
        "config_path",
        type=click.Path(path_type=None, exists=True, dir_okay=False),
        default=str(DEFAULT_CONFIG),
        show_default=True,
        help="Path to the configuration file.",
    )
    @click.pass_context
    def evaluate_cmd(ctx, config_path):
        """
        Run the evaluation workflow.
        """
        cfg = get_cfg(ctx, DEFAULT_CONFIG.__class__(config_path))
        result = evaluate_only(cfg)

        info(f"[INFO] Evaluation workflow completed - {SCRIPT_VERSION}", ctx.obj["verbose"], 1)

        if result.get("acc") is not None:
            print(f"Accuracy: {result['acc']:.2f}%")

    ####################################################################################################################
    # Command: Predict
    ####################################################################################################################
    @cli.command("predict")
    @click.option(
        "--config",
        "config_path",
        type=click.Path(path_type=None, exists=True, dir_okay=False),
        default=str(DEFAULT_CONFIG),
        show_default=True,
        help="Path to the configuration file.",
    )
    @click.pass_context
    def predict_cmd(ctx, config_path):
        """
        Run the prediction / inference workflow.
        """
        cfg = get_cfg(ctx, DEFAULT_CONFIG.__class__(config_path))
        result = predict_only(cfg)

        info(f"[INFO] Prediction workflow completed - {SCRIPT_VERSION}", ctx.obj["verbose"], 1)

        if result.get("best_probs") is not None:
            print(f"Predictions computed: {len(result['best_probs'])}")

    ####################################################################################################################
    # Command: Stats
    ####################################################################################################################
    @cli.command("stats")
    @click.option(
        "--config",
        "config_path",
        type=click.Path(path_type=None, exists=True, dir_okay=False),
        default=str(DEFAULT_CONFIG),
        show_default=True,
        help="Path to the configuration file.",
    )
    @click.pass_context
    def stats_cmd(ctx, config_path):
        """
        Run the metadata-based statistical analysis workflow.
        """
        cfg = get_cfg(ctx, DEFAULT_CONFIG.__class__(config_path))
        stats_only(cfg)

    ####################################################################################################################
    # Command: Info
    ####################################################################################################################
    ########################################################################################################################
    # Function: build_info_text
    ########################################################################################################################
    def build_info_text():
        """
        Build the full English description of the LUMA pipeline shown by the
        CLI `info` command and reusable from the GUI.

        Returns
        -------
        str
            Full multiline information text for the LUMA application.
        """
        return (
            "\n"
            "LUMA PIPELINE OVERVIEW\n"
            "======================\n"
            "\n"
            "LUMA is a deep-learning pipeline for astronomical image classification,\n"
            "with a particular focus on workflows involving simulated data, CNN-based\n"
            "training, external evaluation datasets, and final metadata-driven analysis.\n"
            "\n"
            "GENERAL WORKFLOW\n"
            "----------------\n"
            "1. Load the main training dataset.\n"
            "   The pipeline reads the simulated FITS images, applies the configured\n"
            "   preprocessing, computes global dataset statistics, and builds the\n"
            "   train/test data loaders used downstream.\n"
            "\n"
            "2. Build or load the CNN model.\n"
            "   The pipeline constructs the convolutional neural network, computes\n"
            "   class weights for imbalance handling, and then decides whether to\n"
            "   load an existing checkpoint or train the model from scratch.\n"
            "\n"
            "3. Evaluate the model on the selected dataset.\n"
            "   Depending on the configuration, LUMA can evaluate on:\n"
            "   - the internal test split,\n"
            "   - an external two-class dataset,\n"
            "   - the KiDSlens branch with dedicated preprocessing and test-time augmentation.\n"
            "\n"
            "4. Plot metrics and qualitative outputs.\n"
            "   When predictions are available, the pipeline can generate final plots,\n"
            "   including classification metrics and feature-map visualizations.\n"
            "\n"
            "5. Run the final statistical analysis.\n"
            "   After evaluation, LUMA can build a metadata-based dataframe from FITS\n"
            "   headers, compare correct and wrong predictions, and train tabular models\n"
            "   to investigate which physical or observational parameters are associated\n"
            "   with successful or failed detections.\n"
            "\n"
            "MAIN COMMANDS\n"
            "-------------\n"
            "luma run\n"
            "   Run the full historical pipeline end-to-end.\n"
            "\n"
            "luma prepare\n"
            "   Prepare the dataset and loaders only.\n"
            "\n"
            "luma train\n"
            "   Prepare the data and run the model-loading / training stage.\n"
            "\n"
            "luma evaluate\n"
            "   Run the selected evaluation branch.\n"
            "\n"
            "luma predict\n"
            "   Run the inference-oriented branch and obtain predictions / probabilities.\n"
            "\n"
            "luma stats\n"
            "   Run the metadata-based statistical analysis.\n"
            "\n"
            "luma diagnostic\n"
            "   Inspect the Python environment, dependencies, CUDA availability,\n"
            "   and the configuration-loading status.\n"
            "\n"
            "CONFIGURATION NOTES\n"
            "-------------------\n"
            "The pipeline behavior is controlled through a JSON configuration file.\n"
            "This file defines, among other things:\n"
            "- model path,\n"
            "- training folder,\n"
            "- evaluation mode,\n"
            "- preprocessing parameters,\n"
            "- training hyperparameters.\n"
            "\n"
            "LEGACY COMPATIBILITY\n"
            "--------------------\n"
            "The 'run' command is intentionally kept as the legacy full-workflow entry\n"
            "point, so that the project can still be executed in the historical way,\n"
            "while more specific subcommands progressively expose the internal stages\n"
            "of the pipeline in a cleaner CLI structure.\n"
            "\n"
            "PRACTICAL ADVICE\n"
            "----------------\n"
            "If possible, run the deep-learning stages on a machine with an NVIDIA GPU\n"
            "and CUDA support. The pipeline can still work without CUDA, but training\n"
            "and inference are generally much more practical on GPU.\n"
        )
    
    @cli.command("info")
    def info_cmd():
        """
        Show an extended English description of the LUMA pipeline.
        """
        build_info_text()

    
    ####################################################################################################################
    # Command: GUI
    ####################################################################################################################
    @cli.command("gui")
    def gui_cmd():
        """
        Launch the Tkinter GUI for the LUMA pipeline.
        """
        start_gui()