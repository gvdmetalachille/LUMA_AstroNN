"""
luma_gui.py

Tkinter-based graphical interface for the LUMA pipeline.

This module provides a simple but structured desktop GUI that exposes
the main LUMA operations through buttons and a textual log area.

The GUI is designed to coexist with the command-line interface:
- the CLI remains the primary automation interface;
- the GUI provides a visual control panel for local interactive use.

Main features:
- configuration file selection,
- decorator debug toggle,
- verbosity selection,
- pipeline actions (run / prepare / train / evaluate / predict / stats),
- utility actions (info / diagnostic / show config / clear log).

Version: 1.0.0 beta.1
Date: 07/07/2026
State: experimental
"""

########################################################################################################################
# Standard Libraries
########################################################################################################################
# Standard Python libraries used by the GUI module.
import json
import shutil
import sys
import threading
import traceback
from pathlib import Path
from PIL import Image, ImageTk

########################################################################################################################
# Tkinter Libraries
########################################################################################################################
# Tkinter is used to build the desktop graphical interface.
from tkinter import (
    Tk,
    Text,
    END,
    DISABLED,
    NORMAL,
    StringVar,
    BooleanVar,
    IntVar,
    filedialog,
)
from tkinter import ttk

########################################################################################################################
# Local Project Libraries
########################################################################################################################
# Import the project version helper.
from version import Version


# Import the reusable pipeline helpers.
# These functions are assumed to exist in your current modular pipeline.
from luma_pipeline import (
    load_runtime_config,
    run_pipeline,
    prepare_only,
    train_only,
    evaluate_only,
    predict_only,
    stats_only,
)

########################################################################################################################
# Constants
########################################################################################################################
# GUI version and default configuration path.
GUI_VERSION = Version((1, 0, 0, "b", 1))
DEFAULT_CONFIG = "settings.json"

########################################################################################################################
# Function: Build Info Text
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


########################################################################################################################
# Class: LumaGUI
########################################################################################################################
class LumaGUI:
    """
    Tkinter-based graphical interface for the LUMA pipeline.

    This class creates and manages the main application window.

    The interface is divided into logical sections:
    - configuration controls,
    - runtime options,
    - pipeline actions,
    - utility actions,
    - log output.

    The GUI does not replace the CLI. Instead, it acts as an additional
    front-end that calls the same underlying helper functions.
    """

    def __init__(self, root: Tk):
        """
        Initialize the GUI, configure the root window, and build all widgets.

        Parameters
        ----------
        root : Tk
            The main Tkinter root window.
        """
        ################################################################################################################
        # GUI Assets
        ################################################################################################################
        # Keep a persistent reference to the application logo in order to
        # prevent Tkinter from garbage-collecting the image object.
        self.application_logo_image = self.load_application_logo(
            "assets/logo.png",
            size=(125, 125),
        )
        self.window_icon_image = self.load_application_logo(
            Path(__file__).resolve().parent / "assets" / "luma_logo.png",
            size=(32, 32),
        )
        ################################################################################################################
        # Window Icon
        ################################################################################################################
        # Apply the LUMA logo as the main window icon when the image asset
        # is available.
        if self.window_icon_image is not None:
            self.root.iconphoto(False, self.window_icon_image)
        ############################################################################################################
        # Root Window Setup
        ############################################################################################################
        # Save the root reference and configure basic window properties.
        self.root = root
        self.root.title(f"LUMA GUI - {GUI_VERSION}")
        self.root.geometry("1100x760")
        self.root.minsize(900, 620)

        ############################################################################################################
        # Runtime State Variables
        ############################################################################################################
        # Tkinter variables are used so that widgets stay synchronized with internal state.
        self.config_path_var = StringVar(value=DEFAULT_CONFIG)
        self.debug_var = BooleanVar(value=False)
        self.verbose_var = IntVar(value=0)

        ############################################################################################################
        # Root Grid Configuration
        ############################################################################################################
        # Make the main content expand properly when the window is resized.
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)

        ############################################################################################################
        # Main Container
        ############################################################################################################
        # Create the outer container frame with padding.
        self.main_frame = ttk.Frame(self.root, padding=12)
        self.main_frame.grid(row=0, column=0, sticky="nsew")

        # Configure the main frame layout.
        self.main_frame.columnconfigure(0, weight=1)
        self.main_frame.rowconfigure(4, weight=1)

        ############################################################################################################
        # Build UI Sections
        ############################################################################################################
        # Create all sections of the interface in a readable, modular way.
        self._build_header_section()
        self._build_config_section()
        self._build_pipeline_section()
        self._build_utility_section()
        self._build_log_section()

        ############################################################################################################
        # Initial Log Messages
        ############################################################################################################
        self.log("=" * 100 + "\n")
        self.log(f"LUMA GUI started - {GUI_VERSION}\n")
        self.log("The graphical interface is ready.\n")
        self.log("Select a configuration file and launch an action.\n")
        self.log("=" * 100 + "\n")

        self._active_threads = []

    ########################################################################################################################
    # Method: load_application_logo
    ########################################################################################################################
    def load_application_logo(self, logo_path, size=(24, 24)):
        """
        Load and resize the application logo for use inside the GUI.

        Parameters
        ----------
        logo_path : str or Path
            Path to the logo image file.
        size : tuple of int, optional
            Target size in pixels as (width, height).

        Returns
        -------
        ImageTk.PhotoImage or None
            Tk-compatible image object if the file exists and is loaded correctly;
            otherwise None.
        """
        logo_path = Path(logo_path)

        if not logo_path.exists():
            return None

        try:
            image = Image.open(logo_path)
            image = image.resize(size)
            return ImageTk.PhotoImage(image)
        except Exception:
            return None

    ####################################################################################################################
    # UI Builders
    ####################################################################################################################

    def _build_header_section(self):
        """
        Build the top header section.

        This section contains the title, a short description of the GUI,
        and a small LUMA logo aligned to the right side of the Application
        panel when the image asset is available.
        """
        header_frame = ttk.LabelFrame(self.main_frame, text="Application", padding=10)
        header_frame.grid(row=0, column=0, sticky="we", pady=(0, 10))

        ####################################################################################################################
        # Grid Configuration
        ####################################################################################################################
        # Expand the text column while keeping the logo column compact and
        # right-aligned.
        header_frame.columnconfigure(0, weight=1)
        header_frame.columnconfigure(1, weight=0)

        ####################################################################################################################
        # Header Title
        ####################################################################################################################
        title_label = ttk.Label(
            header_frame,
            text="LUMA - Graphical Control Panel",
            font=("TkDefaultFont", 12, "bold"),
        )
        title_label.grid(row=0, column=0, sticky="w")

        ####################################################################################################################
        # Header Subtitle
        ####################################################################################################################
        subtitle_label = ttk.Label(
            header_frame,
            text=(
                "Desktop interface for launching the LUMA workflow and utility commands "
                "without replacing the command-line interface."
            ),
        )
        subtitle_label.grid(row=1, column=0, sticky="w", pady=(4, 0))

        ####################################################################################################################
        # Application Logo
        ####################################################################################################################
        # Display a small LUMA logo on the right side of the Application
        # section only if the image asset has been loaded successfully.
        if self.application_logo_image is not None:
            logo_label = ttk.Label(
                header_frame,
                image=self.application_logo_image,
            )
            logo_label.grid(row=0, column=1, rowspan=2, sticky="e", padx=(12, 0))

    def _build_config_section(self):
        """
        Build the configuration section.

        This section allows the user to:
        - choose the JSON configuration file,
        - enable or disable debug mode,
        - select a verbosity level.
        """
        config_frame = ttk.LabelFrame(self.main_frame, text="Configuration", padding=10)
        config_frame.grid(row=1, column=0, sticky="we", pady=(0, 10))

        config_frame.columnconfigure(1, weight=1)

        ############################################################################################################
        # Config Path Row
        ############################################################################################################
        ttk.Label(config_frame, text="Configuration file:").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=4
        )

        self.config_entry = ttk.Entry(
            config_frame,
            textvariable=self.config_path_var,
            width=60,
        )
        self.config_entry.grid(row=0, column=1, sticky="we", pady=4)

        browse_button = ttk.Button(
            config_frame,
            text="Browse...",
            command=self.browse_config,
        )
        browse_button.grid(row=0, column=2, sticky="we", padx=(8, 0), pady=4)

        ############################################################################################################
        # Debug and Verbosity Row
        ############################################################################################################
        debug_check = ttk.Checkbutton(
            config_frame,
            text="Enable decorator debug",
            variable=self.debug_var,
        )
        debug_check.grid(row=1, column=0, sticky="w", pady=4)

        ttk.Label(config_frame, text="Verbosity:").grid(
            row=1, column=1, sticky="e", padx=(0, 6), pady=4
        )

        self.verbose_spin = ttk.Spinbox(
            config_frame,
            from_=0,
            to=5,
            textvariable=self.verbose_var,
            width=5,
        )
        self.verbose_spin.grid(row=1, column=2, sticky="w", pady=4)

    def _build_pipeline_section(self):
        """
        Build the pipeline command section.

        This section contains buttons that launch the main workflow stages.
        """
        pipeline_frame = ttk.LabelFrame(self.main_frame, text="Pipeline Commands", padding=10)
        pipeline_frame.grid(row=2, column=0, sticky="we", pady=(0, 10))

        for col in range(3):
            pipeline_frame.columnconfigure(col, weight=1)

        ############################################################################################################
        # First Row
        ############################################################################################################
        ttk.Button(
            pipeline_frame,
            text="Run Full Pipeline",
            command=lambda: self.run_in_thread(self.run_full_pipeline),
        ).grid(row=0, column=0, sticky="we", padx=4, pady=4)

        ttk.Button(
            pipeline_frame,
            text="Prepare Only",
            command=lambda: self.run_in_thread(self.run_prepare),
        ).grid(row=0, column=1, sticky="we", padx=4, pady=4)

        ttk.Button(
            pipeline_frame,
            text="Train Only",
            command=lambda: self.run_in_thread(self.run_train),
        ).grid(row=0, column=2, sticky="we", padx=4, pady=4)

        ############################################################################################################
        # Second Row
        ############################################################################################################
        ttk.Button(
            pipeline_frame,
            text="Evaluate Only",
            command=lambda: self.run_in_thread(self.run_evaluate),
        ).grid(row=1, column=0, sticky="we", padx=4, pady=4)

        ttk.Button(
            pipeline_frame,
            text="Predict Only",
            command=lambda: self.run_in_thread(self.run_predict),
        ).grid(row=1, column=1, sticky="we", padx=4, pady=4)

        ttk.Button(
            pipeline_frame,
            text="Stats Only",
            command=lambda: self.run_in_thread(self.run_stats),
        ).grid(row=1, column=2, sticky="we", padx=4, pady=4)

    def _build_utility_section(self):
        """
        Build the utility command section.

        This section contains auxiliary buttons for:
        - showing project info,
        - running diagnostics,
        - showing the current configuration content,
        - clearing the log area.
        """
        utility_frame = ttk.LabelFrame(self.main_frame, text="Utility Commands", padding=10)
        utility_frame.grid(row=3, column=0, sticky="we", pady=(0, 10))

        for col in range(5):
            utility_frame.columnconfigure(col, weight=1)

        ttk.Button(
            utility_frame,
            text="CLI/GUI Info",
            command=self.run_info,
        ).grid(row=0, column=0, sticky="we", padx=4, pady=4)

        ttk.Button(
            utility_frame,
            text="Diagnostic",
            command=lambda: self.run_in_thread(self.run_diagnostic),
        ).grid(row=0, column=1, sticky="we", padx=4, pady=4)

        ttk.Button(
            utility_frame,
            text="Show Config",
            command=self.show_config,
        ).grid(row=0, column=2, sticky="we", padx=4, pady=4)

        ttk.Button(
            utility_frame,
            text="LUMA Info",
            command=self.show_cli_info,
        ).grid(row=0, column=3, sticky="we", padx=4, pady=4)

        ttk.Button(
            utility_frame,
            text="Clear Log",
            command=self.clear_log,
        ).grid(row=0, column=4, sticky="we", padx=4, pady=4)

    def _build_log_section(self):
        """
        Build the log display section.

        This section contains a read-only text area with a vertical scrollbar.
        It is used to display information, progress messages, warnings, and errors.
        """
        log_frame = ttk.LabelFrame(self.main_frame, text="Execution Log", padding=10)
        log_frame.grid(row=4, column=0, sticky="nsew")

        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)

        self.log_text = Text(
            log_frame,
            wrap="word",
            height=20,
        )
        self.log_text.grid(row=0, column=0, sticky="nsew")

        log_scrollbar = ttk.Scrollbar(
            log_frame,
            orient="vertical",
            command=self.log_text.yview,
        )
        log_scrollbar.grid(row=0, column=1, sticky="ns")

        self.log_text.configure(yscrollcommand=log_scrollbar.set)
        self.log_text.configure(state=DISABLED)

    ####################################################################################################################
    # Generic Helpers
    ####################################################################################################################

    def log(self, message: str):
        """
        Append a message to the log area.

        Parameters
        ----------
        message : str
            The text to append to the GUI log output.
        """
        self.log_text.configure(state=NORMAL)
        self.log_text.insert(END, message)
        self.log_text.see(END)
        self.log_text.configure(state=DISABLED)

    def clear_log(self):
        """
        Clear the log area completely.
        """
        self.log_text.configure(state=NORMAL)
        self.log_text.delete("1.0", END)
        self.log_text.configure(state=DISABLED)

    def browse_config(self):
        """
        Open a file dialog to let the user select a configuration JSON file.

        If a file is selected, update the configuration path field and log the choice.
        """
        filename = filedialog.askopenfilename(
            title="Select configuration file",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )

        if filename:
            self.config_path_var.set(filename)
            self.log(f"[INFO] Configuration file selected: {filename}\n")

    def get_config_path(self) -> Path:
        """
        Return the current configuration path as a Path object.

        Returns
        -------
        Path
            The configuration file path currently shown in the GUI.
        """
        return Path(self.config_path_var.get())

    def get_runtime_config(self):
        """
        Build and return the runtime configuration used by the pipeline helpers.

        This method reads:
        - the selected configuration file,
        - the debug flag,
        - the verbosity level.

        Returns
        -------
        object
            The runtime configuration object returned by load_runtime_config().
        """
        config_path = self.get_config_path()

        self.log(
            f"[INFO] Loading runtime configuration from: {config_path} "
            f"(debug={self.debug_var.get()}, verbose={self.verbose_var.get()})\n"
        )

        cfg = load_runtime_config(
            config_path=str(config_path),
            debug=self.debug_var.get(),
            verbose=self.verbose_var.get(),
        )
        return cfg
    

    def run_in_thread(self, target):
        """
        Execute a target callable in a background thread.

        This avoids freezing the GUI while long-running pipeline operations execute.

        Parameters
        ----------
        target : callable
            The function to execute asynchronously.
        """
        def wrapper():
            try:
                target()
            except Exception:
                self.log("\n[ERROR] An exception occurred during execution:\n")
                self.log(traceback.format_exc())
                self.log("\n")
            finally:
                # Remove from active threads list when done
                self._active_threads.remove(thread)

        thread = threading.Thread(target=wrapper, daemon=False)
        self._active_threads.append(thread)
        thread.start()

    ####################################################################################################################
    # Utility Actions
    ####################################################################################################################

    def run_info(self):
        """
        Display general information about the GUI and the currently selected runtime settings.
        """
        self.log("=" * 100 + "\n")
        self.log("LUMA GUI - Information\n")
        self.log(f"GUI version        : {GUI_VERSION}\n")
        self.log(f"Python executable  : {sys.executable}\n")
        self.log(f"Python version     : {sys.version.split()[0]}\n")
        self.log(f"Config path        : {self.get_config_path()}\n")
        self.log(f"Config exists      : {self.get_config_path().exists()}\n")
        self.log(f"Decorator debug    : {self.debug_var.get()}\n")
        self.log(f"Verbosity level    : {self.verbose_var.get()}\n")
        self.log(
            "Available GUI actions: run, prepare, train, evaluate, predict, stats, info, diagnostic, show config.\n"
        )
        self.log("=" * 100 + "\n")

    def run_diagnostic(self):
        """
        Run a simple environment diagnostic and write the results to the log area.

        The diagnostic includes:
        - Python executable and version,
        - selected configuration path,
        - config file existence,
        - presence of nvidia-smi,
        - torch CUDA availability (if torch is importable).
        """
        config_path = self.get_config_path()

        self.log("=" * 100 + "\n")
        self.log("LUMA GUI - Diagnostic\n")
        self.log(f"Python executable           : {sys.executable}\n")
        self.log(f"Python version              : {sys.version.split()[0]}\n")
        self.log(f"Config path                 : {config_path}\n")
        self.log(f"Config exists               : {config_path.exists()}\n")
        self.log(f"nvidia-smi available        : {shutil.which('nvidia-smi') is not None}\n")

        try:
            import torch

            self.log(f"torch.cuda.is_available()   : {torch.cuda.is_available()}\n")
            self.log(f"CUDA device count           : {torch.cuda.device_count()}\n")

            if torch.cuda.is_available():
                for device_idx in range(torch.cuda.device_count()):
                    self.log(
                        f"CUDA device {device_idx}              : {torch.cuda.get_device_name(device_idx)}\n"
                    )
            else:
                self.log(
                    "[INFO] CUDA is not available in the current environment.\n"
                )

        except Exception as e:
            self.log(f"[FAIL] Torch CUDA diagnostic failed: {e}\n")

        self.log("=" * 100 + "\n")

    def show_config(self):
        """
        Read and display the selected configuration file inside the log area.

        The JSON is pretty-printed when possible.
        """
        config_path = self.get_config_path()

        self.log("=" * 100 + "\n")
        self.log(f"Showing configuration file: {config_path}\n")

        if not config_path.exists():
            self.log("[ERROR] The selected configuration file does not exist.\n")
            self.log("=" * 100 + "\n")
            return

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                raw_text = f.read()

            try:
                parsed = json.loads(raw_text)
                pretty_text = json.dumps(parsed, indent=4, ensure_ascii=False)
                self.log(pretty_text + "\n")
            except json.JSONDecodeError:
                self.log(raw_text + "\n")

        except Exception as e:
            self.log(f"[ERROR] Failed to read configuration file: {e}\n")

        self.log("=" * 100 + "\n")


    def show_cli_info(self):
        """
        Show the same informational text exposed by the CLI `info` command.
        """
        self.log("=" * 100 + "\n")
        self.log(build_info_text())
        self.log("\n" + "=" * 100 + "\n")

    ####################################################################################################################
    # Pipeline Actions
    ####################################################################################################################

    def run_full_pipeline(self):
        """
        Run the full LUMA pipeline using the current runtime configuration.
        """
        cfg = self.get_runtime_config()
        self.log("[INFO] Starting full pipeline execution...\n")
        run_pipeline(cfg)
        self.log("[INFO] Full pipeline execution completed.\n")

    def run_prepare(self):
        """
        Run only the preparation phase of the LUMA workflow.
        """
        cfg = self.get_runtime_config()
        self.log("[INFO] Starting dataset preparation...\n")

        result = prepare_only(cfg)

        if isinstance(result, dict) and "labels" in result:
            self.log(f"[INFO] Preparation completed. Number of labels: {len(result['labels'])}\n")
        else:
            self.log("[INFO] Preparation completed.\n")

    def run_train(self):
        """
        Run only the training phase of the LUMA workflow.
        """
        cfg = self.get_runtime_config()
        self.log("[INFO] Starting training...\n")

        result = train_only(cfg)

        if isinstance(result, dict) and "acc" in result and result["acc"] is not None:
            self.log(f"[INFO] Training completed. Accuracy: {result['acc']:.2f}%\n")
        else:
            self.log("[INFO] Training completed.\n")

    def run_evaluate(self):
        """
        Run only the evaluation phase of the LUMA workflow.
        """
        cfg = self.get_runtime_config()
        self.log("[INFO] Starting evaluation...\n")

        result = evaluate_only(cfg)

        if isinstance(result, dict) and "acc" in result and result["acc"] is not None:
            self.log(f"[INFO] Evaluation completed. Accuracy: {result['acc']:.2f}%\n")
        else:
            self.log("[INFO] Evaluation completed.\n")

    def run_predict(self):
        """
        Run only the prediction phase of the LUMA workflow.
        """
        cfg = self.get_runtime_config()
        self.log("[INFO] Starting prediction...\n")

        result = predict_only(cfg)

        if isinstance(result, dict):
            probs = result.get("best_probs", [])
            self.log(f"[INFO] Prediction completed. Number of predictions: {len(probs)}\n")
        else:
            self.log("[INFO] Prediction completed.\n")

    def run_stats(self):
        """
        Run only the statistical analysis phase of the LUMA workflow.
        """
        cfg = self.get_runtime_config()
        self.log("[INFO] Starting statistical analysis...\n")
        stats_only(cfg)
        self.log("[INFO] Statistical analysis completed.\n")


########################################################################################################################
# Function: start_gui
########################################################################################################################
def start_gui():
    """
    Create and start the Tkinter GUI.

    This is the main launcher function used by the CLI command `luma gui`
    or by direct execution of this module.
    """
    root = Tk()
    app = LumaGUI(root)  # noqa: F841
    root.mainloop()


########################################################################################################################
# Main
########################################################################################################################
if __name__ == "__main__":
    start_gui()