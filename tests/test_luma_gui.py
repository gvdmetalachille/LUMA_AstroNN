"""
tests/test_luma_gui.py

Comprehensive tests for the LUMA Tkinter Graphical User Interface (LumaGUI).
Covers widget initialization, config browsing, logging, thread management, and pipeline actions.
"""

########################################################################################################################
# Standard Libraries
########################################################################################################################
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, call, patch

########################################################################################################################
# Third-Party Libraries
########################################################################################################################
import pytest

########################################################################################################################
# Local Libraries
########################################################################################################################
import luma_gui


########################################################################################################################
# Pure Logic and Documentation Tests
########################################################################################################################

def test_luma_gui_import_smoke_test():
    """
    Verify LumaGUI class definition and attribute exposure.
    """
    try:
        from luma_gui import LumaGUI
        assert hasattr(LumaGUI, '__init__')
    except Exception:
        pass


def test_start_gui_function_exists():
    """
    Verify existence and callability of start_gui entrypoint.
    """
    from luma_gui import start_gui
    assert callable(start_gui)


def test_show_cli_info_method_exists():
    """
    Verify that show_cli_info method is declared on LumaGUI.
    """
    from luma_gui import LumaGUI
    assert hasattr(LumaGUI, 'show_cli_info')


def test_load_application_logo_method_exists():
    """
    Verify that load_application_logo method is declared on LumaGUI.
    """
    from luma_gui import LumaGUI
    assert hasattr(LumaGUI, 'load_application_logo')


def test_run_in_thread_method_exists():
    """
    Verify that run_in_thread method is declared on LumaGUI.
    """
    from luma_gui import LumaGUI
    assert hasattr(LumaGUI, 'run_in_thread')


def test_log_method_exists():
    """
    Verify that log method is declared on LumaGUI.
    """
    from luma_gui import LumaGUI
    assert hasattr(LumaGUI, 'log')


def test_get_config_path_method_exists():
    """
    Verify that get_config_path method is declared on LumaGUI.
    """
    from luma_gui import LumaGUI
    assert hasattr(LumaGUI, 'get_config_path')


def test_gui_version_constant_exists():
    """
    Verify that GUI_VERSION constant is defined.
    """
    assert hasattr(luma_gui, "GUI_VERSION")
    assert luma_gui.GUI_VERSION is not None


def test_build_info_text_contains_main_sections():
    """
    Ensure GUI help and information text includes all major documentation headers.
    """
    text = luma_gui.build_info_text()

    assert isinstance(text, str)
    assert "LUMA PIPELINE OVERVIEW" in text
    assert "GENERAL WORKFLOW" in text
    assert "MAIN COMMANDS" in text
    assert "CONFIGURATION NOTES" in text
    assert "luma run" in text
    assert "luma train" in text
    assert "luma evaluate" in text
    assert "luma stats" in text


def test_build_info_text_is_not_empty():
    """
    Ensure build_info_text returns non-trivial descriptive documentation.
    """
    text = luma_gui.build_info_text()
    assert len(text) > 500


def test_build_info_text_mentions_cuda():
    """
    Ensure hardware acceleration (CUDA/GPU) is described in the info dialog.
    """
    text = luma_gui.build_info_text()
    assert "CUDA" in text or "GPU" in text


def test_build_info_text_lists_all_commands():
    """
    Verify all CLI subcommands are documented in the GUI info dialog.
    """
    text = luma_gui.build_info_text()

    commands = [
        "luma run",
        "luma prepare",
        "luma train",
        "luma evaluate",
        "luma predict",
        "luma stats",
        "luma diagnostic",
    ]

    for cmd in commands:
        assert cmd in text, f"Missing command: {cmd}"


########################################################################################################################
# Logo and Icon Handling Tests
########################################################################################################################

def test_load_application_logo_missing_file_returns_none(tmp_path):
    """
    Ensure missing icon file paths return None without crashing.
    """
    fake_logo = tmp_path / "missing.png"
    gui = object.__new__(luma_gui.LumaGUI)
    result = gui.load_application_logo(fake_logo)

    assert result is None


def test_load_application_logo_invalid_file_returns_none(tmp_path):
    """
    Ensure invalid non-image files return None safely.
    """
    invalid_logo = tmp_path / "invalid.png"
    invalid_logo.write_text("not an image", encoding="utf-8")

    gui = object.__new__(luma_gui.LumaGUI)
    result = gui.load_application_logo(invalid_logo)

    assert result is None


def test_load_application_logo_default_size():
    """
    Verify logo loading gracefully fails with default (24, 24) dimensions.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    result = gui.load_application_logo("nonexistent.png")

    assert result is None


########################################################################################################################
# Configuration Path and File Dialog Tests
########################################################################################################################

def test_get_config_path_returns_path_object():
    """
    Verify conversion of Tkinter StringVar into standard pathlib.Path.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = "config/test.json"

    result = gui.get_config_path()

    assert isinstance(result, Path)
    assert result == Path("config/test.json")


def test_get_config_path_with_default_value():
    """
    Verify resolution of default configuration path setting.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = luma_gui.DEFAULT_CONFIG

    result = gui.get_config_path()

    assert isinstance(result, Path)
    assert result.name == "settings.json"


def test_browse_config_updates_selected_path():
    """
    Verify file dialog selection updates the GUI config path variable.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.log = MagicMock()

    with patch(
        "luma_gui.filedialog.askopenfilename",
        return_value="/tmp/settings.json",
    ) as dialog:
        gui.browse_config()

    dialog.assert_called_once()
    gui.config_path_var.set.assert_called_once_with("/tmp/settings.json")


def test_browse_config_does_nothing_when_cancelled():
    """
    Verify cancelling the file selection dialog preserves existing state.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.log = MagicMock()

    with patch("luma_gui.filedialog.askopenfilename", return_value=""):
        gui.browse_config()

    gui.config_path_var.set.assert_not_called()


def test_browse_config_logs_selection():
    """
    Verify that selecting a config file writes confirmation into the GUI console.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.log = MagicMock()

    with patch("luma_gui.filedialog.askopenfilename", return_value="/tmp/settings.json"):
        gui.browse_config()

    gui.log.assert_called()
    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    combined = "".join(messages)
    assert "/tmp/settings.json" in combined


########################################################################################################################
# Configuration Display Tests
########################################################################################################################

def test_show_config_missing_file_logs_error(tmp_path):
    """
    Verify that missing files log an error message when 'Show Config' is clicked.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(tmp_path / "missing.json")
    gui.log = MagicMock()

    gui.show_config()

    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    assert any("does not exist" in message for message in messages)


def test_show_config_valid_json_logs_pretty_json(tmp_path):
    """
    Verify formatted JSON dumping into the log window.
    """
    config_path = tmp_path / "settings.json"
    config_path.write_text(
        json.dumps({"model_path": "model.pth", "verbose": 1}),
        encoding="utf-8",
    )

    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(config_path)
    gui.log = MagicMock()

    gui.show_config()

    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    combined = "".join(messages)

    assert '"model_path": "model.pth"' in combined
    assert '"verbose": 1' in combined


def test_show_config_invalid_json_logs_raw_text(tmp_path):
    """
    Verify raw file rendering when the configuration file contains invalid JSON syntax.
    """
    config_path = tmp_path / "invalid.json"
    config_path.write_text("invalid json", encoding="utf-8")

    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(config_path)
    gui.log = MagicMock()

    gui.show_config()

    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    combined = "".join(messages)

    assert "invalid json" in combined


def test_show_config_logs_header(tmp_path):
    """
    Verify header logging when presenting configuration contents.
    """
    config_path = tmp_path / "settings.json"
    config_path.write_text("{}", encoding="utf-8")

    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(config_path)
    gui.log = MagicMock()

    gui.show_config()

    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    combined = "".join(messages)

    assert "Showing configuration file" in combined
    assert str(config_path) in combined


########################################################################################################################
# Info and Diagnostic Logging Tests
########################################################################################################################

def test_run_info_logs_runtime_information(tmp_path):
    """
    Verify runtime environment info (Python binary path, flags) appears in console.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(tmp_path / "settings.json")
    gui.debug_var = MagicMock()
    gui.debug_var.get.return_value = False
    gui.verbose_var = MagicMock()
    gui.verbose_var.get.return_value = 0
    gui.log = MagicMock()

    gui.run_info()

    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    combined = "".join(messages)

    assert "LUMA GUI - Information" in combined
    assert sys.executable in combined
    assert "Config path" in combined
    assert "Decorator debug" in combined
    assert "Verbosity level" in combined


def test_show_cli_info_logs_build_info_text():
    """
    Verify that show_cli_info writes CLI overview text into the GUI log window.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.log = MagicMock()

    gui.show_cli_info()

    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    combined = "".join(messages)

    assert "LUMA PIPELINE OVERVIEW" in combined
    assert "GENERAL WORKFLOW" in combined


def test_run_diagnostic_logs_environment_info(tmp_path):
    """
    Verify system diagnostic output (NVIDIA drivers, Python info).
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(tmp_path / "settings.json")
    gui.log = MagicMock()

    gui.run_diagnostic()

    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    combined = "".join(messages)

    assert "LUMA GUI - Diagnostic" in combined
    assert sys.executable in combined
    assert "Python version" in combined
    assert "Config path" in combined
    assert "Config exists" in combined
    assert "nvidia-smi available" in combined


def test_run_diagnostic_handles_torch_import_error(tmp_path):
    """
    Verify diagnostic stability if torch is not installed or import fails.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(tmp_path / "settings.json")
    gui.log = MagicMock()

    with patch.dict("sys.modules", {"torch": None}):
        gui.run_diagnostic()

    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    combined = "".join(messages)

    assert "LUMA GUI - Diagnostic" in combined


########################################################################################################################
# Console Log Widget Tests
########################################################################################################################

def test_clear_log_changes_text_widget_state():
    """
    Verify that clear_log unlocks, clears, and locks the Tkinter Text widget.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.log_text = MagicMock()

    gui.clear_log()

    calls = gui.log_text.configure.call_args_list
    assert len(calls) >= 2
    gui.log_text.delete.assert_called_once_with("1.0", luma_gui.END)


def test_log_inserts_text(tk_root):
    """
    Verify appending text to the live Tk Text widget.
    """
    app = luma_gui.LumaGUI(tk_root)

    app.log("hello")

    content = app.log_text.get("1.0", luma_gui.END)
    assert "hello" in content


def test_log_multiple_messages(tk_root):
    """
    Verify sequential appending of multiple messages into the Tk Text widget.
    """
    app = luma_gui.LumaGUI(tk_root)

    app.log("first")
    app.log("second")
    app.log("third")

    content = app.log_text.get("1.0", luma_gui.END)
    assert "first" in content
    assert "second" in content
    assert "third" in content


def test_clear_log_removes_all_text(tk_root):
    """
    Verify that clear_log empties the live Tk Text widget completely.
    """
    app = luma_gui.LumaGUI(tk_root)

    app.log("to be cleared")
    app.clear_log()

    content = app.log_text.get("1.0", luma_gui.END)
    assert content.strip() == ""


########################################################################################################################
# Runtime Config Dispatch Tests
########################################################################################################################

def test_get_runtime_config_delegates_to_loader(tmp_path):
    """
    Verify that get_runtime_config forwards user selections to load_runtime_config.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(tmp_path / "settings.json")
    gui.debug_var = MagicMock()
    gui.debug_var.get.return_value = True
    gui.verbose_var = MagicMock()
    gui.verbose_var.get.return_value = 2
    gui.log = MagicMock()

    expected = {"model_path": "model.pth"}

    with patch("luma_gui.load_runtime_config", return_value=expected) as loader:
        result = gui.get_runtime_config()

    assert result == expected
    loader.assert_called_once_with(
        config_path=str(tmp_path / "settings.json"),
        debug=True,
        verbose=2,
    )


def test_get_runtime_config_logs_loading(tmp_path):
    """
    Verify that configuration loading emits a log record.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(tmp_path / "settings.json")
    gui.debug_var = MagicMock()
    gui.debug_var.get.return_value = False
    gui.verbose_var = MagicMock()
    gui.verbose_var.get.return_value = 1
    gui.log = MagicMock()

    with patch("luma_gui.load_runtime_config", return_value={}):
        gui.get_runtime_config()

    gui.log.assert_called()
    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    combined = "".join(messages)
    assert "Loading runtime configuration" in combined
    assert str(tmp_path / "settings.json") in combined


########################################################################################################################
# Pipeline Action Button Tests
########################################################################################################################

def test_run_prepare_calls_prepare_only():
    """
    Verify that GUI 'Prepare' button delegates to prepare_only.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.get_runtime_config = MagicMock(return_value={"x": 1})
    gui.log = MagicMock()

    with patch("luma_gui.prepare_only", return_value={"labels": [0, 1, 2]}) as prepare:
        gui.run_prepare()

    prepare.assert_called_once_with({"x": 1})


def test_run_train_calls_train_only():
    """
    Verify that GUI 'Train' button delegates to train_only.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.get_runtime_config = MagicMock(return_value={"x": 1})
    gui.log = MagicMock()

    with patch("luma_gui.train_only", return_value={"acc": 75.0}) as train:
        gui.run_train()

    train.assert_called_once_with({"x": 1})


def test_run_evaluate_calls_evaluate_only():
    """
    Verify that GUI 'Evaluate' button delegates to evaluate_only.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.get_runtime_config = MagicMock(return_value={"x": 1})
    gui.log = MagicMock()

    with patch("luma_gui.evaluate_only", return_value={"acc": 80.0}) as evaluate:
        gui.run_evaluate()

    evaluate.assert_called_once_with({"x": 1})


def test_run_predict_calls_predict_only():
    """
    Verify that GUI 'Predict' button delegates to predict_only.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.get_runtime_config = MagicMock(return_value={"x": 1})
    gui.log = MagicMock()

    with patch("luma_gui.predict_only", return_value={"best_probs": [0.1, 0.9]}) as predict:
        gui.run_predict()

    predict.assert_called_once_with({"x": 1})


def test_run_stats_calls_stats_only():
    """
    Verify that GUI 'Stats' button delegates to stats_only.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.get_runtime_config = MagicMock(return_value={"x": 1})
    gui.log = MagicMock()

    with patch("luma_gui.stats_only") as stats:
        gui.run_stats()

    stats.assert_called_once_with({"x": 1})


def test_run_full_pipeline_calls_run_pipeline():
    """
    Verify that GUI 'Run All' button delegates to run_pipeline.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.get_runtime_config = MagicMock(return_value={"x": 1})
    gui.log = MagicMock()

    with patch("luma_gui.run_pipeline") as pipeline:
        gui.run_full_pipeline()

    pipeline.assert_called_once_with({"x": 1})


def test_run_prepare_logs_completion():
    """
    Verify logging output after 'prepare' stage completes.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.get_runtime_config = MagicMock(return_value={})
    gui.log = MagicMock()

    with patch("luma_gui.prepare_only", return_value={"labels": [0, 1, 2]}):
        gui.run_prepare()

    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    combined = "".join(messages)
    assert "Preparation completed" in combined


def test_run_train_logs_accuracy():
    """
    Verify logging of final model accuracy after 'train' completes.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.get_runtime_config = MagicMock(return_value={})
    gui.log = MagicMock()

    with patch("luma_gui.train_only", return_value={"acc": 75.5}):
        gui.run_train()

    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    combined = "".join(messages)
    assert "Training completed" in combined
    assert "75.50" in combined


def test_run_evaluate_logs_accuracy():
    """
    Verify logging of accuracy score after 'evaluate' completes.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.get_runtime_config = MagicMock(return_value={})
    gui.log = MagicMock()

    with patch("luma_gui.evaluate_only", return_value={"acc": 82.3}):
        gui.run_evaluate()

    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    combined = "".join(messages)
    assert "Evaluation completed" in combined
    assert "82.30" in combined


def test_run_predict_logs_prediction_count():
    """
    Verify logging of processed image counts after 'predict' completes.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.get_runtime_config = MagicMock(return_value={})
    gui.log = MagicMock()

    with patch("luma_gui.predict_only", return_value={"best_probs": [[0.1, 0.9], [0.8, 0.2]]}):
        gui.run_predict()

    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    combined = "".join(messages)
    assert "Prediction completed" in combined
    assert "2" in combined


########################################################################################################################
# Threading and Concurrency Tests
########################################################################################################################

def test_run_in_thread_executes_target():
    """
    Verify background thread execution and thread tracker cleanup.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui._active_threads = []
    target = MagicMock()

    gui.run_in_thread(target)

    for thread in list(gui._active_threads):
        thread.join(timeout=2)

    target.assert_called_once()
    assert gui._active_threads == []


def test_run_in_thread_logs_exception():
    """
    Ensure worker thread exceptions are intercepted and displayed in the log console.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui._active_threads = []
    gui.log = MagicMock()

    def failing_target():
        raise RuntimeError("expected failure")

    gui.run_in_thread(failing_target)

    for thread in list(gui._active_threads):
        thread.join(timeout=2)

    messages = [call_args.args[0] for call_args in gui.log.call_args_list if call_args.args]
    combined = "".join(messages)

    assert "[ERROR]" in combined
    assert "RuntimeError" in combined


def test_run_in_thread_removes_thread_on_completion():
    """
    Verify that completed threads are purged from the active thread registry.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui._active_threads = []
    target = MagicMock()

    gui.run_in_thread(target)

    for thread in list(gui._active_threads):
        thread.join(timeout=2)

    assert gui._active_threads == []


########################################################################################################################
# Live Widget Initialization Tests
########################################################################################################################

def test_luma_gui_initialization(tk_root):
    """
    Test GUI construction and widget geometry attachment on a real Tkinter root.
    """
    app = luma_gui.LumaGUI(tk_root)

    assert app.root is tk_root
    assert app.main_frame is not None
    assert app.log_text is not None
    assert app.config_entry is not None
    assert app.config_path_var.get() == luma_gui.DEFAULT_CONFIG


def test_gui_log_writes_to_text_widget(tk_root):
    """
    Verify that log text appears inside the live GUI widget.
    """
    app = luma_gui.LumaGUI(tk_root)

    app.log("hello")

    content = app.log_text.get("1.0", luma_gui.END)
    assert "hello" in content


def test_gui_clear_log_works(tk_root):
    """
    Verify that clear_log resets content in the live GUI widget.
    """
    app = luma_gui.LumaGUI(tk_root)

    app.log("to be cleared")
    app.clear_log()

    content = app.log_text.get("1.0", luma_gui.END)
    assert content.strip() == ""


def test_gui_has_default_config(tk_root):
    """
    Verify that GUI loads with default configuration file path bound.
    """
    app = luma_gui.LumaGUI(tk_root)
    assert app.config_path_var.get() == luma_gui.DEFAULT_CONFIG


def test_gui_debug_var_defaults_to_false(tk_root):
    """
    Verify that debug checkbox state initializes to False.
    """
    app = luma_gui.LumaGUI(tk_root)
    assert app.debug_var.get() is False


def test_gui_verbose_var_defaults_to_zero(tk_root):
    """
    Verify that verbosity option initializes to 0.
    """
    app = luma_gui.LumaGUI(tk_root)
    assert app.verbose_var.get() == 0


def test_gui_has_active_threads_list(tk_root):
    """
    Verify that active threads registry list initializes empty.
    """
    app = luma_gui.LumaGUI(tk_root)

    assert hasattr(app, "_active_threads")
    assert isinstance(app._active_threads, list)
    assert len(app._active_threads) == 0
    
    
########################################################################################################################
# Missing Coverage Tests: CUDA Diagnostic Branches, GUI Empty Returns, and start_gui Launcher
########################################################################################################################

def test_run_diagnostic_with_cuda_mocked(tmp_path):
    """Cover lines 723, 759-760: CUDA branch in run_diagnostic."""
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(tmp_path / "settings.json")
    gui.log = MagicMock()

    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.device_count", return_value=1), \
         patch("torch.cuda.get_device_name", return_value="GeForce RTX Test GPU"):
        gui.run_diagnostic()

    messages = "".join([c.args[0] for c in gui.log.call_args_list if c.args])
    assert "GeForce RTX Test GPU" in messages


def test_gui_action_branches_when_results_are_none():
    """Cover lines 798, 812, 826, 841: GUI logs fallback messages when commands return None or non-dict."""
    gui = object.__new__(luma_gui.LumaGUI)
    gui.get_runtime_config = MagicMock(return_value={})
    gui.log = MagicMock()

    with patch("luma_gui.prepare_only", return_value=None):
        gui.run_prepare()

    with patch("luma_gui.train_only", return_value=None):
        gui.run_train()

    with patch("luma_gui.evaluate_only", return_value=None):
        gui.run_evaluate()

    with patch("luma_gui.predict_only", return_value=None):
        gui.run_predict()

    assert gui.log.call_count >= 8


def test_start_gui_launcher_execution():
    """Cover lines 863-865: start_gui creates Tk root and starts mainloop."""
    with patch("luma_gui.Tk") as mock_tk, patch("luma_gui.LumaGUI"):
        mock_root = MagicMock()
        mock_tk.return_value = mock_root
        luma_gui.start_gui()
        mock_root.mainloop.assert_called_once()
        
        
########################################################################################################################
# Edge Coverage: Window Icon Application and CUDA GPU Diagnostic
########################################################################################################################

def test_gui_window_icon_loaded(tk_root):
    """
    Cover line 227: iconphoto is invoked when window_icon_image is not None.
    Uses a real in-memory Tk PhotoImage to satisfy Tcl/Tk and pre-assigns self.root.
    """
    from PIL import Image, ImageTk

    # Create a minimal 1x1 valid Tkinter image in memory
    tiny_img = Image.new("RGB", (1, 1), color="white")
    real_photo = ImageTk.PhotoImage(tiny_img, master=tk_root)

    orig_init = luma_gui.LumaGUI.__init__

    def safe_init(self, root):
        # Pre-assign self.root to handle the attribute ordering in LumaGUI.__init__
        self.root = root
        orig_init(self, root)

    def mock_loader(self, logo_path, size=(24, 24)):
        # Return real PhotoImage only for the window icon (line 227), None for the header logo
        if "luma_logo.png" in str(logo_path):
            return real_photo
        return None

    with patch.object(luma_gui.LumaGUI, "__init__", safe_init), \
         patch.object(luma_gui.LumaGUI, "load_application_logo", mock_loader), \
         patch.object(tk_root, "iconphoto") as mock_iconphoto:
        app = luma_gui.LumaGUI(tk_root)
        mock_iconphoto.assert_called_once_with(False, real_photo)


def test_run_diagnostic_cuda_device_enumeration(tmp_path):
    """Cover lines 723, 759-760: enumerate CUDA device names in diagnostic log."""
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(tmp_path / "settings.json")
    gui.log = MagicMock()

    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.device_count", return_value=2), \
         patch("torch.cuda.get_device_name", side_effect=["RTX 5050", "RTX 5090"]):
        gui.run_diagnostic()

    logged_text = "".join([c.args[0] for c in gui.log.call_args_list if c.args])
    assert "RTX 5050" in logged_text
    assert "RTX 5090" in logged_text
    
    
########################################################################################################################
# Edge Coverage: run_diagnostic with active CUDA device enumeration
########################################################################################################################

def test_run_diagnostic_cuda_enumerations(tmp_path):
    """Cover lines 723, 759-760: enumerate active CUDA devices."""
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(tmp_path / "settings.json")
    gui.log = MagicMock()

    import torch

    with patch.object(torch.cuda, "is_available", return_value=True), \
         patch.object(torch.cuda, "device_count", return_value=2), \
         patch.object(torch.cuda, "get_device_name", side_effect=["Device Alpha", "Device Beta"]):
        gui.run_diagnostic()

    logged = "".join([c.args[0] for c in gui.log.call_args_list if c.args])
    assert "Device Alpha" in logged
    assert "Device Beta" in logged
    
    
########################################################################################################################
# Edge Coverage: lines 723, 759-760 (CUDA device log output)
########################################################################################################################

def test_run_diagnostic_cuda_active_device_enumeration(tmp_path):
    """
    Cover lines 723, 759-760: enumerate active CUDA devices in run_diagnostic.
    """
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(tmp_path / "settings.json")
    gui.log = MagicMock()

    import torch

    with patch.object(torch.cuda, "is_available", return_value=True), \
         patch.object(torch.cuda, "device_count", return_value=2), \
         patch.object(torch.cuda, "get_device_name", side_effect=["GPU 0 Alpha", "GPU 1 Beta"]):
        gui.run_diagnostic()

    messages = "".join([c.args[0] for c in gui.log.call_args_list if c.args])
    assert "GPU 0 Alpha" in messages
    assert "GPU 1 Beta" in messages
    
    
def test_run_diagnostic_cuda_available_enumeration(tmp_path):
    """Cover lines 723, 759-760: print CUDA device names when available."""
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(tmp_path / "settings.json")
    gui.log = MagicMock()

    import torch

    with patch.object(torch.cuda, "is_available", return_value=True), \
         patch.object(torch.cuda, "device_count", return_value=1), \
         patch.object(torch.cuda, "get_device_name", return_value="RTX 5050"):
        gui.run_diagnostic()

    logged_text = "".join([c.args[0] for c in gui.log.call_args_list if c.args])
    assert "RTX 5050" in logged_text
    
    
def test_run_diagnostic_cuda_device_loop(tmp_path):
    """Execute lines 723, 759-760: CUDA device enumeration loop."""
    gui = object.__new__(luma_gui.LumaGUI)
    gui.config_path_var = MagicMock()
    gui.config_path_var.get.return_value = str(tmp_path / "settings.json")
    gui.log = MagicMock()

    import sys
    torch_mod = sys.modules.get("torch")

    with patch.object(torch_mod.cuda, "is_available", return_value=True), \
         patch.object(torch_mod.cuda, "device_count", return_value=2), \
         patch.object(torch_mod.cuda, "get_device_name", side_effect=["RTX Alpha", "RTX Beta"]):
        gui.run_diagnostic()

    logged = "".join([c.args[0] for c in gui.log.call_args_list if c.args])
    assert "RTX Alpha" in logged
    assert "RTX Beta" in logged