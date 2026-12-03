"""
tests/test_luma_decorators.py

Unit tests for pipeline debugging, timing, and execution tracing decorators.
"""

########################################################################################################################
# Standard Libraries
########################################################################################################################
from unittest.mock import patch

########################################################################################################################
# Local Libraries
########################################################################################################################
from luma import luma_decorators as decorators


def test_set_decorator_debug_toggles_global_flag():
    """
    Verify state toggling of the global DEBUG_DECORATORS control variable.
    """
    decorators.set_decorator_debug(True)
    assert decorators.DEBUG_DECORATORS is True

    decorators.set_decorator_debug(False)
    assert decorators.DEBUG_DECORATORS is False


def test_helper_prints_only_when_debug_is_enabled():
    """
    Verify that helper debug messages print only when debug mode is enabled.
    """
    decorators.set_decorator_debug(False)
    with patch("builtins.print") as mocked_print:
        decorators.helper("hidden message")
        mocked_print.assert_not_called()

    decorators.set_decorator_debug(True)
    with patch("builtins.print") as mocked_print:
        decorators.helper("visible message")
        mocked_print.assert_called_once_with("visible message")

    decorators.set_decorator_debug(False)


def test_default_decorator_returns_original_result():
    """
    Confirm transparent return value and metadata preservation by default decorator.
    """
    @decorators.default
    def add(a, b):
        return a + b

    assert add(2, 3) == 5
    assert add.__name__ == "add"


def test_trace_decorator_uses_function_name_by_default():
    """
    Verify standard function tracing outputs function names upon invocation.
    """
    decorators.set_decorator_debug(True)

    @decorators.trace
    def sample_function():
        return "ok"

    with patch("builtins.print") as mocked_print:
        result = sample_function()

    assert result == "ok"
    mocked_print.assert_called_once_with("[TRACE] sample_function")
    decorators.set_decorator_debug(False)


def test_trace_decorator_uses_custom_label():
    """
    Verify that custom label overrides function names in trace outputs.
    """
    decorators.set_decorator_debug(True)

    @decorators.trace(label="Custom Step")
    def sample_function():
        return "ok"

    with patch("builtins.print") as mocked_print:
        result = sample_function()

    assert result == "ok"
    mocked_print.assert_called_once_with("[TRACE] Custom Step")
    decorators.set_decorator_debug(False)