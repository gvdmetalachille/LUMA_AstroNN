"""
Global pytest fixtures and shared testing utilities for LUMA test suite.
"""

########################################################################################################################
# Third-Party Libraries
########################################################################################################################
import pytest

########################################################################################################################
# Local Libraries
########################################################################################################################
import luma_gui


@pytest.fixture
def tk_root():
    """
    Provide a real Tkinter root instance for testing GUI widgets.

    Yields
    ------
    tkinter.Tk
        Hidden root Tkinter instance.

    Notes
    -----
    Skips the calling test automatically if a display environment
    is not available (e.g., in headless CI containers without Xvfb).
    """
    try:
        root = luma_gui.Tk()
    except Exception as exc:
        pytest.skip(f"Tkinter display unavailable: {exc}")

    root.withdraw()
    yield root
    root.destroy()