"""
cli_common.py

Shared CLI helpers for the LUMA command-line interface.

Version: 1.0.0 beta.5
Date: 06/07/2026
State: working
"""

########################################################################################################################
# Standard Libraries
########################################################################################################################
import json
from pathlib import Path

########################################################################################################################
# Version Library
########################################################################################################################
from version import Version

########################################################################################################################
# Pipeline Libraries
########################################################################################################################
from luma_pipeline import load_runtime_config

########################################################################################################################
# Script constants
########################################################################################################################
# These values are shared by the CLI command modules.
SCRIPT_VERSION = Version((1, 0, 0, "b", 5))
DEFAULT_CONFIG = Path("settings.json")

########################################################################################################################
# Function: Print informational message
########################################################################################################################
def info(message, verbose=0, level=1):
    """
    Print an informational message only when the verbosity level is high enough.

    Parameters
    ----------
    message : str
        Message to print.
    verbose : int, optional
        Current CLI verbosity level.
    level : int, optional
        Minimum verbosity required to print the message.

    Returns
    -------
    None
        The function prints conditionally and does not return anything.
    """
    if verbose >= level:
        print(message)

########################################################################################################################
# Function: Build effective CLI config
########################################################################################################################
def get_cfg(ctx, config_path):
    """
    Build the effective runtime configuration used by CLI commands.

    This helper centralizes the interaction between:
    - CLI flags stored inside the click context,
    - configuration loading from disk,
    - default resolution,
    - runtime debug / verbosity overrides.

    Parameters
    ----------
    ctx : click.Context
        Active click context storing global CLI options.
    config_path : pathlib.Path
        Path to the JSON configuration file.

    Returns
    -------
    dict
        Fully normalized runtime configuration dictionary.
    """
    return load_runtime_config(
        config_path=str(config_path),
        debug=ctx.obj["debug"],
        verbose=ctx.obj["verbose"],
    )

########################################################################################################################
# Function: Dump configuration
########################################################################################################################
def dump_cfg(cfg):
    """
    Serialize a runtime configuration dictionary as formatted JSON text.

    Parameters
    ----------
    cfg : dict
        Runtime configuration dictionary.

    Returns
    -------
    str
        JSON-formatted string representation of the configuration.
    """
    return json.dumps(cfg, indent=2, default=str)