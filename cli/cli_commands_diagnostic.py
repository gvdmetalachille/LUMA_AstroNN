"""
commands_diagnostic.py

Diagnostic CLI commands for the LUMA project.

Version: 1.0.0 beta.5
Date: 06/07/2026
State: working
"""

########################################################################################################################
# Standard Libraries
########################################################################################################################
import json
import shutil
import sys

########################################################################################################################
# Third-Party Libraries
########################################################################################################################
import rich_click as click

########################################################################################################################
# Common CLI Libraries
########################################################################################################################
from cli.cli_common import DEFAULT_CONFIG, SCRIPT_VERSION, dump_cfg, get_cfg

########################################################################################################################
# Function: Register diagnostic commands
########################################################################################################################
def register_diagnostic_commands(cli):
    """
    Register diagnostic commands on the root CLI application.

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
    # Command: Diagnostic
    ####################################################################################################################
    @cli.command("diagnostic")
    @click.option(
        "--config",
        "config_path",
        type=click.Path(path_type=None, exists=False, dir_okay=False),
        default=str(DEFAULT_CONFIG),
        show_default=True,
        help="Path to the configuration file.",
    )
    @click.pass_context
    def diagnostic_cmd(ctx, config_path):
        """
        Inspect environment, imports, CUDA support, and optional configuration.
        """
        print(f"LUMA diagnostic - {SCRIPT_VERSION}")
        print(f"Python executable : {sys.executable}")
        print(f"Python version    : {sys.version.split()[0]}")
        print(f"Config path       : {config_path}")
        print(f"Config exists     : {DEFAULT_CONFIG.__class__(config_path).exists()}")
        print(f"nvidia-smi        : {shutil.which('nvidia-smi') is not None}")

        # --------------------------------------------------------------------------------------------------
        # Try to import torch locally so that the diagnostic command remains
        # robust even if the runtime environment is only partially configured.
        # --------------------------------------------------------------------------------------------------
        try:
            import torch

            print(f"torch.cuda.is_available() : {torch.cuda.is_available()}")
            print(f"CUDA device count : {torch.cuda.device_count()}")

            if torch.cuda.is_available():
                for device_idx in range(torch.cuda.device_count()):
                    print(f"CUDA device {device_idx} : {torch.cuda.get_device_name(device_idx)}")
            else:
                print(
                    "\n[INFO] CUDA is not available in the current environment.\n"
                    "If possible, use a system with an NVIDIA GPU for the analysis,\n"
                    "because the LUMA deep-learning workflow is significantly more\n"
                    "convenient and typically much faster when CUDA acceleration is available."
                )
        except Exception as e:
            print(f"[FAIL] torch CUDA diagnostic: {e}")

        # --------------------------------------------------------------------------------------------------
        # Check the availability of the main runtime dependencies required by
        # the LUMA project and its CLI.
        # --------------------------------------------------------------------------------------------------
        for module_name in ["torch", "torchvision", "numpy", "matplotlib", "sklearn", "astropy", "rich_click"]:
            try:
                __import__(module_name)
                print(f"[OK] import {module_name}")
            except Exception as e:
                print(f"[FAIL] import {module_name}: {e}")

        # --------------------------------------------------------------------------------------------------
        # If a configuration file is available, also test whether the runtime
        # configuration can be loaded and normalized successfully.
        # --------------------------------------------------------------------------------------------------
        cfg_path = DEFAULT_CONFIG.__class__(config_path)
        if cfg_path.exists():
            try:
                cfg = get_cfg(ctx, cfg_path)
                print("[OK] configuration loaded")

                if ctx.obj["verbose"] >= 1:
                    print(dump_cfg(cfg))
            except Exception as e:
                print(f"[FAIL] configuration load: {e}")