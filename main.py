"""
main.py

Main CLI entry point for the LUMA package.
This file stays intentionally small and only starts the CLI
application defined in the dedicated cli package.

Version: 1.0.0 beta.5
Date: 06/07/2026
State: cli-entrypoint
"""

########################################################################################################################
# CLI Library
########################################################################################################################
# Here we import the root CLI application.
from cli.cli_app import cli

########################################################################################################################
# Main
########################################################################################################################
# Everything below is executed only when the file is run directly as a
# script. This is the standard Python pattern for a main executable
# module.
if __name__ == "__main__":
    cli()