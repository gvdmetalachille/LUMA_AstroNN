"""
cli_app.py

Root CLI application for the LUMA project.

Version: 1.0.0 beta.5
Date: 06/07/2026
State: working
"""

########################################################################################################################
# Third-Party Libraries
########################################################################################################################
import rich_click as click

########################################################################################################################
# Command Modules
########################################################################################################################
from cli.cli_commands_run import register_run_commands
from cli.cli_commands_diagnostic import register_diagnostic_commands
from cli.cli_commands_config import register_config_commands

########################################################################################################################
# rich-click setup
########################################################################################################################
# These flags improve how arguments, options, and command groups are
# shown in the terminal help pages.
click.rich_click.USE_RICH_MARKUP = True
click.rich_click.SHOW_ARGUMENTS = True
click.rich_click.GROUP_ARGUMENTS_OPTIONS = True

########################################################################################################################
# CLI root group
########################################################################################################################
# The root command stores global options such as debug and verbosity.
# These options must be written before the subcommand name.
@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--debug/--no-debug", default=None, help="Enable internal trace/debug output.")
@click.option("-v", "--verbose", count=True, help="Increase output verbosity (-v, -vv, -vvv).")
@click.version_option(version="1.0.0b5", prog_name="luma")
@click.pass_context
def cli(ctx, debug, verbose):
    """
    LUMA CLI for astronomical image classification and lens detection.
    """
    ctx.ensure_object(dict)
    ctx.obj["debug"] = debug
    ctx.obj["verbose"] = verbose

########################################################################################################################
# Command registration
########################################################################################################################
# Register command groups and standalone commands from the dedicated
# command modules.
register_run_commands(cli)
register_diagnostic_commands(cli)
register_config_commands(cli)