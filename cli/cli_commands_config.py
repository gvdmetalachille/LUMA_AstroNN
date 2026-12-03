"""
cli_commands_config.py

Configuration-related CLI commands for the LUMA project.

Version: 1.0.0 beta.5
Date: 06/07/2026
State: working
"""

########################################################################################################################
# Third-Party Libraries
########################################################################################################################
import rich_click as click

########################################################################################################################
# Common CLI Libraries
########################################################################################################################
from cli.cli_common import DEFAULT_CONFIG, dump_cfg, get_cfg

########################################################################################################################
# Function: Register configuration commands
########################################################################################################################
def register_config_commands(cli):
    """
    Register configuration helper commands on the root CLI application.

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
    # Config group
    ####################################################################################################################
    @cli.group("config")
    def config_group():
        """
        Configuration helpers.
        """
        pass

    ####################################################################################################################
    # Command: Config show
    ####################################################################################################################
    @config_group.command("show")
    @click.option(
        "--config",
        "config_path",
        type=click.Path(path_type=None, exists=True, dir_okay=False),
        default=str(DEFAULT_CONFIG),
        show_default=True,
        help="Path to the configuration file.",
    )
    @click.pass_context
    def config_show_cmd(ctx, config_path):
        """
        Show the resolved runtime configuration.
        """
        cfg = get_cfg(ctx, DEFAULT_CONFIG.__class__(config_path))
        print(dump_cfg(cfg))