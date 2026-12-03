"""
tests/test_cli.py

Unit and regression tests for the LUMA Click CLI application interface.
Validates help menus, diagnostic checks, subcommands, and graceful error handling.
"""

########################################################################################################################
# Standard Libraries
########################################################################################################################
from pathlib import Path
from unittest.mock import MagicMock, patch

########################################################################################################################
# Third-Party Libraries
########################################################################################################################
import pytest
from click.testing import CliRunner

########################################################################################################################
# Local Libraries
########################################################################################################################
from cli.cli_app import cli


########################################################################################################################
# Root and Informational Command Tests
########################################################################################################################

def test_cli_help_is_available():
    """
    Display the root command help message and ensure exit code 0.

    Verifies that Click successfully compiles and presents the CLI entrypoint.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])

    assert result.exit_code == 0
    assert "Usage:" in result.output


def test_cli_info_runs_without_crashing():
    """
    Execute the 'info' command and verify clean termination.

    Ensures that basic environment inspection or informational printing
    completes without unexpected exceptions.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ["info"])

    assert result.exit_code == 0


def test_cli_info_command():
    """
    Verify exit code robustness for the 'info' command.

    Accepts standard exit codes (0 for success or 2 for Click parameter parsing).
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['info'])

    # Command should exist (exit code 0 or 2 for missing args)
    assert result.exit_code in [0, 2]


def test_cli_diagnostic_runs_without_crashing():
    """
    Execute the 'diagnostic' command and verify diagnostic metadata output.

    Confirms that Python executable details and interpreter version are reported.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ["diagnostic"])

    assert result.exit_code == 0
    assert "Python executable" in result.output
    assert "Python version" in result.output


def test_cli_diagnostic_command():
    """
    Verify that 'luma diagnostic' executes successfully and outputs environment info.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['diagnostic'])

    assert result.exit_code == 0
    assert 'Python' in result.output or 'diagnostic' in result.output.lower()


########################################################################################################################
# Subcommand Existence Tests (--help)
########################################################################################################################

def test_cli_run_command_exists():
    """
    Verify that 'luma run --help' renders the help screen without crashing.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['run', '--help'])

    assert result.exit_code == 0
    assert 'run' in result.output.lower() or 'pipeline' in result.output.lower()


def test_cli_prepare_command_exists():
    """
    Verify that the 'prepare' subcommand is registered and responds to --help.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['prepare', '--help'])

    assert result.exit_code == 0


def test_cli_train_command_exists():
    """
    Verify that the 'train' subcommand is registered and responds to --help.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['train', '--help'])

    assert result.exit_code == 0


def test_cli_evaluate_command_exists():
    """
    Verify that the 'evaluate' subcommand is registered and responds to --help.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['evaluate', '--help'])

    assert result.exit_code == 0


def test_cli_predict_command_exists():
    """
    Verify that the 'predict' subcommand is registered and responds to --help.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['predict', '--help'])

    assert result.exit_code == 0


def test_cli_stats_command_exists():
    """
    Verify that the 'stats' subcommand is registered and responds to --help.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['stats', '--help'])

    assert result.exit_code == 0


def test_cli_gui_command():
    """
    Verify that the 'gui' subcommand is registered and responds to --help.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['gui', '--help'])

    assert result.exit_code == 0


def test_cli_config_command():
    """
    Verify that the 'config' subcommand is registered and responds to --help.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['config', '--help'])

    assert result.exit_code == 0


########################################################################################################################
# Error Handling: Missing Configuration Files
########################################################################################################################

def test_cli_run_with_nonexistent_config():
    """
    Verify that 'luma run' fails gracefully when provided a missing config path.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['run', '--config', 'nonexistent.json'])

    # Should fail gracefully, not crash
    assert result.exit_code != 0 or 'not found' in result.output.lower()


def test_cli_prepare_with_nonexistent_config():
    """
    Verify that 'luma prepare' handles a non-existent configuration file properly.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['prepare', '--config', 'nonexistent.json'])

    assert result.exit_code != 0 or 'not found' in result.output.lower()


def test_cli_train_with_nonexistent_config():
    """
    Verify that 'luma train' handles a non-existent configuration file properly.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['train', '--config', 'nonexistent.json'])

    assert result.exit_code != 0 or 'not found' in result.output.lower()


def test_cli_evaluate_with_nonexistent_config():
    """
    Verify that 'luma evaluate' handles a non-existent configuration file properly.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['evaluate', '--config', 'nonexistent.json'])

    assert result.exit_code != 0 or 'not found' in result.output.lower()


def test_cli_predict_with_nonexistent_config():
    """
    Verify that 'luma predict' handles a non-existent configuration file properly.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['predict', '--config', 'nonexistent.json'])

    assert result.exit_code != 0 or 'not found' in result.output.lower()


def test_cli_stats_with_nonexistent_config():
    """
    Verify that 'luma stats' handles a non-existent configuration file properly.
    """
    runner = CliRunner()
    result = runner.invoke(cli, ['stats', '--config', 'nonexistent.json'])

    assert result.exit_code != 0 or 'not found' in result.output.lower()