import shutil
import subprocess

import pytest

from filing_nlp.cli import main


def test_help_exits_zero_and_names_the_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "usage: filing-nlp" in capsys.readouterr().out


def test_no_command_is_wrong_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "usage: filing-nlp" in capsys.readouterr().err


def test_console_script_is_installed() -> None:
    script = shutil.which("filing-nlp")
    assert script is not None
    result = subprocess.run([script, "--help"], capture_output=True, text=True, check=False)
    assert result.returncode == 0
    assert "usage: filing-nlp" in result.stdout
