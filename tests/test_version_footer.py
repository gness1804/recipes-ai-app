"""The version shown in the app footer must match the package version.

bump2version updates both (see .bumpversion.cfg); these tests catch a hand
edit that misses one. app.py is read as text because importing it runs the
Streamlit page.
"""

import configparser
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent


def _app_version() -> str:
    match = re.search(r'^APP_VERSION = "([^"]+)"$', (ROOT / "app.py").read_text(), re.M)
    assert match, "APP_VERSION constant not found in app.py"
    return match.group(1)


def _pyproject_version() -> str:
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["project"]["version"]


def test_footer_version_matches_pyproject():
    assert _app_version() == _pyproject_version()


def test_bumpversion_tracks_app_py():
    config = configparser.ConfigParser()
    config.read(ROOT / ".bumpversion.cfg")
    assert config["bumpversion"]["current_version"] == _pyproject_version()
    assert config.has_section("bumpversion:file:app.py")
    assert config["bumpversion:file:app.py"]["search"] == 'APP_VERSION = "{current_version}"'


def test_footer_renders_app_version():
    assert 'v{APP_VERSION}</span>' in (ROOT / "app.py").read_text()
