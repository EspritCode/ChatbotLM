"""Persist API keys between ChatbotLM sessions.

Keys are stored in a small JSON file in the user's config directory so that
they only have to be entered once:

* Windows: ``%APPDATA%\\ChatWithPDF\\config.json``
* Linux / macOS: ``$XDG_CONFIG_HOME/ChatWithPDF/config.json``
  (``~/.config/ChatWithPDF/config.json`` by default)

Set ``CHATWITHPDF_CONFIG`` to use another path.  The file contains plain text
keys and is meant for a local, single-user installation.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Dict

_APP_DIR = "ChatWithPDF"
_FILE_NAME = "config.json"


def config_path() -> Path:
    """Return the path of the local configuration file."""
    override = os.environ.get("CHATWITHPDF_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()

    if os.name == "nt":
        base = os.environ.get("APPDATA", "").strip()
        root = Path(base) if base else Path.home() / "AppData" / "Roaming"
    else:
        base = os.environ.get("XDG_CONFIG_HOME", "").strip()
        root = Path(base) if base else Path.home() / ".config"
    return root / _APP_DIR / _FILE_NAME


def load_config() -> Dict[str, Dict[str, str]]:
    """Read the config file, returning an empty dict if it is missing/broken."""
    try:
        data = json.loads(config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_config(config: Dict[str, Dict[str, str]]) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".config-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp_name, path)
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
    try:  # Best effort on Windows, effective on POSIX.
        os.chmod(path, 0o600)
    except OSError:
        pass


def get_key(section: str, name: str) -> str:
    """Return a saved key, or ``""`` when it has not been saved."""
    block = load_config().get(section) or {}
    value = block.get(name, "") if isinstance(block, dict) else ""
    return value.strip() if isinstance(value, str) else ""


def set_key(section: str, name: str, value: str) -> None:
    """Save (or remove, when empty) a key without touching other entries."""
    value = (value or "").strip()
    config = load_config()
    block = config.get(section)
    if not isinstance(block, dict):
        block = {}

    if value:
        if block.get(name) == value:
            return
        block[name] = value
    else:
        if not block.get(name):
            return
        block.pop(name, None)

    if block:
        config[section] = block
    else:
        config.pop(section, None)
    _write_config(config)
