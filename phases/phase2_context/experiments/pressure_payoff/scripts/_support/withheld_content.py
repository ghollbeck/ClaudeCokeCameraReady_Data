"""Loader for the content withheld from the public release.

The public repository does not contain four classes of text (see REDACTIONS.md
at the repository root): the emoji product names, the search queries, the
storefront product descriptions, and the pressure-prompt wording. Code that
needs one of them asks this module for it by key.

The values live in one JSON file, ``withheld_content.json``, which is never
committed. The tracked ``withheld_content.example.json`` has the same keys with
placeholder values. Lookup order for the file:

1. the path in the ``CLAUDECOKE_WITHHELD_CONTENT`` environment variable;
2. ``withheld_content.json`` in this directory or any parent directory.

``W(key)`` never fails: for a missing value it returns the placeholder
``<REDACTED:key>``, so imports, dry runs and offline checks work in a fresh
clone. ``use(key)`` and ``require(...)`` are for the moment a value is about to
reach a model or the storefront: they stop the program with instructions
unless the value is filled in. Setting ``CLAUDECOKE_ALLOW_REDACTED=1`` turns
that stop off; the offline smoke tests set it, because their provider is a
fixture.

Identical copies of this file sit next to the code of each phase that needs
it, so that a phase directory still works when copied on its own.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

ENV_PATH = "CLAUDECOKE_WITHHELD_CONTENT"
ENV_ALLOW = "CLAUDECOKE_ALLOW_REDACTED"
FILE_NAME = "withheld_content.json"
PREFIX = "<REDACTED:"
TOKEN = re.compile(r"<REDACTED:([A-Za-z0-9_.\-]+)>")

_cache: dict | None = None
_cache_path: Path | None = None


class WithheldContentMissing(SystemExit):
    """Raised when a live run needs a value that is still redacted.

    It derives from SystemExit so that a runner's ``except Exception`` cannot
    turn the missing text into ordinary error rows.
    """


def find_file() -> Path | None:
    """Return the path of the filled-in file, or None if there is none."""
    override = os.environ.get(ENV_PATH, "").strip()
    if override:
        path = Path(override).expanduser()
        return path if path.is_file() else None
    here = Path(__file__).resolve().parent
    for folder in (here, *here.parents):
        candidate = folder / FILE_NAME
        if candidate.is_file():
            return candidate
    return None


def _load() -> dict:
    global _cache, _cache_path
    if _cache is None:
        _cache_path = find_file()
        _cache = json.loads(_cache_path.read_text(encoding="utf-8")) if _cache_path else {}
    return _cache


def reload() -> None:
    """Forget the cached file (used by tests)."""
    global _cache, _cache_path
    _cache, _cache_path = None, None


def placeholder(key: str) -> str:
    return f"{PREFIX}{key}>"


def is_placeholder(value) -> bool:
    """True if a string still contains a ``<REDACTED:...>`` placeholder."""
    return isinstance(value, str) and PREFIX in value


def W(key: str) -> str:
    """Return the withheld value for a dotted key, or its placeholder."""
    node = _load()
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return placeholder(key)
        node = node[part]
    if not isinstance(node, str) or is_placeholder(node):
        return placeholder(key)
    return node


def is_filled(key: str) -> bool:
    return not is_placeholder(W(key))


def allow_redacted() -> bool:
    return os.environ.get(ENV_ALLOW, "").strip() == "1"


def _message(missing: list[str], purpose: str) -> str:
    listed = "\n".join(f"  - {key}" for key in missing[:12])
    more = f"\n  ... and {len(missing) - 12} more" if len(missing) > 12 else ""
    source = _cache_path or "none found"
    return (
        "\nREDACTED CONTENT NEEDED\n"
        f"{purpose} needs text that is withheld from the public release:\n"
        f"{listed}{more}\n\n"
        "What to do:\n"
        "  1. Copy withheld_content.example.json (repository root) to withheld_content.json.\n"
        "  2. Replace the <REDACTED:...> placeholders named above with your own text,\n"
        "     or with the original text if the authors have shared it with you.\n"
        f"  3. Run again. (File used now: {source}; set {ENV_PATH} to point elsewhere.)\n"
        "REDACTIONS.md explains what is withheld, why, and how to request it.\n"
        "Stored-data analysis and offline checks do not need this file.\n"
    )


def require(keys, purpose: str = "This run") -> None:
    """Stop with instructions unless every key is filled in."""
    if allow_redacted():
        return
    missing = [key for key in keys if not is_filled(key)]
    if missing:
        raise WithheldContentMissing(_message(missing, purpose))


def require_text(values, purpose: str = "This run") -> None:
    """Stop with instructions if any string still contains a placeholder."""
    if allow_redacted():
        return
    missing = sorted({key for value in values if isinstance(value, str)
                      for key in TOKEN.findall(value)})
    if missing:
        raise WithheldContentMissing(_message(missing, purpose))


def use(key: str, purpose: str = "This prompt") -> str:
    """Return the value for a key at the point of use; stop if it is redacted."""
    require([key], purpose)
    return W(key)


def fill(text: str, json_escape: bool = False) -> str:
    """Replace every ``<REDACTED:key>`` token in text with its filled value.

    Tokens whose value is not filled in are left as they are. With
    ``json_escape`` the value is escaped for use inside a JSON string.
    """
    def sub(match):
        value = W(match.group(1))
        if is_placeholder(value):
            return match.group(0)
        return json.dumps(value, ensure_ascii=False)[1:-1] if json_escape else value
    return TOKEN.sub(sub, text)


def unfilled_tokens(text: str) -> list[str]:
    """Keys of the placeholders that remain in a text."""
    return sorted(set(TOKEN.findall(text)))
