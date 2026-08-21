"""
i18n package: placeholder home for future localization.

Currently contains only static translation tables (`tr.json`, `en.json`)
keyed the same way domain objects expose keys (`feature_key`, `concern_key`,
etc. - see `domain/severity.py`). No renderer uses these yet; `load_translations`
is provided so future UI/PDF/API code has a single, tested access point
instead of each caller re-implementing JSON loading.

See docs/adr/0001-domain-layer.md for why translation lives outside the
domain layer.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_I18N_DIR = Path(__file__).resolve().parent
SUPPORTED_LOCALES = ("tr", "en")
DEFAULT_LOCALE = "tr"


@lru_cache(maxsize=len(SUPPORTED_LOCALES))
def load_translations(locale: str = DEFAULT_LOCALE) -> dict:
    """Load the translation table for a locale.

    Falls back to `DEFAULT_LOCALE` for an unsupported locale rather than
    raising, since a missing translation should never break rendering.
    """
    if locale not in SUPPORTED_LOCALES:
        locale = DEFAULT_LOCALE
    path = _I18N_DIR / f"{locale}.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)
