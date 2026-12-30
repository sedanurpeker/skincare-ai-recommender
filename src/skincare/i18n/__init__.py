"""
i18n package: placeholder home for future localization.

Currently contains only static translation tables (`tr.json`, `en.json`)
keyed the same way domain objects expose keys (`feature_key`, `concern_key`,
etc. - see `domain/severity.py`), plus a `routine` section actively wired
into `skincare.ui.routine`. `load_translations`/`routine_strings` are
provided so future UI/PDF/API code has a single, tested access point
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


def routine_strings(locale: str = DEFAULT_LOCALE) -> dict:
    """The 'routine' section of the translation table for one locale -
    all Routine Builder UI copy in one place.

    A thin, dedicated accessor (rather than every ui/routine/*.py caller
    doing `load_translations(locale)["routine"]` itself) so the one call
    site is the natural place to swap in a real language selector later
    without touching every caller.
    """
    return load_translations(locale).get("routine", {})


def value_label(value: str, locale: str = DEFAULT_LOCALE) -> str:
    """Display text for a raw dataset value, e.g. 'Oily' -> 'Yağlı'."""
    return load_translations(locale)["values"].get(str(value), str(value).replace("_", " "))


def column_label(column: str, locale: str = DEFAULT_LOCALE) -> str:
    """Display text for a dataset column, e.g. 'Skin_Tone' -> 'Cilt tonu'."""
    table = load_translations(locale)
    return table["columns"].get(column) or table["concerns"].get(column, column.replace("_", " "))


def sort_values(options: list[str], locale: str = DEFAULT_LOCALE) -> list[str]:
    """Orders dataset values as listed in the translation table, unknown values last."""
    order = {value: i for i, value in enumerate(load_translations(locale)["values"])}
    return sorted(options, key=lambda option: (order.get(option, len(order)), option))
