from pathlib import Path

import pandas as pd

from skincare.i18n import (
    DEFAULT_LOCALE,
    SUPPORTED_LOCALES,
    column_label,
    load_translations,
    routine_strings,
    sort_values,
    value_label,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_load_translations_default_locale_has_expected_keys():
    data = load_translations()
    assert "concerns" in data
    assert "labels" in data


def test_load_translations_all_supported_locales_load():
    for locale in SUPPORTED_LOCALES:
        data = load_translations(locale)
        assert data["concerns"]["Acne_Severity"]


def test_load_translations_unsupported_locale_falls_back_to_default():
    fallback = load_translations("unsupported-locale")
    default = load_translations(DEFAULT_LOCALE)
    assert fallback == default


def test_load_translations_tr_and_en_have_matching_keys():
    tr = load_translations("tr")
    en = load_translations("en")
    assert set(tr["concerns"].keys()) == set(en["concerns"].keys())
    assert set(tr["labels"].keys()) == set(en["labels"].keys())


def test_routine_strings_default_locale():
    strings = routine_strings()
    assert strings["welcome_title"]
    assert strings["disclaimer"]


def test_routine_strings_tr_and_en_have_matching_keys():
    tr = routine_strings("tr")
    en = routine_strings("en")
    assert set(tr.keys()) == set(en.keys())


def test_routine_strings_contains_all_required_categories():
    strings = routine_strings("tr")
    required_keys = {
        "welcome_title", "welcome_subtitle",
        "quiz_step_1", "quiz_step_2", "quiz_step_3", "quiz_step_4",
        "submit_button", "loading_text", "empty_state", "error_state",
        "severity_level_lower", "severity_level_moderate", "severity_level_higher",
        "contribution_template", "why_this_shared_multi", "why_this_fallback",
        "performance_note_template", "disclaimer",
    }
    assert required_keys.issubset(strings.keys())


def test_every_profile_value_in_the_dataset_has_a_translation():
    users = pd.read_csv(DATA_DIR / "users.csv")
    for locale in SUPPORTED_LOCALES:
        table = load_translations(locale)["values"]
        for column in ("Skin_Type", "Skin_Tone", "Climate", "Diet", "Budget_Level"):
            assert set(users[column].dropna().unique()) <= set(table)


def test_value_and_column_labels():
    assert value_label("Oily") == "Yağlı"
    assert value_label("New_Value") == "New Value"
    assert column_label("Skin_Tone") == "Cilt tonu"
    assert column_label("Acne_Severity") == "Akne"


def test_sort_values_follows_table_order():
    assert sort_values(["Deep", "Fair", "Very_Fair"]) == ["Very_Fair", "Fair", "Deep"]
