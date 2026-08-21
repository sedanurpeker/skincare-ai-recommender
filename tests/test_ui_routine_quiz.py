import pandas as pd

from skincare.domain import UserProfile
from skincare.ui.routine.quiz import _options, validate_and_build_profile


class FakeColmap:
    skin_type = "Skin_Type"
    skin_tone = "Skin_Tone"
    climate = "Climate"
    diet = "Diet"


def test_valid_selection_builds_profile():
    raw = {"skin_type": "Oily", "skin_tone": "Fair", "climate": "Humid", "diet": "Vegan"}
    profile = validate_and_build_profile(raw, FakeColmap())
    assert isinstance(profile, UserProfile)
    assert profile.skin_type == "Oily"
    assert profile.skin_tone == "Fair"
    assert profile.climate == "Humid"
    assert profile.diet == "Vegan"


def test_optional_fields_stay_at_defaults():
    raw = {"skin_type": "Dry", "skin_tone": "Medium", "climate": "Cold", "diet": "Balanced"}
    profile = validate_and_build_profile(raw, FakeColmap())
    assert profile.age is None
    assert profile.budget is None
    assert profile.concerns == []
    assert profile.allergies == []
    assert profile.preferred_routine is None


def test_missing_column_field_is_skipped_not_errored():
    """A column absent from the dataset (colmap attribute None) means the
    caller never puts a key for it in `raw` - validate_and_build_profile
    must tolerate a partial dict rather than raising."""
    raw = {"skin_type": "Oily", "skin_tone": "Fair", "climate": None, "diet": "Vegan"}
    profile = validate_and_build_profile(raw, FakeColmap())
    assert profile is not None
    assert profile.climate == ""  # not provided -> falls back to empty, not a crash


def test_all_fields_missing_returns_none():
    raw = {"skin_type": None, "skin_tone": None, "climate": None, "diet": None}
    profile = validate_and_build_profile(raw, FakeColmap())
    assert profile is None


def test_profile_equality_for_identical_answers():
    """Underpins the report-caching rule: two profiles built from the same
    answers must compare equal."""
    raw = {"skin_type": "Oily", "skin_tone": "Fair", "climate": "Humid", "diet": "Vegan"}
    p1 = validate_and_build_profile(raw, FakeColmap())
    p2 = validate_and_build_profile(dict(raw), FakeColmap())
    assert p1 == p2


def test_options_missing_column_returns_empty_list():
    users = pd.DataFrame({"Skin_Type": ["Oily", "Dry"]})
    assert _options(users, None) == []
    assert _options(users, "Nonexistent_Column") == []


def test_options_returns_sorted_unique_dataset_values():
    users = pd.DataFrame({"Skin_Type": ["Oily", "Dry", "Oily", None, "Combination"]})
    assert _options(users, "Skin_Type") == ["Combination", "Dry", "Oily"]
