from skincare.domain import UserProfile
from skincare.ui.routine.report import should_rebuild_report


def _profile(skin_type="Oily"):
    return UserProfile(skin_type=skin_type, skin_tone="Fair", climate="Humid", diet="Vegan")


def test_no_cached_report_always_rebuilds():
    assert should_rebuild_report(None, None, _profile()) is True


def test_identical_profile_does_not_rebuild():
    p1 = _profile()
    p2 = _profile()  # separate instance, equal by value
    assert p1 is not p2
    assert should_rebuild_report(p1, "some cached report", p2) is False


def test_different_profile_rebuilds():
    p1 = _profile(skin_type="Oily")
    p2 = _profile(skin_type="Dry")
    assert should_rebuild_report(p1, "some cached report", p2) is True


def test_uses_equality_not_identity():
    """Guards against a regression to hash-as-identity: two distinct
    objects that are equal must NOT be treated as different just because
    their id()s differ."""
    p1 = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")
    p2 = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")
    assert id(p1) != id(p2)
    assert p1 == p2
    assert should_rebuild_report(p1, "cached", p2) is False
