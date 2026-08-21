from skincare.i18n import DEFAULT_LOCALE, SUPPORTED_LOCALES, load_translations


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
