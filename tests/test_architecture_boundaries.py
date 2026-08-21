"""
Architecture boundary checks (see docs/adr/0003-streamlit-independence.md).

These are plain pytest tests (not a separate linter) so they run as part of
the normal `pytest tests/ -v` flow and in CI without extra tooling.
"""

from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "skincare"
FORBIDDEN_IMPORTS = ("import streamlit", "from streamlit")
BOUNDARY_PACKAGES = ("domain", "services")


def _python_files(package_name: str) -> list[Path]:
    package_dir = SRC / package_name
    return sorted(package_dir.rglob("*.py"))


def test_domain_and_services_have_no_streamlit_imports():
    offenders = []
    for package_name in BOUNDARY_PACKAGES:
        for path in _python_files(package_name):
            text = path.read_text(encoding="utf-8")
            for needle in FORBIDDEN_IMPORTS:
                if needle in text:
                    offenders.append(f"{path.relative_to(SRC)}: contains '{needle}'")

    assert not offenders, (
        "domain/ and services/ must stay framework-independent "
        f"(see docs/adr/0003-streamlit-independence.md). Violations:\n"
        + "\n".join(offenders)
    )


def test_boundary_packages_exist_and_are_non_empty():
    for package_name in BOUNDARY_PACKAGES:
        files = _python_files(package_name)
        assert files, f"expected {package_name}/ to contain modules"
