import pandas as pd

from skincare.ui.routine.components import aggregate_performance_note, disclaimer_text, performance_note


def test_disclaimer_mentions_ai_and_not_diagnosis():
    text = disclaimer_text()
    assert "yapay zeka" in text.lower() or "ai" in text.lower()
    assert "teşhis" in text.lower()


def test_performance_note_never_says_confidence():
    report = pd.DataFrame([{"target": "Acne_Severity", "MAE": 1.23, "R2": 0.5}])
    note = performance_note(report, "Acne_Severity")
    assert note is not None
    assert "1.2" in note
    assert "confidence" not in note.lower()
    assert "güven" not in note.lower()  # Turkish for "confidence/trust"


def test_performance_note_missing_concern_returns_none():
    report = pd.DataFrame([{"target": "Acne_Severity", "MAE": 1.23, "R2": 0.5}])
    assert performance_note(report, "Dryness_Severity") is None


def test_performance_note_empty_report_returns_none():
    assert performance_note(pd.DataFrame(), "Acne_Severity") is None


def test_aggregate_performance_note_never_says_confidence():
    report = pd.DataFrame([
        {"target": "Acne_Severity", "MAE": 1.0, "R2": 0.5},
        {"target": "Dryness_Severity", "MAE": 2.0, "R2": 0.4},
    ])
    note = aggregate_performance_note(report)
    assert note is not None
    assert "1.5" in note  # mean of 1.0 and 2.0
    assert "confidence" not in note.lower()
    assert "güven" not in note.lower()


def test_aggregate_performance_note_empty_report_returns_none():
    assert aggregate_performance_note(pd.DataFrame()) is None
