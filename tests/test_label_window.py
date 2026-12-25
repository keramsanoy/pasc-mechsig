"""The outcome-label window of the symptom groups ends at the data cutoff at the latest."""
import pandas as pd

from pasc.cohort.combined import DATA_CUTOFF, label_window
from pasc.config.paths import REPO_ROOT


def test_label_window_ends_at_the_cutoff():
    cutoff = pd.Timestamp("2026-05-28")
    index = pd.Series(pd.to_datetime(["2021-01-01", "2024-12-04", "2024-12-05", "2025-12-01"]))
    start, end = label_window(index, 90, 540, cutoff)
    assert (start - index).dt.days.tolist() == [90] * 4
    assert end.tolist() == [pd.Timestamp("2022-06-25"), cutoff, cutoff, cutoff]
    assert (end[:2] - index[:2]).dt.days.tolist() == [540, 540]      # exactly on the cutoff: not shortened


def test_symptom_group_labels_use_the_capped_window():
    assert DATA_CUTOFF == pd.Timestamp("2026-05-28")
    source = (REPO_ROOT / "scripts" / "run_symptom_groups.py").read_text()
    assert "label_window(pasc_pos[" in source and "data_cutoff: pd.Timestamp = DATA_CUTOFF" in source
