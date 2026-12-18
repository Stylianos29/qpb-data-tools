"""
Unit tests for the y-axis labels of the correlator plots.

Labels are looked up by dataset name, and a name missing from
AXES_LABELS_BY_COLUMN_NAME silently gives the generic "Correlator Value".
These tests catch a label key that no longer matches its dataset.
"""

import pytest

from library.constants.labels import AXES_LABELS_BY_COLUMN_NAME
from src.analysis.correlator_calculations._correlator_visualization_config import (
    ANALYSIS_CONFIGS,
    get_axis_labels,
)
from src.processing._jackknife_visualization_config import (
    DATASET_PLOT_CONFIGS,
    get_dataset_labels,
)


@pytest.mark.parametrize("analysis_type", ANALYSIS_CONFIGS)
def test_correlator_analysis_dataset_has_its_own_label(analysis_type):
    dataset = ANALYSIS_CONFIGS[analysis_type]["samples_dataset"]
    assert dataset in AXES_LABELS_BY_COLUMN_NAME
    assert (
        get_axis_labels(analysis_type)["y_label"] == AXES_LABELS_BY_COLUMN_NAME[dataset]
    )


@pytest.mark.parametrize("dataset", DATASET_PLOT_CONFIGS)
def test_jackknife_dataset_has_its_own_label(dataset):
    assert dataset in AXES_LABELS_BY_COLUMN_NAME
    assert get_dataset_labels(dataset)["y_label"] == AXES_LABELS_BY_COLUMN_NAME[dataset]


def test_effective_mass_label():
    assert get_axis_labels("effective_mass")["y_label"] == (
        r"$a M_{\pi}^{\mathrm{eff}}(t)$"
    )
