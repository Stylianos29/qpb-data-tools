"""
Unit tests for how the processing stage settles APE_iterations: the
run's own iterations plus those already applied to its gauge
configurations (Initial_APE_iterations), which come from the gauge field
path if it states them, otherwise from the set's YAML file. Paths marked
as APE-smeared ("-APE") with no count anywhere leave APE_iterations
missing, with a warning, rather than silently too small.
"""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from library.utils.set_metadata import GaugeConfigurationSettings
from src.processing._param_transform_engine import ParameterTransformationEngine

YAML_PATH = Path("data_files/raw/invert/MySet.yaml")


def _transform(rows, initial_APE_iterations=None, source=YAML_PATH):
    """
    Run the transformation engine on parsed rows, given what the YAML
    file states. Returns the resulting DataFrame and the logger mock.
    """
    logger = Mock()
    logger.hasHandlers.return_value = True
    settings = GaugeConfigurationSettings(
        initial_APE_iterations=initial_APE_iterations,
        source=source if initial_APE_iterations is not None else None,
    )
    engine = ParameterTransformationEngine(
        pd.DataFrame(rows), logger=logger, gauge_configuration_settings=settings
    )
    return engine.apply_all_transformations(), logger


def _warnings(logger):
    """The warnings about APE iterations (the minimal rows used here
    draw unrelated ones too, e.g. on solver resolution)."""
    messages = [call.args[0] for call in logger.warning.call_args_list]
    return [message for message in messages if "APE iteration" in message]


def _APE_iterations(dataframe):
    return [None if pd.isna(v) else int(v) for v in dataframe["APE_iterations"]]


# Parsed rows: a Nf0 run (count in the path), a MILC run (marked "-APE",
# no count) and an unsmeared run (no marker)
NF0 = {"APE_iterations": 0, "Initial_APE_iterations": 1, "Gauge_field_APE_smeared": True}
MILC = {"APE_iterations": 0, "Gauge_field_APE_smeared": True}
UNSMEARED = {"APE_iterations": 2, "Gauge_field_APE_smeared": False}


class TestPrecedence:
    def test_count_from_path(self):
        dataframe, logger = _transform([NF0])
        assert _APE_iterations(dataframe) == [1]
        assert not _warnings(logger)

    def test_count_from_yaml(self):
        dataframe, logger = _transform([MILC], initial_APE_iterations=1)
        assert _APE_iterations(dataframe) == [1]
        assert not _warnings(logger)

    def test_yaml_count_adds_to_the_run_own_iterations(self):
        dataframe, _ = _transform(
            [{**MILC, "APE_iterations": 2}], initial_APE_iterations=3
        )
        assert _APE_iterations(dataframe) == [5]

    def test_unsmeared_without_yaml_count_is_zero(self):
        dataframe, logger = _transform([UNSMEARED])
        assert _APE_iterations(dataframe) == [2]
        assert not _warnings(logger)

    def test_yaml_count_also_applies_without_marker(self):
        """The YAML file is an explicit statement, so it is used."""
        dataframe, _ = _transform([UNSMEARED], initial_APE_iterations=1)
        assert _APE_iterations(dataframe) == [3]

    def test_path_count_wins_over_conflicting_yaml(self):
        dataframe, logger = _transform([NF0], initial_APE_iterations=4)
        assert _APE_iterations(dataframe) == [1]
        (warning,) = _warnings(logger)
        assert "[1]" in warning and "states 4" in warning
        assert str(YAML_PATH) in warning

    def test_agreeing_yaml_gives_no_warning(self):
        _, logger = _transform([NF0], initial_APE_iterations=1)
        assert not _warnings(logger)


class TestUnknownCount:
    def test_left_missing_with_warning(self):
        dataframe, logger = _transform([MILC, MILC])
        assert _APE_iterations(dataframe) == [None, None]
        (warning,) = _warnings(logger)
        assert "2 of 2 run(s)" in warning
        assert "gauge_configurations: initial_APE_iterations" in warning
        assert "MySet.yaml" not in warning  # No YAML file: the convention
        assert "data_files/raw/<program>/<set_name>.yaml" in warning

    def test_only_unknown_rows_are_missing(self):
        dataframe, logger = _transform([NF0, MILC, UNSMEARED])
        assert _APE_iterations(dataframe) == [1, None, 2]
        (warning,) = _warnings(logger)
        assert "1 of 3 run(s)" in warning

    def test_marker_read_back_from_csv_as_string(self):
        dataframe, _ = _transform([{**MILC, "Gauge_field_APE_smeared": "True"}])
        assert _APE_iterations(dataframe) == [None]


class TestColumns:
    def test_helper_columns_are_removed(self):
        dataframe, _ = _transform([NF0, MILC], initial_APE_iterations=1)
        assert "Initial_APE_iterations" not in dataframe.columns
        assert "Gauge_field_APE_smeared" not in dataframe.columns

    def test_without_gauge_field_columns(self):
        """Older parsed files, with neither the count nor the marker."""
        dataframe, logger = _transform([{"APE_iterations": 0}])
        assert _APE_iterations(dataframe) == [0]
        assert not _warnings(logger)

    def test_without_APE_iterations_nothing_is_added(self):
        dataframe, _ = _transform([{"Bare_mass": 0.1}])
        assert "APE_iterations" not in dataframe.columns
