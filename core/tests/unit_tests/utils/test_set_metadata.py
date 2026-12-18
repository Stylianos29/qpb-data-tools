"""Tests for reading per-set settings (plot title overrides, gauge
configuration settings) from a set's YAML file."""

from pathlib import Path

import pytest

from library.utils import set_metadata
from library.utils.set_metadata import (
    GaugeConfigurationSettings,
    TitleOverrides,
    find_set_metadata_file,
    load_gauge_configuration_settings,
    load_title_overrides,
)


@pytest.fixture
def data_tree(tmp_path, monkeypatch):
    """A data_files/{raw,processed} tree with one set, 'invert/MySet'."""
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    (raw / "invert" / "MySet").mkdir(parents=True)
    (processed / "invert" / "MySet").mkdir(parents=True)
    monkeypatch.setattr(set_metadata, "RAW_DATA_FILES_DIRECTORY", str(raw))
    monkeypatch.setattr(set_metadata, "PROCESSED_DATA_FILES_DIRECTORY", str(processed))
    return {
        "yaml": raw / "invert" / "MySet.yaml",
        "data_file": processed / "invert" / "MySet" / "analysis.h5",
    }


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


class TestFindSetMetadataFile:
    def test_found_by_convention(self, data_tree):
        write(data_tree["yaml"], "")
        assert find_set_metadata_file(data_tree["data_file"]) == data_tree["yaml"]

    def test_found_from_nested_file(self, data_tree):
        write(data_tree["yaml"], "")
        nested = data_tree["data_file"].parent / "auxiliary" / "summary.txt"
        assert find_set_metadata_file(nested) == data_tree["yaml"]

    def test_missing_yaml(self, data_tree):
        assert find_set_metadata_file(data_tree["data_file"]) is None

    def test_outside_processed_directory(self, data_tree, tmp_path):
        assert find_set_metadata_file(tmp_path / "elsewhere" / "x.h5") is None


class TestLoadTitleOverrides:
    def test_no_yaml_means_no_overrides(self, data_tree):
        assert load_title_overrides(data_tree["data_file"]) == TitleOverrides()

    def test_empty_yaml(self, data_tree):
        write(data_tree["yaml"], "")
        overrides = load_title_overrides(data_tree["data_file"])
        assert not overrides.exclude and not overrides.include
        assert overrides.source == data_tree["yaml"]

    def test_log_without_plotting_section(self, data_tree):
        write(data_tree["yaml"], "experiment:\n  name: MySet\npurpose: |\n  text\n")
        overrides = load_title_overrides(data_tree["data_file"])
        assert not overrides.exclude and not overrides.warnings

    def test_exclude_and_include(self, data_tree):
        write(
            data_tree["yaml"],
            "plotting:\n"
            "  title:\n"
            "    exclude: [Lanczos_epsilon, Clover_coefficient]\n"
            "    include:\n"
            "      - Solver_type\n",
        )
        overrides = load_title_overrides(data_tree["data_file"])
        assert overrides.exclude == {"Lanczos_epsilon", "Clover_coefficient"}
        assert overrides.include == {"Solver_type"}
        assert overrides.warnings == ()

    def test_explicit_file_wins_over_convention(self, data_tree, tmp_path):
        write(data_tree["yaml"], "plotting:\n  title:\n    exclude: [Rho_value]\n")
        other = write(
            tmp_path / "other.yaml", "plotting:\n  title:\n    exclude: [APE_alpha]\n"
        )
        overrides = load_title_overrides(data_tree["data_file"], other)
        assert overrides.exclude == {"APE_alpha"}
        assert overrides.source == other

    def test_unknown_name_warns(self, data_tree):
        write(
            data_tree["yaml"], "plotting:\n  title:\n    exclude: [Lanczos_epsilom]\n"
        )
        overrides = load_title_overrides(data_tree["data_file"])
        assert overrides.exclude == {"Lanczos_epsilom"}
        assert "Lanczos_epsilom" in overrides.warnings[0]

    def test_unknown_key_warns(self, data_tree):
        write(data_tree["yaml"], "plotting:\n  title:\n    excluded: [Rho_value]\n")
        overrides = load_title_overrides(data_tree["data_file"])
        assert not overrides.exclude
        assert "excluded" in overrides.warnings[0]

    def test_unparsable_yaml_found_by_convention_warns(self, data_tree):
        write(data_tree["yaml"], "parameters:\n  {{ name }}: [1, 2]\n")
        overrides = load_title_overrides(data_tree["data_file"])
        assert overrides == TitleOverrides(warnings=overrides.warnings)
        assert len(overrides.warnings) == 1

    def test_unparsable_explicit_yaml_is_an_error(self, tmp_path):
        bad = write(tmp_path / "bad.yaml", "parameters:\n  {{ name }}: [1, 2]\n")
        with pytest.raises(ValueError, match="Cannot read"):
            load_title_overrides(set_metadata_file=bad)

    @pytest.mark.parametrize(
        "text",
        [
            "plotting: [a, b]\n",
            "plotting:\n  title: Rho_value\n",
            "plotting:\n  title:\n    exclude: Rho_value\n",
            "plotting:\n  title:\n    exclude: [1, 2]\n",
            "plotting:\n  title:\n    exclude: [Rho_value]\n    include: [Rho_value]\n",
        ],
    )
    def test_malformed_section_is_an_error(self, data_tree, text):
        write(data_tree["yaml"], text)
        with pytest.raises(ValueError):
            load_title_overrides(data_tree["data_file"])


class TestLoadGaugeConfigurationSettings:
    def test_no_yaml_means_nothing_stated(self, data_tree):
        settings = load_gauge_configuration_settings(data_tree["data_file"])
        assert settings == GaugeConfigurationSettings()

    def test_yaml_without_section(self, data_tree):
        write(data_tree["yaml"], 'experiment:\n  name: "MySet"\n')
        settings = load_gauge_configuration_settings(data_tree["data_file"])
        assert settings.initial_APE_iterations is None
        assert settings.source == data_tree["yaml"]

    def test_initial_APE_iterations(self, data_tree):
        write(data_tree["yaml"], "gauge_configurations:\n  initial_APE_iterations: 1\n")
        settings = load_gauge_configuration_settings(data_tree["data_file"])
        assert settings.initial_APE_iterations == 1
        assert not settings.warnings

    def test_zero_is_a_value(self, data_tree):
        write(data_tree["yaml"], "gauge_configurations:\n  initial_APE_iterations: 0\n")
        settings = load_gauge_configuration_settings(data_tree["data_file"])
        assert settings.initial_APE_iterations == 0

    def test_null_placeholder_means_not_stated(self, data_tree):
        write(
            data_tree["yaml"],
            "gauge_configurations:\n  initial_APE_iterations: null  # TODO\n",
        )
        settings = load_gauge_configuration_settings(data_tree["data_file"])
        assert settings.initial_APE_iterations is None

    def test_explicit_file(self, tmp_path):
        yaml_path = write(
            tmp_path / "other.yaml", "gauge_configurations:\n  initial_APE_iterations: 2\n"
        )
        settings = load_gauge_configuration_settings(set_metadata_file=yaml_path)
        assert settings.initial_APE_iterations == 2

    def test_unknown_key_warns(self, data_tree):
        write(
            data_tree["yaml"],
            "gauge_configurations:\n  initial_APE_iterations: 1\n  smearing: 3\n",
        )
        settings = load_gauge_configuration_settings(data_tree["data_file"])
        assert settings.initial_APE_iterations == 1
        assert len(settings.warnings) == 1 and "smearing" in settings.warnings[0]

    def test_unparsable_yaml_found_by_convention_warns(self, data_tree):
        write(data_tree["yaml"], "purpose: [unclosed\n")
        settings = load_gauge_configuration_settings(data_tree["data_file"])
        assert settings.initial_APE_iterations is None
        assert len(settings.warnings) == 1
        assert "gauge configuration" in settings.warnings[0]

    @pytest.mark.parametrize(
        "text",
        [
            "gauge_configurations: 1\n",
            "gauge_configurations:\n  initial_APE_iterations: -1\n",
            "gauge_configurations:\n  initial_APE_iterations: 1.5\n",
            "gauge_configurations:\n  initial_APE_iterations: true\n",
            "gauge_configurations:\n  initial_APE_iterations: TODO\n",
        ],
    )
    def test_malformed_section_is_an_error(self, data_tree, text):
        write(data_tree["yaml"], text)
        with pytest.raises(ValueError, match="gauge_configurations"):
            load_gauge_configuration_settings(data_tree["data_file"])

    def test_title_overrides_ignore_the_section(self, data_tree):
        write(data_tree["yaml"], "gauge_configurations:\n  initial_APE_iterations: 1\n")
        overrides = load_title_overrides(data_tree["data_file"])
        assert not overrides.exclude and not overrides.include
        assert not overrides.warnings
