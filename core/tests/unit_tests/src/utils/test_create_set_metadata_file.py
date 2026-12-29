"""
Unit tests for the create_set_metadata_file.py utility script.

The log parsing itself is the project's parser, tested elsewhere; here
it is replaced by fixed rows, to test how parameters are classified and
written, and the command line's handling of existing YAML files.
"""

import pytest
import yaml
from click.testing import CliRunner

from src.utils import create_set_metadata_file as csm

ROWS = [
    {
        "Main_program_type": "invert",
        "MPI_geometry": "(1, 8, 8, 4)",
        "Configuration_label": "0023800",
        "Lattice_geometry": "(48,24,24,24)",
        "KL_diagonal_order": 2,
        "Rational_order": 2,
        "Bare_mass": 0.18,
        "Solver_type": "BiCGStab",
        "Plaquette": 0.59,
        "Cluster_partition": "dc",
        "Number_of_nodes": 32,
        "Threads_per_process": 16,
        "Generic_solver_epsilon": 1e-12,
    },
    {
        "Main_program_type": "invert",
        "MPI_geometry": "(1, 8, 8, 4)",
        "Configuration_label": "0044600",
        "Lattice_geometry": "(48,24,24,24)",
        "KL_diagonal_order": 3,
        "Rational_order": 3,
        "Bare_mass": 0.18,
        "Solver_type": "BiCGStab",
        "Plaquette": 0.58,
        "Cluster_partition": "dc",
        "Number_of_nodes": 32,
        "Threads_per_process": 16,
        "Generic_solver_epsilon": 1e-12,
    },
]


@pytest.fixture
def set_directory(tmp_path, monkeypatch):
    """An invert/MySet set directory with two log files' rows."""
    directory = tmp_path / "invert" / "MySet"
    directory.mkdir(parents=True)
    (directory / "a.txt").write_text("")
    (directory / "a.dat").write_text("")
    monkeypatch.setattr(csm, "parse_log_files", lambda _: [dict(r) for r in ROWS])
    return directory


def run(*args):
    return CliRunner().invoke(csm.main, [str(a) for a in args])


class TestClassifyParameters:
    def test_fixed_and_varied(self):
        result = csm.classify_parameters(ROWS, max_listed_values=10)
        assert result["varied"] == {
            "Configuration_label": '["0023800", "0044600"]',
            "KL_diagonal_order": "[2, 3]",
        }
        assert result["fixed"]["Bare_mass"] == "0.18"
        assert result["fixed"]["Solver_type"] == '"BiCGStab"'
        assert result["fixed"]["Lattice_geometry"] == '"(48,24,24,24)"'
        assert result["fixed"]["Generic_solver_epsilon"] == "1.0e-12"

    def test_left_out_parameters(self):
        result = csm.classify_parameters(ROWS, max_listed_values=10)
        listed = {**result["varied"], **result["fixed"]}
        # Run settings, outputs, and an order repeating KL_diagonal_order
        for name in [
            "Main_program_type",
            "MPI_geometry",
            "Plaquette",
            "Rational_order",
        ]:
            assert name not in listed

    def test_many_numeric_values_give_count_and_range(self):
        rows = [{"Bare_mass": m} for m in (0.3, 0.1, 0.2)]
        result = csm.classify_parameters(rows, max_listed_values=2)
        assert result["varied"]["Bare_mass"] == "{count: 3, range: [0.1, 0.3]}"

    def test_numeric_strings_sorted_by_value(self):
        rows = [{"Configuration_label": c} for c in ("900", "1000", "0050")]
        result = csm.classify_parameters(rows, max_listed_values=2)
        assert result["varied"]["Configuration_label"] == (
            '{count: 3, range: ["0050", "1000"]}'
        )

    def test_many_non_numeric_values_give_count_only(self):
        rows = [{"Gauge_shifts": s} for s in ("0 0 0 0", "1 2 3 4", "5 6 7 8")]
        result = csm.classify_parameters(rows, max_listed_values=2)
        assert result["varied"]["Gauge_shifts"] == "{count: 3}"

    def test_missing_in_some_files_counts_as_null(self):
        rows = [{"Bare_mass": 0.1}, {}]
        result = csm.classify_parameters(rows, max_listed_values=10)
        assert result["varied"]["Bare_mass"] == "[0.1, null]"


class TestYamlText:
    def test_valid_yaml_with_expected_content(self, set_directory):
        text = csm.build_yaml_text(
            str(set_directory), ROWS, csm.count_files(str(set_directory)), 10
        )
        content = yaml.safe_load(text)
        assert content["experiment"]["name"] == "MySet"
        assert content["experiment"]["program"] == "invert"
        assert content["files"] == {".dat": 1, ".txt": 1}
        assert content["purpose"].strip() == "TODO"
        assert content["parameters"]["varied"]["KL_diagonal_order"] == [2, 3]
        assert content["parameters"]["fixed"]["Bare_mass"] == 0.18
        assert content["experiment"]["created"]
        assert "result" not in content and "next" not in content
        assert content["resources"] == {
            "cluster": None,
            "partition": "dc",
            "nodes": 32,
            "mpi_geometry": [1, 8, 8, 4],
            "mpi_processes": 256,
            "threads_per_process": 16,
        }
        assert "plotting" not in content  # Left commented out
        assert "# plotting:" in text
        assert "notes" not in content and "method" not in content
        assert "# notes: |" in text


class TestResources:
    def test_differing_values_are_listed(self):
        rows = [
            {"MPI_geometry": "(1, 8, 8, 4)", "Cluster_partition": "dc"},
            {"MPI_geometry": "(1, 4, 4, 4)"},
        ]
        result = csm.summarize_resources(rows, max_listed_values=10)
        assert result["partition"] == '["dc", null]'
        assert result["mpi_geometry"] == "[[1, 4, 4, 4], [1, 8, 8, 4]]"
        assert result["mpi_processes"] == "[64, 256]"
        assert result["nodes"] == "null"

    def test_job_script_lines_are_read(self, tmp_path):
        directory = tmp_path / "invert" / "MySet"
        directory.mkdir(parents=True)
        (directory / "a.txt").write_text(
            " Cluster: JURECA-DC\n Partition: dc\n Number of nodes: 32\n"
        )
        row = csm.parse_log_files(str(directory))[0]
        assert row["Cluster_name"] == "JURECA-DC"
        assert row["Number_of_nodes"] == 32
        assert csm.resources_values(row)["cluster"] == "JURECA-DC"


class TestCommandLine:
    def test_creates_beside_set(self, set_directory):
        result = run("-i", set_directory)
        assert result.exit_code == 0, result.output
        yaml_path = set_directory.parent / "MySet.yaml"
        assert yaml.safe_load(yaml_path.read_text())["experiment"]["name"] == "MySet"

    def test_fills_empty_file(self, set_directory):
        yaml_path = set_directory.parent / "MySet.yaml"
        yaml_path.write_text("\n")
        assert run("-i", set_directory).exit_code == 0
        assert "experiment:" in yaml_path.read_text()

    def test_refuses_file_with_content(self, set_directory):
        yaml_path = set_directory.parent / "MySet.yaml"
        yaml_path.write_text("purpose: mine\n")
        result = run("-i", set_directory)
        assert result.exit_code == 1
        assert yaml_path.read_text() == "purpose: mine\n"

    def test_skip_existing_leaves_file(self, set_directory):
        yaml_path = set_directory.parent / "MySet.yaml"
        yaml_path.write_text("purpose: mine\n")
        result = run("-i", set_directory, "--skip_existing")
        assert result.exit_code == 0
        assert yaml_path.read_text() == "purpose: mine\n"

    def test_force_overwrites(self, set_directory):
        yaml_path = set_directory.parent / "MySet.yaml"
        yaml_path.write_text("purpose: mine\n")
        assert run("-i", set_directory, "--force").exit_code == 0
        assert "experiment:" in yaml_path.read_text()

    def test_dry_run_writes_nothing(self, set_directory):
        result = run("-i", set_directory, "--dry_run")
        assert result.exit_code == 0
        assert "experiment:" in result.output
        assert not (set_directory.parent / "MySet.yaml").exists()

    def test_no_log_files_is_an_error(self, set_directory, monkeypatch):
        monkeypatch.setattr(csm, "parse_log_files", lambda _: [])
        assert run("-i", set_directory).exit_code == 1


class TestUpdate:
    def created(self, set_directory):
        assert run("-i", set_directory).exit_code == 0
        return set_directory.parent / "MySet.yaml"

    def test_up_to_date(self, set_directory):
        yaml_path = self.created(set_directory)
        result = run("-i", set_directory, "--update")
        assert result.exit_code == 0 and "up to date" in result.output

    def test_keeps_written_text_and_refreshes_generated(self, set_directory):
        yaml_path = self.created(set_directory)
        text = yaml_path.read_text().replace("purpose: |\n  TODO", "purpose: |\n  Mine")
        text = text.replace('"0044600"', '"9999999"')  # Stale value
        yaml_path.write_text(text + "# appended note\n")
        result = run("-i", set_directory, "--update")
        assert result.exit_code == 0, result.output
        new = yaml_path.read_text()
        assert "  Mine" in new and new.endswith("# appended note\n")
        assert '"0044600"' in new and '"9999999"' not in new

    # Older files have "method" instead of "notes"
    @pytest.mark.parametrize("notes_key", ["notes", "method"])
    def test_adds_missing_sections(self, set_directory, notes_key):
        yaml_path = set_directory.parent / "MySet.yaml"
        yaml_path.write_text(
            'experiment:\n  name: "MySet"\n\npurpose: |\n  Mine\n\n'
            f"{notes_key}: |\n  Mine too\n"
        )
        assert run("-i", set_directory, "--update").exit_code == 0
        content = yaml.safe_load(yaml_path.read_text())
        assert list(content) == [
            "experiment",
            "files",
            "resources",
            "purpose",
            notes_key,
            "parameters",
        ]
        assert content["purpose"] == "Mine\n"

    @pytest.mark.parametrize(
        "parameters",
        [
            "parameters:\n  fixed:\n    kernel: KL_Standard\n",
            "parameters:\n  fixed:\n    Bare_mass: 0.18  # my note\n",
            "parameters:\n  fixed:\n    Bare_mass: 0.18\n  legacy: x\n",
        ],
    )
    def test_hand_edited_section_is_left_unchanged(self, set_directory, parameters):
        yaml_path = set_directory.parent / "MySet.yaml"
        original = 'experiment:\n  name: "MySet"\n\n' + parameters
        yaml_path.write_text(original)
        result = run("-i", set_directory, "--update")
        assert result.exit_code == 0
        assert "left unchanged" in result.output
        assert yaml_path.read_text() == original
        # --force applies it
        assert run("-i", set_directory, "--update", "--force").exit_code == 0
        assert "kernel" not in yaml_path.read_text()
        assert "Bare_mass: 0.18\n" in yaml_path.read_text()

    def test_template_placeholders_are_replaced(self, set_directory):
        yaml_path = set_directory.parent / "MySet.yaml"
        yaml_path.write_text(
            'parameters:\n  varied:\n    "{{ param_name }}": ["{{ value1 }}"]\n'
        )
        result = run("-i", set_directory, "--update")
        assert "Updated" in result.output
        assert "{{" not in yaml_path.read_text()

    def test_dry_run_shows_diff_only(self, set_directory):
        yaml_path = set_directory.parent / "MySet.yaml"
        original = 'experiment:\n  name: "MySet"\n'
        yaml_path.write_text(original)
        result = run("-i", set_directory, "--update", "--dry_run")
        assert result.output.startswith("---") and "+resources:" in result.output
        assert yaml_path.read_text() == original

    def test_keeps_missing_final_newline(self, set_directory):
        yaml_path = set_directory.parent / "MySet.yaml"
        yaml_path.write_text('experiment:\n  name: "MySet"')
        run("-i", set_directory, "--update")
        assert not yaml_path.read_text().endswith("\n")


# Rows of log files whose gauge field paths are marked "-APE" without a
# count (as MILC ones), or with one (as Nf0 ones)
MILC_ROWS = [dict(row, Gauge_field_APE_smeared=True) for row in ROWS]
NF0_ROWS = [
    dict(row, Gauge_field_APE_smeared=True, Initial_APE_iterations=1) for row in ROWS
]


class TestGaugeConfigurationsSection:
    @pytest.fixture
    def milc_set(self, set_directory, monkeypatch):
        monkeypatch.setattr(
            csm, "parse_log_files", lambda _: [dict(r) for r in MILC_ROWS]
        )
        return set_directory

    def test_needed_only_for_smeared_paths_without_count(self):
        assert csm.needs_initial_APE_iterations(MILC_ROWS)
        assert not csm.needs_initial_APE_iterations(NF0_ROWS)
        assert not csm.needs_initial_APE_iterations(ROWS)

    def test_new_file_gets_placeholder(self, milc_set):
        assert run("-i", milc_set).exit_code == 0
        text = (milc_set.parent / "MySet.yaml").read_text()
        assert "  initial_APE_iterations: null  # TODO\n" in text
        content = yaml.safe_load(text)
        assert content["gauge_configurations"] == {"initial_APE_iterations": None}
        keys = list(content)
        assert keys.index("parameters") < keys.index("gauge_configurations")

    def test_new_file_without_need_has_no_section(self, set_directory):
        assert run("-i", set_directory).exit_code == 0
        text = (set_directory.parent / "MySet.yaml").read_text()
        assert "gauge_configurations" not in text

    def test_update_adds_missing_section_after_parameters(self, milc_set):
        yaml_path = milc_set.parent / "MySet.yaml"
        yaml_path.write_text(
            'experiment:\n  name: "MySet"\n\nparameters:\n  fixed: {}\n\n'
            "# plotting:\n#   title:\n"
        )
        result = run("-i", milc_set, "--update")
        assert result.exit_code == 0, result.output
        text = yaml_path.read_text()
        content = yaml.safe_load(text)
        assert content["gauge_configurations"] == {"initial_APE_iterations": None}
        assert text.index("gauge_configurations:") < text.index("# plotting:")
        assert text.endswith("# plotting:\n#   title:\n")

    def test_update_keeps_filled_in_section(self, milc_set):
        yaml_path = self._created(milc_set)
        text = yaml_path.read_text().replace("null  # TODO", "1")
        yaml_path.write_text(text)
        result = run("-i", milc_set, "--update")
        assert result.exit_code == 0 and "up to date" in result.output
        assert yaml_path.read_text() == text

    def test_update_is_idempotent(self, milc_set):
        yaml_path = self._created(milc_set)
        text = yaml_path.read_text()
        assert "up to date" in run("-i", milc_set, "--update").output
        assert yaml_path.read_text() == text

    def _created(self, set_directory):
        assert run("-i", set_directory).exit_code == 0
        return set_directory.parent / "MySet.yaml"
