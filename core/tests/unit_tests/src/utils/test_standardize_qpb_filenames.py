"""
Unit tests for the standardize_qpb_filenames.py utility script.

Tests cover value normalization and spelling, filename tokenization
(checked against the project's filename parser), parameter ordering,
the two-phase renaming with rollback, sidecar updates, and full
command-line runs (dry run, apply, undo, and the safety stops) on small
synthetic data files sets built in a temporary directory.
"""

import json
import os

import click
import pytest
import yaml
from click.testing import CliRunner

from src.utils import standardize_qpb_filenames as sqf


# =============================================================================
# HELPERS
# =============================================================================

KL_PREFIX = "KL_Brillouin_cSW0_rho1p0_EpsMSCG1e-12_mu1p0_EpsCG1e-12"


def log_contents(
    mass=0.02,
    order=1,
    config="0056800",
    kernel="Brillouin",
    rho="1.00",
    lanczos_epsilon=None,
) -> str:
    """Minimal qpb invert log file with the lines the parser reads."""
    lines = [
        f"Dslash operator is {kernel}",
        "Gauge field (raw_32) = /p/Nf0_b6p20_L24T48-APE/"
        f"conf_Nf0_b6p20_L24T48_apeN1a0p72.{config}",
        f"mass = {mass}",
        "Clover param = 0",
        f"rho = {rho}",
        f"KL iters = {order}",
        "Mu = 1.000",
        "Solver = CG",
        "Outer solver epsilon = 1.000000e-12",
        "Inner solver epsilon = 1.000000e-12",
        "CG done, 12 vectors in t = 10.5 sec",
    ]
    if lanczos_epsilon is not None:
        lines.append(f"Lanczos epsilon = {lanczos_epsilon}")
    return "".join(f" {line}\n" for line in lines)


def write_group(directory, stem, with_correlators=True, **log_values):
    """Write "<stem>.txt" (and "<stem>.dat") into a set directory."""
    with open(os.path.join(directory, stem + ".txt"), "w") as file:
        file.write(log_contents(**log_values))
    if with_correlators:
        with open(os.path.join(directory, stem + ".dat"), "w") as file:
            file.write(f"correlators of {stem}\n")


def snapshot(directory):
    """{filename: contents} of every file in a directory."""
    return {
        name: open(os.path.join(directory, name)).read()
        for name in sorted(os.listdir(directory))
    }


@pytest.fixture
def specifications():
    return sqf.build_token_specifications()


@pytest.fixture
def mixed_mass_set(tmp_path):
    """
    The motivating case: an am=0.02 batch named without the bare mass and
    an am=0.04 batch named with it, plus ".yaml" and ".json" sidecars.
    """
    return build_mixed_mass_set(tmp_path / "raw" / "invert")


def build_mixed_mass_set(parent):
    set_directory = parent / "KL_demo"
    set_directory.mkdir(parents=True)
    for n in (1, 2, 3):
        write_group(
            set_directory,
            f"{KL_PREFIX}_n{n}_config0056800",
            mass=0.02,
            order=n,
            config="0056800",
        )
        write_group(
            set_directory,
            f"{KL_PREFIX}_n{n}_m0p04_config0051200",
            mass=0.04,
            order=n,
            config="0051200",
        )
    (parent / "KL_demo.yaml").write_text(
        'experiment:\n  name: "KL_demo"   # set name\n  date: "2026-11-19"\n'
    )
    (parent / "KL_demo.json").write_text(
        json.dumps(
            {
                "filter_type": "filename",
                "include": [],
                "exclude": [
                    f"{KL_PREFIX}_n1_config0056800",
                    f"{KL_PREFIX}_n1_config0056800.txt",
                    "unrelated_entry",
                ],
            }
        )
    )
    return set_directory


def run_script(arguments, answers=""):
    result = CliRunner().invoke(sqf.main, arguments, input=answers)
    return result


# =============================================================================
# VALUE HELPERS
# =============================================================================


class TestComparable:
    def test_float_rounding_noise_compares_equal(self):
        assert sqf.values_agree(0.1 + 0.2, 0.3)

    def test_different_floats_differ(self):
        assert not sqf.values_agree(0.02, 0.04)

    def test_int_and_float_with_same_value_agree(self):
        assert sqf.values_agree(0, 0.0)

    def test_whitespace_in_strings_is_normalized(self):
        assert sqf.values_agree("(1, 4, 4, 4)", "(1,4,4,4)")
        assert sqf.comparable("Diagonal  KL") == "Diagonal KL"


class TestFormatNewSpelling:
    def test_decimals_follow_existing_spellings(self, specifications):
        spelling = sqf.format_new_spelling(
            specifications["Bare_mass"], 0.1, ["0p04", "0p02"]
        )
        assert spelling == "0p10"

    def test_mixed_existing_decimals_fall_back_to_shortest(self, specifications):
        spelling = sqf.format_new_spelling(
            specifications["Bare_mass"], 0.1, ["0p004", "0p02"]
        )
        assert spelling == "0p1"

    def test_whole_float_keeps_one_decimal(self, specifications):
        assert sqf.format_new_spelling(specifications["Rho_value"], 1.0, []) == "1p0"

    def test_exponent_style_parameter(self, specifications):
        spec = specifications["Outer_solver_epsilon"]
        assert sqf.format_new_spelling(spec, 1e-12, []) == "1e-12"
        assert sqf.format_new_spelling(spec, 2.5e-10, []) == "2p5e-10"

    def test_integer_parameter(self, specifications):
        assert sqf.format_new_spelling(specifications["Rational_order"], 7, []) == "7"

    def test_value_map_is_reversed(self, specifications):
        spec = specifications["Overlap_operator_method"]
        assert sqf.format_new_spelling(spec, "Diagonal KL", []) == "KL"


# =============================================================================
# FILENAME TOKENS
# =============================================================================


class TestTokenSpecifications:
    def test_labels_are_derived_from_filename_patterns(self, specifications):
        assert specifications["Bare_mass"].label == "m"
        assert specifications["Rational_order"].label == "n"
        assert specifications["Outer_solver_epsilon"].label == "EpsCG"
        assert specifications["Overlap_operator_method"].label == ""

    def test_lattice_geometry_is_excluded(self, specifications):
        assert "Lattice_geometry" not in specifications


class TestParseFilenameStem:
    def test_parameter_tokens_keep_order_and_spelling(self, specifications):
        parsed = sqf.parse_filename_stem(
            f"{KL_PREFIX}_n3_m0p04_config0051200", specifications
        )
        assert [p for p, _ in parsed.parameter_tokens][:3] == [
            "Overlap_operator_method",
            "Kernel_operator_type",
            "Clover_coefficient",
        ]
        assert ("Bare_mass", "0p04") in parsed.parameter_tokens
        assert parsed.values["Rational_order"] == 3
        assert parsed.values["Configuration_label"] == "0051200"
        assert parsed.extra_tokens == []

    def test_extra_text_is_collected_in_order(self, specifications):
        parsed = sqf.parse_filename_stem(
            "KL_Brillouin_EpsCG1e-12_foo_n1_config0056800_bar", specifications
        )
        assert parsed.extra_tokens == ["foo", "bar"]

    def test_glued_tokens_are_split(self, specifications):
        parsed = sqf.parse_filename_stem(
            "Zolotarev_Brillouin_n4_EpsCG1e-12m0p02_config0007200", specifications
        )
        assert parsed.split_tokens == ["EpsCG1e-12m0p02"]
        assert parsed.values["Bare_mass"] == 0.02
        assert parsed.values["Outer_solver_epsilon"] == 1e-12
        assert parsed.extra_tokens == []

    def test_token_unknown_to_project_parser_is_extra_text(self, specifications):
        # The project's "_NSpinors(\d+)_" pattern needs a trailing "_"
        parsed = sqf.parse_filename_stem(
            "KL_Brillouin_n1_config0056800_NSpinors1", specifications
        )
        assert "Number_of_spinors" not in parsed.values
        assert parsed.extra_tokens == ["NSpinors1"]

    def test_repeated_parameter_stops(self, specifications):
        with pytest.raises(sqf.StandardizationError, match="appears twice"):
            sqf.parse_filename_stem("KL_Brillouin_m0p01_n1_m0p02", specifications)

    def test_empty_token_stops(self, specifications):
        with pytest.raises(sqf.StandardizationError, match="empty token"):
            sqf.parse_filename_stem("KL_Brillouin__n1", specifications)


# =============================================================================
# PARAMETER ORDER
# =============================================================================


def make_group(stem, specifications, **extra_values):
    parsed = sqf.parse_filename_stem(stem, specifications)
    return sqf.FileGroup(
        stem=stem,
        extensions=[".txt"],
        parsed=parsed,
        contents_values={},
        effective_values={**parsed.values, **extra_values},
        project_additional_text="_".join(parsed.extra_tokens),
    )


def summaries_for(groups, specifications):
    return sqf.summarize_parameters(groups, specifications, several_max=5)


class TestMergeParametersOrder:
    def test_most_common_complete_order_is_reused(self, specifications):
        stems = [
            "KL_Brillouin_m0p01_n1_config0000200",
            "KL_Brillouin_m0p02_n1_config0000200",
            "KL_Brillouin_n2_m0p01_config0000200",
        ]
        groups = [make_group(s, specifications) for s in stems]
        included = [
            "Overlap_operator_method",
            "Kernel_operator_type",
            "Bare_mass",
            "Rational_order",
            "Configuration_label",
        ]
        order = sqf.merge_parameters_order(
            groups, included, summaries_for(groups, specifications)
        )
        assert order[2:] == ["Bare_mass", "Rational_order", "Configuration_label"]

    def test_parameter_missing_from_names_goes_before_more_varied_one(
        self, specifications
    ):
        stems = [f"KL_Brillouin_n{n}_config0000200" for n in range(1, 6)]
        groups = [
            make_group(s, specifications, Bare_mass=0.01 * (1 + i % 2))
            for i, s in enumerate(stems)
        ]
        included = [
            "Overlap_operator_method",
            "Kernel_operator_type",
            "Rational_order",
            "Configuration_label",
            "Bare_mass",
        ]
        order = sqf.merge_parameters_order(
            groups, included, summaries_for(groups, specifications)
        )
        assert order.index("Bare_mass") < order.index("Rational_order")


# =============================================================================
# FILE OPERATIONS
# =============================================================================


class TestRenameFilesTwoPhase:
    @pytest.fixture
    def directory(self, tmp_path):
        for name in "ABC":
            (tmp_path / name).write_text(name)
        return tmp_path

    def test_swap_does_not_collide(self, directory):
        sqf.rename_files_two_phase(str(directory), [("A", "B"), ("B", "A")])
        assert snapshot(directory) == {"A": "B", "B": "A", "C": "C"}

    def test_failure_rolls_back_everything(self, directory, monkeypatch):
        original = snapshot(directory)
        real_rename, calls = os.rename, []

        def failing_rename(source, target):
            calls.append(source)
            if len(calls) == 5:  # During the second phase
                raise OSError("simulated failure")
            real_rename(source, target)

        monkeypatch.setattr(sqf.os, "rename", failing_rename)
        with pytest.raises(OSError, match="simulated"):
            sqf.rename_files_two_phase(
                str(directory), [("A", "X"), ("B", "Y"), ("C", "Z")]
            )
        monkeypatch.setattr(sqf.os, "rename", real_rename)
        assert snapshot(directory) == original

    def test_existing_target_is_never_overwritten(self, directory):
        with pytest.raises(sqf.StandardizationError, match="already exists"):
            sqf.rename_files_two_phase(str(directory), [("A", "C")])
        assert snapshot(directory) == {"A": "A", "B": "B", "C": "C"}

    def test_missing_source_stops_before_any_rename(self, directory):
        with pytest.raises(sqf.StandardizationError, match="Missing source"):
            sqf.rename_files_two_phase(str(directory), [("A", "X"), ("Q", "Y")])
        assert snapshot(directory) == {"A": "A", "B": "B", "C": "C"}


class TestSidecarUpdates:
    def test_json_entries_with_and_without_extension(self, tmp_path):
        path = tmp_path / "set.json"
        path.write_text(
            json.dumps(
                {
                    "filter_type": "filename",
                    "include": ["old.txt"],
                    "exclude": ["old", "other"],
                }
            )
        )
        replacements = sqf.update_json_filters(str(path), {"old": "new"})
        data = json.loads(path.read_text())
        assert data == {
            "filter_type": "filename",
            "include": ["new.txt"],
            "exclude": ["new", "other"],
        }
        assert replacements == {"old.txt": "new.txt", "old": "new"}

    def test_json_without_matches_is_left_untouched(self, tmp_path):
        path = tmp_path / "set.json"
        path.write_text('{"include": ["other"]}')
        assert sqf.update_json_filters(str(path), {"old": "new"}) == {}
        assert path.read_text() == '{"include": ["other"]}'

    def test_yaml_experiment_name_keeps_quotes_and_comment(self, tmp_path):
        path = tmp_path / "set.yaml"
        path.write_text(
            'experiment:\n  name: "old_set"   # comment\n  other: old_set\n'
        )
        assert sqf.replace_yaml_experiment_name(str(path), "old_set", "new_set")
        assert path.read_text() == (
            'experiment:\n  name: "new_set"   # comment\n  other: old_set\n'
        )


# =============================================================================
# COMMAND LINE RUNS
# =============================================================================


class TestDryRun:
    def test_dry_run_changes_nothing(self, mixed_mass_set):
        parent = mixed_mass_set.parent
        before, sidecars_before = snapshot(mixed_mass_set), sorted(os.listdir(parent))
        result = run_script(["-set_dir", str(mixed_mass_set), "-defaults"])
        assert result.exit_code == 0, result.output
        # Only the batch named without the bare mass needs renaming
        assert "3 of 6 file groups would be renamed" in result.output
        assert "Dry run: nothing was changed" in result.output
        assert snapshot(mixed_mass_set) == before
        assert sorted(os.listdir(parent)) == sidecars_before

    def test_missing_mass_is_added_with_existing_spelling_style(
        self, mixed_mass_set, tmp_path
    ):
        plan_path = tmp_path / "plan.yaml"
        result = run_script(
            ["-set_dir", str(mixed_mass_set), "-defaults", "-plan_out", str(plan_path)]
        )
        assert result.exit_code == 0, result.output
        plan = yaml.safe_load(plan_path.read_text())
        new_names = {entry["new"] for entry in plan["file_renames"]}
        assert f"{KL_PREFIX}_n1_m0p02_config0056800.txt" in new_names
        assert plan["status"] == "planned"

    def test_constant_known_only_from_filename_cannot_be_dropped(self, tmp_path):
        set_directory = tmp_path / "KL_fixed_n"
        set_directory.mkdir()
        for mass, spelling in ((0.01, "0p01"), (0.02, "0p02")):
            write_group(
                set_directory,
                f"KL_Brillouin_n4_m{spelling}_config0056800",
                mass=mass,
                order=4,
            )
        result = run_script(["-set_dir", str(set_directory)], answers="\n\n")
        assert result.exit_code == 0, result.output
        assert "Constants kept because" in result.output
        # "n" and "config" are constant; only "config" is in the log files
        assert "Candidates: config\n" in result.output

    def test_parameter_known_nowhere_is_omitted_not_fatal(self, tmp_path):
        set_directory = tmp_path / "KL_some_preconditioned"
        set_directory.mkdir()
        write_group(
            set_directory, "KL_Brillouin_n1_m0p01_nPrec2_config0056800", mass=0.01
        )
        write_group(set_directory, "KL_Brillouin_n1_m0p02_config0056800", mass=0.02)
        result = run_script(["-set_dir", str(set_directory), "-defaults"])
        assert result.exit_code == 0, result.output
        assert "Omitted where the value is known nowhere" in result.output
        assert "Nothing to do" in result.output


class TestKernelModesSet:
    """
    "kernel-modes" files whose names lack the overlap operator method get
    "Bare", which the parser deduces from the program type.
    """

    @pytest.fixture
    def modes_set(self, tmp_path):
        set_directory = tmp_path / "test"
        set_directory.mkdir()
        for kernel in ("Brillouin", "Standard"):
            for modes in (5, 10):
                for config in ("0004000", "0005600"):
                    stem = f"{kernel}_cSW0_NModes{modes}_EpsModes1e-7_config{config}"
                    (set_directory / f"{stem}.txt").write_text(
                        " Gauge field (raw_32) = /p/Nf0_b6p20_L24T48-APE/"
                        f"conf_Nf0_b6p20_L24T48_apeN1a0p72.{config}\n"
                        f" Dslash operator is {kernel}\n"
                        " Clover param = 0\n"
                        f" Number of modes = {modes}\n"
                        " Kernel modes epsilon = 1.000000e-07\n"
                    )
        return set_directory

    def test_bare_is_added_and_constant_dropped(self, modes_set):
        before = snapshot(modes_set)
        # Drop cSW, keep the directory name, confirm
        result = run_script(
            ["-set_dir", str(modes_set), "-apply"], answers="cSW\nn\ny\n"
        )
        assert result.exit_code == 0, result.output
        assert "Bare_several_" in result.output
        assert set(snapshot(modes_set)) == {
            "Bare_" + n.replace("_cSW0", "") for n in before
        }

    def test_missing_method_still_stops_other_programs(self, tmp_path):
        set_directory = tmp_path / "unnamed"
        set_directory.mkdir()
        write_group(set_directory, "Brillouin_n1_config0056800")
        result = run_script(["-set_dir", str(set_directory)])
        assert result.exit_code == 1
        assert "'Overlap_operator_method' is unknown" in result.output
        assert not isinstance(result.exception, KeyError)


class TestSafetyStops:
    def test_filename_contents_disagreement_stops(self, tmp_path):
        set_directory = tmp_path / "KL_conflict"
        set_directory.mkdir()
        write_group(set_directory, "KL_Brillouin_n1_m0p04_config0056800", mass=0.05)
        before = snapshot(set_directory)
        result = run_script(
            ["-set_dir", str(set_directory), "-defaults", "-apply"], answers="y\n"
        )
        assert result.exit_code == 1
        assert (
            "Bare_mass is 0.04 in the filename but 0.05 in the log file"
            in result.output
        )
        assert "Nothing was changed" in result.output
        assert snapshot(set_directory) == before

    def test_duplicate_runs_under_two_names_stop(self, tmp_path):
        set_directory = tmp_path / "KL_duplicates"
        set_directory.mkdir()
        write_group(set_directory, "KL_Brillouin_n1_config0056800", mass=0.02)
        write_group(set_directory, "KL_Brillouin_config0056800_n1", mass=0.02)
        before = snapshot(set_directory)
        result = run_script(
            ["-set_dir", str(set_directory), "-defaults", "-apply"], answers="y\n"
        )
        assert result.exit_code == 1
        assert "would all be named" in result.output
        assert snapshot(set_directory) == before

    def test_leftover_temporary_file_stops(self, mixed_mass_set):
        (mixed_mass_set / f"x.txt{sqf.TEMPORARY_RENAME_SUFFIX}").write_text("")
        result = run_script(["-set_dir", str(mixed_mass_set), "-defaults"])
        assert result.exit_code == 1
        assert "Leftover temporary file" in result.output

    def test_set_directory_or_undo_is_required(self):
        result = run_script([])
        assert result.exit_code != 0
        assert "exactly one of" in result.output


class TestApplyAndUndo:
    ANSWERS = "cSW,rho,mu\ny\nKL_several_m_varying_n\ny\n"

    def apply(self, set_directory):
        result = run_script(
            ["-set_dir", str(set_directory), "-apply"], answers=self.ANSWERS
        )
        assert result.exit_code == 0, result.output
        manifests = [
            p for p in os.listdir(set_directory.parent) if "standardization" in p
        ]
        assert len(manifests) == 1
        return set_directory.parent / manifests[0]

    def test_apply_renames_files_directory_and_sidecars(self, mixed_mass_set):
        contents_before = sorted(snapshot(mixed_mass_set).values())
        manifest_path = self.apply(mixed_mass_set)
        parent = mixed_mass_set.parent
        new_directory = parent / "KL_several_m_varying_n"

        assert not mixed_mass_set.exists()
        assert sorted(os.listdir(new_directory)) == sorted(
            f"KL_Brillouin_EpsMSCG1e-12_EpsCG1e-12_n{n}_{m}.{ext}"
            for n in (1, 2, 3)
            for m in ("m0p02_config0056800", "m0p04_config0051200")
            for ext in ("txt", "dat")
        )
        assert sorted(snapshot(new_directory).values()) == contents_before

        filters = json.loads((parent / "KL_several_m_varying_n.json").read_text())
        assert filters["exclude"] == [
            "KL_Brillouin_EpsMSCG1e-12_EpsCG1e-12_n1_m0p02_config0056800",
            "KL_Brillouin_EpsMSCG1e-12_EpsCG1e-12_n1_m0p02_config0056800.txt",
            "unrelated_entry",
        ]
        notes = (parent / "KL_several_m_varying_n.yaml").read_text()
        assert 'name: "KL_several_m_varying_n"   # set name' in notes
        assert "Filenames standardized: 6 file groups renamed." in notes

        manifest = yaml.safe_load(manifest_path.read_text())
        assert manifest["status"] == "applied"
        assert manifest["dropped_constants"] == [
            "Clover_coefficient",
            "Rho_value",
            "KL_scaling_factor",
        ]
        assert len(manifest["file_renames"]) == 12

    def test_second_run_finds_nothing_to_do(self, mixed_mass_set):
        self.apply(mixed_mass_set)
        new_directory = mixed_mass_set.parent / "KL_several_m_varying_n"
        result = run_script(["-set_dir", str(new_directory), "-defaults"])
        assert result.exit_code == 0, result.output
        assert "Nothing to do" in result.output

    def test_parameters_read_by_project_parsers_are_unchanged(self, mixed_mass_set):
        from library import parsing

        def merged(directory, filename):
            lines = open(os.path.join(directory, filename)).readlines()
            values = dict(parsing.extract_scalar_parameters_from_file_contents(lines))
            for key, value in parsing.extract_scalar_parameters_from_filename(
                filename
            ).items():
                values.setdefault(key, value)
            return values

        before = {
            name: merged(mixed_mass_set, name)
            for name in os.listdir(mixed_mass_set)
            if name.endswith(".txt")
        }
        manifest = yaml.safe_load(self.apply(mixed_mass_set).read_text())
        new_directory = mixed_mass_set.parent / "KL_several_m_varying_n"
        for entry in manifest["file_renames"]:
            if entry["old"].endswith(".txt"):
                assert merged(new_directory, entry["new"]) == before[entry["old"]]

    def test_undo_restores_names_contents_and_sidecars(self, mixed_mass_set):
        parent = mixed_mass_set.parent
        files_before = snapshot(mixed_mass_set)
        filters_before = json.loads((parent / "KL_demo.json").read_text())
        manifest_path = self.apply(mixed_mass_set)

        result = run_script(["-undo", str(manifest_path)], answers="y\n")
        assert result.exit_code == 0, result.output
        assert snapshot(mixed_mass_set) == files_before
        assert json.loads((parent / "KL_demo.json").read_text()) == filters_before
        assert 'name: "KL_demo"   # set name' in (parent / "KL_demo.yaml").read_text()
        assert not (parent / "KL_several_m_varying_n").exists()
        assert yaml.safe_load(manifest_path.read_text())["status"] == "undone"

    def test_undo_refuses_manifest_not_applied(self, mixed_mass_set):
        manifest_path = self.apply(mixed_mass_set)
        assert run_script(["-undo", str(manifest_path)], answers="y\n").exit_code == 0
        result = run_script(["-undo", str(manifest_path)], answers="y\n")
        assert result.exit_code == 1
        assert "not 'applied'" in result.output

    def test_declining_final_confirmation_changes_nothing(self, mixed_mass_set):
        before = snapshot(mixed_mass_set)
        answers = "cSW,rho,mu\nn\nn\n"  # drop, no dir rename, decline apply
        result = run_script(
            ["-set_dir", str(mixed_mass_set), "-apply"], answers=answers
        )
        assert result.exit_code == 0, result.output
        assert "Nothing changed" in result.output
        assert snapshot(mixed_mass_set) == before
        assert not any(
            "standardization" in p for p in os.listdir(mixed_mass_set.parent)
        )


class TestSuggestSetName:
    def test_kernel_is_not_part_of_the_suggested_name(self, specifications):
        stems = [
            f"KL_{kernel}_n{n}_config0056800"
            for kernel in ("Brillouin", "Standard")
            for n in range(1, 8)
        ]
        groups = [make_group(s, specifications) for s in stems]
        for g in groups:
            g.new_stem = g.stem
        summaries = summaries_for(groups, specifications)
        order = [
            "Overlap_operator_method",
            "Kernel_operator_type",
            "Rational_order",
            "Configuration_label",
        ]
        assert sqf.suggest_set_name(order, summaries, groups) == "KL_varying_n"

    def test_three_exponential_values_count_as_varying(self, specifications):
        groups = [
            make_group(f"KL_Brillouin_n3_EpsCG{eps}_config{config}", specifications)
            for eps in ("1e-08", "1e-06", "1e-04")
            for config in ("0007200", "0018000")
        ]
        for g in groups:
            g.new_stem = g.stem
        summaries = summaries_for(groups, specifications)
        assert summaries["Outer_solver_epsilon"].classification == "varying"
        assert summaries["Configuration_label"].classification == "several"
        order = [
            "Overlap_operator_method",
            "Kernel_operator_type",
            "Rational_order",
            "Outer_solver_epsilon",
            "Configuration_label",
        ]
        assert (
            sqf.suggest_set_name(order, summaries, groups)
            == "KL_several_config_varying_EpsCG"
        )


class TestNameAlreadyMatchesSuggestion:
    @pytest.mark.parametrize(
        "answers, new_name",
        [("n\n", None), ("y\n\n", None), ("y\nKL_other\n", "KL_other")],
    )
    def test_message_is_shown_and_renaming_stays_possible(
        self, tmp_path, answers, new_name
    ):
        set_directory = tmp_path / "KL_varying_n"
        set_directory.mkdir()
        results = []

        @click.command()
        def command():
            results.append(
                sqf.decide_set_directory_rename(
                    str(set_directory), "KL_varying_n", False
                )
            )

        result = CliRunner().invoke(command, input=answers)
        assert result.exit_code == 0, result.output
        assert "already matches the parameter classification" in result.output
        assert "Rename it anyway? [y/N]" in result.output
        assert "Suggested name" not in result.output
        expected = str(tmp_path / new_name) if new_name else None
        assert results == [(expected, None)]


# =============================================================================
# EXTRA TEXT
# =============================================================================


class TestExtraText:
    """Filename text that is not a parameter, e.g. "deflation"."""

    def make_set(self, tmp_path, name, groups):
        """groups: (stem, Lanczos epsilon written in the log file)."""
        set_directory = tmp_path / name
        set_directory.mkdir()
        for stem, lanczos_epsilon in groups:
            write_group(
                set_directory,
                stem,
                with_correlators=False,
                order=int(stem.split("_n")[1].split("_")[0]),
                lanczos_epsilon=lanczos_epsilon,
            )
        return set_directory

    @pytest.fixture
    def half_deflation_set(self, tmp_path):
        """Extra text on half the files; only the Lanczos epsilon differs."""
        groups = []
        for n in (1, 2):
            groups.append((f"KL_Brillouin_n{n}_config0056800", "1.000000e-04"))
            groups.append(
                (f"KL_Brillouin_n{n}_config0056800_deflation", "1.000000e-10")
            )
        return self.make_set(tmp_path, "KL_half_deflation", groups)

    def plan_names(self, plan_path):
        plan = yaml.safe_load(plan_path.read_text())
        return plan, sorted(entry["new"] for entry in plan["file_renames"])

    def test_extra_text_is_shown_in_the_table(self, half_deflation_set):
        result = run_script(["-set_dir", str(half_deflation_set), "-defaults"])
        assert result.exit_code == 0, result.output
        assert "(extra text)" in result.output
        assert "(none) (2), deflation (2)" in result.output

    def test_defaults_keep_the_extra_text(self, half_deflation_set):
        result = run_script(["-set_dir", str(half_deflation_set), "-defaults"])
        assert "Keep the extra text" not in result.output
        assert "Nothing to do" in result.output

    def test_dropping_offers_the_parameter_that_tells_files_apart(
        self, half_deflation_set, tmp_path
    ):
        plan_path = tmp_path / "plan.yaml"
        # Keep constants; add nothing; drop extra text; accept EpsLanczos; keep dir
        result = run_script(
            ["-set_dir", str(half_deflation_set), "-plan_out", str(plan_path)],
            answers="\n\ndrop\ny\nn\n",
        )
        assert result.exit_code == 0, result.output
        assert "EpsLanczos tells them apart" in result.output
        plan, names = self.plan_names(plan_path)
        # "n" has no more values than EpsLanczos here, so EpsLanczos goes last
        assert names == [
            "KL_Brillouin_n1_config0056800_EpsLanczos1e-10.txt",
            "KL_Brillouin_n1_config0056800_EpsLanczos1e-4.txt",
            "KL_Brillouin_n2_config0056800_EpsLanczos1e-10.txt",
            "KL_Brillouin_n2_config0056800_EpsLanczos1e-4.txt",
        ]
        assert plan["dropped_extra_text"] == ["deflation"]
        assert plan["added_parameters"] == ["Lanczos_epsilon"]

    def test_declining_the_offer_keeps_the_extra_text(self, half_deflation_set):
        result = run_script(
            ["-set_dir", str(half_deflation_set)], answers="\n\ndrop\nn\nn\n"
        )
        assert result.exit_code == 0, result.output
        assert "Keeping the extra text." in result.output
        assert "Nothing to do" in result.output

    def test_extra_text_is_kept_when_nothing_tells_files_apart(self, tmp_path):
        groups = [
            ("KL_Brillouin_n1_config0056800", "1.000000e-04"),
            ("KL_Brillouin_n1_config0056800_deflation", "1.000000e-04"),
        ]
        set_directory = self.make_set(tmp_path, "KL_identical", groups)
        # Keep constants; drop extra text; keep dir
        result = run_script(["-set_dir", str(set_directory)], answers="\ndrop\nn\n")
        assert result.exit_code == 0, result.output
        assert "no parameter tells them apart" in result.output
        assert "Nothing to do" in result.output

    @pytest.fixture
    def all_deflation_set(self, tmp_path):
        groups = [(f"KL_Brillouin_n{n}_config0056800_deflation", None) for n in (1, 2)]
        return self.make_set(tmp_path, "KL_all_deflation", groups)

    def test_extra_text_common_to_all_files_is_simply_dropped(
        self, all_deflation_set, tmp_path
    ):
        plan_path = tmp_path / "plan.yaml"
        result = run_script(
            ["-set_dir", str(all_deflation_set), "-plan_out", str(plan_path)],
            answers="\ndrop\nn\n",
        )
        assert result.exit_code == 0, result.output
        assert "Dropped extra text: deflation" in result.output
        _, names = self.plan_names(plan_path)
        assert names == [
            "KL_Brillouin_n1_config0056800.txt",
            "KL_Brillouin_n2_config0056800.txt",
        ]

    def test_undo_restores_the_dropped_extra_text(self, all_deflation_set):
        before = snapshot(all_deflation_set)
        result = run_script(
            ["-set_dir", str(all_deflation_set), "-apply"], answers="\ndrop\nn\ny\n"
        )
        assert result.exit_code == 0, result.output
        assert "deflation" not in "".join(os.listdir(all_deflation_set))
        manifest = next(
            p for p in all_deflation_set.parent.iterdir() if "standardization" in p.name
        )
        assert yaml.safe_load(manifest.read_text())["dropped_extra_text"] == [
            "deflation"
        ]

        result = run_script(["-undo", str(manifest)], answers="y\n")
        assert result.exit_code == 0, result.output
        assert snapshot(all_deflation_set) == before


# =============================================================================
# GENERIC "SOLVER EPSILON" LINE
# =============================================================================


def sign_squared_log(order=1, solver_epsilon="1.000000e-14") -> str:
    """Non-invert KL log printing only the generic "Solver epsilon" line."""
    lines = [
        "Dslash operator is Brillouin",
        "Gauge field (raw_32) = /p/Nf0_b6p20_L24T48-APE/"
        "conf_Nf0_b6p20_L24T48_apeN1a0p72.0056800",
        "mass = 0.0",
        f"KL iters = {order}",
        f"Solver epsilon = {solver_epsilon}",
        "Done vector = 1 / 1, || Sign^2(X) - 1 ||^2 = 1.0e-10",
        "GW Diffs (per stochastic source):",
    ]
    return "".join(f" {line}\n" for line in lines)


def invert_log_with_generic_solver_epsilon() -> str:
    lines = [
        "Dslash operator is Brillouin",
        "Solver epsilon = 1.000000e-12",
        "CG done, 12 vectors in t = 10.5 sec",
    ]
    return "".join(f" {line}\n" for line in lines)


class TestGenericSolverEpsilon:
    """The generic "Solver epsilon" resolves like the processing step does."""

    def read(self, tmp_path, text, method, specifications):
        path = tmp_path / "run.txt"
        path.write_text(text)
        direct, _ = sqf.read_contents_values(str(path), specifications, method)
        return direct

    def test_non_invert_kl_records_the_mscg_epsilon(self, tmp_path, specifications):
        direct = self.read(tmp_path, sign_squared_log(), "Diagonal KL", specifications)
        assert direct["Inner_solver_epsilon"] == 1e-14
        assert "Outer_solver_epsilon" not in direct

    def test_invert_chebyshev_records_the_cg_epsilon(self, tmp_path, specifications):
        direct = self.read(
            tmp_path,
            invert_log_with_generic_solver_epsilon(),
            "Chebyshev",
            specifications,
        )
        assert direct["Outer_solver_epsilon"] == 1e-12
        assert "Inner_solver_epsilon" not in direct

    def test_unknown_method_leaves_it_unresolved(self, tmp_path, specifications):
        direct = self.read(tmp_path, sign_squared_log(), None, specifications)
        assert "Inner_solver_epsilon" not in direct

    def make_set(self, tmp_path, filename_epsilon, log_epsilon):
        set_directory = tmp_path / "KL_sign_squared"
        set_directory.mkdir()
        for n in (1, 2):
            stem = f"KL_Brillouin_EpsMSCG{filename_epsilon}_n{n}_config0056800"
            (set_directory / f"{stem}.txt").write_text(
                sign_squared_log(order=n, solver_epsilon=log_epsilon)
            )
        return set_directory

    def test_mscg_epsilon_can_be_dropped(self, tmp_path):
        set_directory = self.make_set(tmp_path, "1e-14", "1.000000e-14")
        # Drop nothing; keep the directory name
        result = run_script(["-set_dir", str(set_directory)], answers="\nn\n")
        assert result.exit_code == 0, result.output
        assert "Constants kept because" not in result.output
        assert "EpsMSCG" in result.output.split("Candidates:")[1].splitlines()[0]

    def test_disagreement_with_the_generic_line_stops(self, tmp_path):
        set_directory = self.make_set(tmp_path, "1e-12", "1.000000e-14")
        result = run_script(["-set_dir", str(set_directory), "-defaults"])
        assert result.exit_code == 1
        assert (
            "Inner_solver_epsilon is 1e-12 in the filename but 1e-14" in result.output
        )


# =============================================================================
# SET NAME CARRIED BY PROCESSED, OUTPUT AND NOTEBOOK ENTRIES
# =============================================================================


def notebook_text(*sources) -> str:
    """A notebook file, written the way Jupyter writes it."""
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": list(source)}
        for source in sources
    ]
    return json.dumps({"cells": cells, "metadata": {}, "nbformat": 4}, indent=1)


def tree_snapshot(root, skip=()):
    """{relative path: contents} of every file under root (".json" parsed)."""
    files = {}
    for directory, _, filenames in os.walk(root):
        for filename in filenames:
            path = os.path.join(directory, filename)
            relative = os.path.relpath(path, root)
            if not any(part in relative for part in skip):
                text = open(path).read()
                files[relative] = json.loads(text) if path.endswith(".json") else text
    return files


@pytest.fixture
def project_set(tmp_path):
    """
    The mixed mass set placed in a full project layout, with processed,
    output and notebook entries named after it, and a notebook of another
    set that refers to it.
    """
    set_directory = build_mixed_mass_set(tmp_path / "data_files" / "raw" / "invert")
    for parts in (
        ("data_files", "processed", "invert", "KL_demo"),
        ("data_files", "processed", "invert", "KL_demo_filtered"),
        ("data_files", "processed", "invert", "KL_demo_adjusted"),  # Other set
        ("data_files", "processed", "sign_squared_violation", "KL_demo"),
        ("output", "plots", "invert", "KL_demo"),
        ("output", "tables", "invert", "KL_demo"),
    ):
        directory = tmp_path.joinpath(*parts)
        directory.mkdir(parents=True)
        (directory / "result.csv").write_text("value\n1\n")
        if parts[1] == "processed":
            timestamps = directory / "auxiliary" / "timestamps"
            timestamps.mkdir(parents=True)
            for script in ("run_complete_pipeline", "run_validation"):
                (timestamps / f"{script}.timestamp").write_text("1797168107\n")
    plots = tmp_path / "notebooks" / "plots" / "invert"
    tables = tmp_path / "notebooks" / "tables" / "invert"
    plots.mkdir(parents=True)
    tables.mkdir(parents=True)
    (plots / "KL_demo.ipynb").write_text(
        notebook_text(
            ["# KL_demo"],
            [
                'ROOT, "data_files/processed/invert/KL_demo/"\n',
                'ROOT, "output/plots/invert/KL_demo/"\n',
                '"data_files/raw/invert/KL_demo.json"',
            ],
        )
    )
    (tables / "Combined.ipynb").write_text(
        notebook_text(
            ["# Combined"],
            [
                '"data_files/processed/invert/KL_demo_filtered/"\n',
                '"data_files/processed/invert/KL_demo_adjusted/"\n',
                '"data_files/processed/sign_squared_violation/KL_demo/"',
            ],
        )
    )
    return set_directory


class TestRewriteSetReferences:
    def rewrite(self, text, include_filtered=True, with_heading=False):
        return sqf.rewrite_set_references(
            text, "invert", "KL_demo", "KL_new", include_filtered, with_heading
        )

    @pytest.mark.parametrize(
        "text, expected",
        [
            ('"processed/invert/KL_demo/"', '"processed/invert/KL_new/"'),
            ('"raw/invert/KL_demo.json"', '"raw/invert/KL_new.json"'),
            ('"invert/KL_demo"', '"invert/KL_new"'),
            ('"invert/KL_demo_filtered/"', '"invert/KL_new_filtered/"'),
        ],
    )
    def test_references_to_the_set_are_updated(self, text, expected):
        assert self.rewrite(text) == (expected, 1)

    @pytest.mark.parametrize(
        "text",
        [
            '"processed/invert/KL_demo_adjusted/"',  # Another set
            '"processed/invert/KL_demo_filtered_old/"',
            '"processed/sign_squared_violation/KL_demo/"',  # Another program
            '"processed/no_invert/KL_demo/"',
            "# KL_demo",  # Heading, not asked for
        ],
    )
    def test_other_text_is_left_alone(self, text):
        assert self.rewrite(text) == (text, 0)

    def test_filtered_entries_of_a_separate_set_are_left_alone(self):
        text = '"invert/KL_demo_filtered/"'
        assert self.rewrite(text, include_filtered=False) == (text, 0)

    def test_heading_is_updated_on_request(self):
        text = notebook_text(["# KL_demo\n", "Text about KL_demo"])
        new_text, count = self.rewrite(text, with_heading=True)
        assert count == 1
        sources = json.loads(new_text)["cells"][0]["source"]
        assert sources == ["# KL_new\n", "Text about KL_demo"]


class TestSetNameConflicts:
    def answers(self, *names):
        return "cSW,rho,mu\ny\n" + "".join(f"{name}\n" for name in names) + "n\n"

    @pytest.mark.parametrize(
        "occupied",
        [
            ("data_files", "raw", "invert", "KL_taken"),
            ("data_files", "raw", "invert", "KL_taken.yaml"),
            ("data_files", "processed", "invert", "KL_taken"),
            ("data_files", "processed", "invert", "KL_taken_filtered"),
            ("output", "tables", "invert", "KL_taken"),
            ("notebooks", "plots", "invert", "KL_taken.ipynb"),
        ],
    )
    def test_taken_name_is_refused(self, project_set, tmp_path, occupied):
        path = tmp_path.joinpath(*occupied)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
        result = run_script(
            ["-set_dir", str(project_set)], answers=self.answers("KL_taken", "KL_free")
        )
        assert result.exit_code == 0, result.output
        assert "'KL_taken' is already taken by" in result.output
        assert str(path) in result.output
        assert "KL_free" in result.output.split("Choose another name.")[1]

    def test_name_referred_to_by_a_notebook_is_refused(self, project_set, tmp_path):
        (tmp_path / "notebooks" / "tables" / "invert" / "Other.ipynb").write_text(
            notebook_text(['"data_files/processed/invert/KL_taken/"'])
        )
        result = run_script(
            ["-set_dir", str(project_set)], answers=self.answers("KL_taken", "KL_free")
        )
        assert "(refers to 'invert/KL_taken')" in result.output

    def test_taken_suggestion_is_not_offered_as_default(
        self, project_set, tmp_path, monkeypatch
    ):
        (tmp_path / "output" / "plots" / "invert" / "KL_taken").mkdir()
        defaults = []

        def prompt(text, default=None, **_):
            defaults.append(default)
            return default

        monkeypatch.setattr(sqf.click, "confirm", lambda *a, **k: True)
        monkeypatch.setattr(sqf.click, "prompt", prompt)
        assert sqf.decide_set_directory_rename(
            str(project_set), "KL_taken", use_defaults=False
        ) == (None, None)
        assert defaults == ["KL_demo"]

    def test_filtered_entries_of_a_separate_raw_set_are_not_companions(
        self, project_set
    ):
        (project_set.parent / "KL_demo_filtered").mkdir()
        location = sqf.locate_set(str(project_set))
        assert location is not None
        companions = sqf.plan_companions(location, "KL_new", {})
        renamed = [os.path.basename(old) for old, _ in companions.renames]
        assert "KL_demo_filtered" not in renamed
        assert "KL_demo" in renamed

    def test_set_outside_the_project_layout_has_no_companions(self, mixed_mass_set):
        assert sqf.locate_set(str(mixed_mass_set)) is None


class TestPreflightCheck:
    def test_existing_target_stops_before_any_change(self, mixed_mass_set, tmp_path):
        parent = mixed_mass_set.parent
        (parent / "KL_new.yaml").write_text("stale sidecar\n")
        before = tree_snapshot(tmp_path)
        stem = f"{KL_PREFIX}_n1_config0056800"
        plan = sqf.RenamePlan(
            set_directory=str(mixed_mass_set),
            new_set_directory=str(parent / "KL_new"),
            parameters_order=[],
            kept_constants=[],
            dropped_constants=[],
            added_parameters=[],
            file_renames=[(stem + ".txt", "renamed.txt")],
            stem_renames={stem: "renamed"},
            sidecar_renames=[
                (str(parent / "KL_demo.yaml"), str(parent / "KL_new.yaml"))
            ],
        )
        logger = sqf.LoggingWrapper(str(tmp_path), "test.log", False)
        with pytest.raises(sqf.StandardizationError, match="nothing was changed"):
            sqf.apply_plan(plan, str(parent), logger)
        assert tree_snapshot(tmp_path) == before


class TestApplyAndUndoWithCompanions:
    ANSWERS = "cSW,rho,mu\ny\nKL_several_m_varying_n\ny\ny\n"
    NEW = "KL_several_m_varying_n"

    def apply(self, project_set):
        result = run_script(
            ["-set_dir", str(project_set), "-apply"], answers=self.ANSWERS
        )
        assert result.exit_code == 0, result.output
        parent = project_set.parent
        manifests = [p for p in os.listdir(parent) if "standardization" in p]
        assert len(manifests) == 1
        return parent / manifests[0]

    def test_apply_renames_companions_and_updates_notebooks(
        self, project_set, tmp_path
    ):
        manifest_path = self.apply(project_set)
        processed = tmp_path / "data_files" / "processed"
        assert sorted(os.listdir(processed / "invert")) == sorted(
            [self.NEW, f"{self.NEW}_filtered", "KL_demo_adjusted"]
        )
        assert (processed / "sign_squared_violation" / "KL_demo").is_dir()
        for kind in ("plots", "tables"):
            assert os.listdir(tmp_path / "output" / kind / "invert") == [self.NEW]
        plots = tmp_path / "notebooks" / "plots" / "invert"
        assert os.listdir(plots) == [f"{self.NEW}.ipynb"]

        sources = json.loads((plots / f"{self.NEW}.ipynb").read_text())["cells"]
        assert sources[0]["source"] == [f"# {self.NEW}"]
        assert sources[1]["source"] == [
            f'ROOT, "data_files/processed/invert/{self.NEW}/"\n',
            f'ROOT, "output/plots/invert/{self.NEW}/"\n',
            f'"data_files/raw/invert/{self.NEW}.json"',
        ]
        combined = tmp_path / "notebooks" / "tables" / "invert" / "Combined.ipynb"
        assert json.loads(combined.read_text())["cells"][1]["source"] == [
            f'"data_files/processed/invert/{self.NEW}_filtered/"\n',
            '"data_files/processed/invert/KL_demo_adjusted/"\n',
            '"data_files/processed/sign_squared_violation/KL_demo/"',
        ]

        manifest = yaml.safe_load(manifest_path.read_text())
        assert manifest["status"] == "applied"
        assert len(manifest["companions"]["renames"]) == 5
        assert sorted(
            (os.path.basename(u["path"]), u["references"], u["heading"])
            for u in manifest["notebook_reference_updates"]
        ) == [("Combined.ipynb", 1, False), (f"{self.NEW}.ipynb", 4, True)]

    def test_undo_restores_everything(self, project_set, tmp_path):
        skip = (".yaml",)  # The sidecar note and the manifest are expected
        before = tree_snapshot(tmp_path, skip)
        manifest_path = self.apply(project_set)
        assert tree_snapshot(tmp_path, skip) != before

        result = run_script(["-undo", str(manifest_path)], answers="y\n")
        assert result.exit_code == 0, result.output
        assert "Also renaming back 5" in result.output
        assert tree_snapshot(tmp_path, skip) == before

    def test_declining_companions_renames_only_the_set(self, project_set, tmp_path):
        answers = "cSW,rho,mu\ny\nKL_several_m_varying_n\nn\ny\n"
        result = run_script(["-set_dir", str(project_set), "-apply"], answers=answers)
        assert result.exit_code == 0, result.output
        assert (project_set.parent / self.NEW).is_dir()
        assert (tmp_path / "data_files" / "processed" / "invert" / "KL_demo").is_dir()
        assert "keeps the old set name" in result.output


class TestTimestampsReset:
    """Renaming the set empties its processed directories' timestamps."""

    ANSWERS = TestApplyAndUndoWithCompanions.ANSWERS
    NEW = TestApplyAndUndoWithCompanions.NEW
    STORED = "1797168107\n"

    @staticmethod
    def timestamps(directory):
        folder = directory / "auxiliary" / "timestamps"
        return {p.name: p.read_text() for p in sorted(folder.iterdir())}

    def test_dry_run_lists_them_and_changes_nothing(self, project_set, tmp_path):
        before = tree_snapshot(tmp_path)
        result = run_script(["-set_dir", str(project_set)], answers=self.ANSWERS)
        assert result.exit_code == 0, result.output
        assert "Timestamps reset" in result.output
        assert (
            f"data_files/processed/invert/{self.NEW}/auxiliary/timestamps/"
            "run_complete_pipeline.timestamp"
        ) in result.output
        assert tree_snapshot(tmp_path) == before

    def test_apply_empties_only_the_renamed_ones(self, project_set, tmp_path):
        manifest_path = TestApplyAndUndoWithCompanions().apply(project_set)
        processed = tmp_path / "data_files" / "processed"
        empty = {"run_complete_pipeline.timestamp": "", "run_validation.timestamp": ""}
        assert self.timestamps(processed / "invert" / self.NEW) == empty
        assert self.timestamps(processed / "invert" / f"{self.NEW}_filtered") == empty
        # Another set, and the same name under another program
        for other in (
            processed / "invert" / "KL_demo_adjusted",
            processed / "sign_squared_violation" / "KL_demo",
        ):
            assert set(self.timestamps(other).values()) == {self.STORED}

        manifest = yaml.safe_load(manifest_path.read_text())
        assert len(manifest["timestamps_reset"]) == 4
        assert {e["old"] for e in manifest["timestamps_reset"]} == {self.STORED}

    def test_undo_keeps_a_timestamp_written_since(self, project_set, tmp_path):
        manifest_path = TestApplyAndUndoWithCompanions().apply(project_set)
        new_run = (
            tmp_path
            / "data_files"
            / "processed"
            / "invert"
            / self.NEW
            / "auxiliary"
            / "timestamps"
            / "run_validation.timestamp"
        )
        new_run.write_text("1797999999\n")
        result = run_script(["-undo", str(manifest_path)], answers="y\n")
        assert result.exit_code == 0, result.output
        assert "Restoring 4 timestamp file(s)" in result.output
        restored = self.timestamps(
            tmp_path / "data_files" / "processed" / "invert" / "KL_demo"
        )
        assert restored == {
            "run_complete_pipeline.timestamp": self.STORED,
            "run_validation.timestamp": "1797999999\n",
        }

    def test_declining_companions_resets_nothing(self, project_set, tmp_path):
        answers = "cSW,rho,mu\ny\nKL_several_m_varying_n\nn\ny\n"
        result = run_script(["-set_dir", str(project_set), "-apply"], answers=answers)
        assert result.exit_code == 0, result.output
        processed = tmp_path / "data_files" / "processed" / "invert" / "KL_demo"
        assert set(self.timestamps(processed).values()) == {self.STORED}
