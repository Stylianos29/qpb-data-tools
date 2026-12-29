"""
create_set_metadata_file.py

Summary:
    Create or update the YAML file of a raw data files set, with the
    basics filled in from its qpb log files: the set's name, program and
    file counts, the computing resources used, and which parameters were
    varied and which kept fixed. The "purpose", which only a person can
    write, is left as TODO, and the optional "notes" and "plotting"
    sections are left commented out.

    If the gauge field paths mark the configurations as APE-smeared
    ("-APE") without stating how many iterations ("_apeN<n>a"), as the
    MILC ones do, a "gauge_configurations" section is added with
    "initial_APE_iterations: null  # TODO", for the processing stage.
    --update adds it to an existing YAML file that lacks it, and never
    changes one that is there, since it is filled in by hand.

    The file goes beside the set's directory, with the same name:

        data_files/raw/<program>/<set_name>/        (the set)
        data_files/raw/<program>/<set_name>.yaml    (its YAML file)

    which is where the pipeline looks for it.

    The "files", "resources" and "parameters" sections are read from the
    log files; --update rewrites just these in an existing YAML file and
    keeps everything else as written. If one of them holds something
    the script would not write (a comment, or a key of its own), the
    file is left unchanged and the difference shown; --force applies it
    anyway.

    The "resources" section reads these log lines, which the job script
    prints (only "Processes" and "Threads per process" come from qpb):

        Cluster: <cluster name>
        Partition: <partition>
        Number of nodes: <N>

Input:
    Required:
        - set_directory: The raw data files set directory (.txt logs)
    Optional:
        - output_file: Where to write instead of beside the set
        - max_listed_values: Above this many values, a varied parameter
          is given as its count and range instead of a list
        - update: Rewrite the sections read from the log files in an
          existing YAML file (creating it if missing or empty)
        - skip_existing: Leave a non-empty YAML file as it is
        - force: Overwrite a non-empty YAML file; with --update, apply
          the update even to hand-edited sections
        - dry_run: Print what would be written (a diff, with --update)

    A missing or empty YAML file is always written. A non-empty one is
    an error unless --update, --skip_existing or --force is given.

Usage:
    python create_set_metadata_file.py -i <raw_set_directory> [--update] [--dry_run]
"""

import datetime
import difflib
import glob
import json
import math
import os
import re
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import click
import yaml

from library import parsing
from library.constants.domain import TUNABLE_PARAMETER_NAMES_LIST
from library.utils.set_metadata import (
    GAUGE_CONFIGURATIONS_SECTION,
    INITIAL_APE_ITERATIONS_KEY,
)

SCRIPT_NAME = os.path.basename(__file__)

# Parameters listed under "parameters", in this order: the tunable
# ones, plus a few the logs record that describe the set too. Run
# settings are left out ("resources" has the computing ones).
NOT_LISTED_PARAMETERS = {
    "Main_program_type",  # Given as "program" instead
    "MPI_geometry",
    "Threads_per_process",
    "Additional_text",
}
# Parsed parameters missing from TUNABLE_PARAMETER_NAMES_LIST, listed
# next to the tunable one they go with
EXTRA_PARAMETERS_BEFORE = {"Configuration_label": ["Lattice_geometry"]}
EXTRA_PARAMETERS_AFTER = {
    "APE_iterations": ["Initial_APE_iterations"],
    "Configuration_label": ["Gauge_shifts"],
    "Zolotarev_order": ["Neuberger_order"],
    "Solver_type": ["Generic_solver_epsilon"],  # Processing renames it
}

# Rational_order repeats the method-specific order parsed alongside it
METHOD_SPECIFIC_ORDERS = {
    "KL_diagonal_order",
    "Zolotarev_order",
    "Neuberger_order",
    "Number_of_Chebyshev_terms",
}

# Job script lines read here only, not by the parsing stage: kept out
# of the parsed parameters so they cannot affect processing.
JOB_SCRIPT_LINE_PATTERNS = {
    "Cluster_name": (re.compile(r"^\s*Cluster:\s*(.+?)\s*$"), str),
    "Number_of_nodes": (re.compile(r"^\s*Number of nodes:\s*(\d+)\s*$"), int),
}

# "resources" keys and the log values they come from
RESOURCES_KEYS = (
    "cluster",
    "partition",
    "nodes",
    "mpi_geometry",
    "mpi_processes",
    "threads_per_process",
)

STATUS_VALUES = "planning | running | completed | failed | archived"

# Top-level sections read from the log files, which --update rewrites
GENERATED_SECTIONS = ("files", "resources", "parameters")
GENERATED_COMMENT = "# Read from the qpb log files (rewritten by --update)"


# =============================================================================
# READING THE LOG FILES
# =============================================================================


def listed_parameter_order() -> List[str]:
    """Parameter names in the order they are listed in the YAML."""
    order = []
    for name in TUNABLE_PARAMETER_NAMES_LIST:
        if name in NOT_LISTED_PARAMETERS:
            continue
        order.extend(EXTRA_PARAMETERS_BEFORE.get(name, []))
        order.append(name)
        order.extend(EXTRA_PARAMETERS_AFTER.get(name, []))
    return order


def parse_log_files(set_directory: str) -> List[Dict[str, Any]]:
    """
    Read the scalar parameters of every .txt log file of the set, as
    the parsing stage does (file contents first, then the filename for
    anything the contents lack), plus the job script lines of
    JOB_SCRIPT_LINE_PATTERNS.
    """
    rows = []
    for path in sorted(glob.glob(os.path.join(set_directory, "*.txt"))):
        with open(path) as file:
            lines = file.readlines()
        parameters = parsing.extract_scalar_parameters_from_file_contents(lines)
        filename_parameters = parsing.extract_scalar_parameters_from_filename(
            os.path.basename(path)
        )
        for name, value in filename_parameters.items():
            parameters.setdefault(name, value)
        for name, (pattern, convert) in JOB_SCRIPT_LINE_PATTERNS.items():
            for line in lines:
                match = pattern.match(line)
                if match:
                    parameters[name] = convert(match.group(1))
                    break
        rows.append(parameters)
    return rows


def count_files(set_directory: str) -> Counter:
    """Count the set's files by extension."""
    return Counter(
        os.path.splitext(name)[1] or "(none)"
        for name in os.listdir(set_directory)
        if os.path.isfile(os.path.join(set_directory, name))
    )


def _mpi_geometry(value) -> Optional[Tuple[int, ...]]:
    """'(1, 8, 8, 4)' -> (1, 8, 8, 4); None if missing or malformed."""
    if value is None:
        return None
    numbers = re.findall(r"\d+", str(value))
    return tuple(int(n) for n in numbers) if numbers else None


def resources_values(row: Dict[str, Any]) -> Dict[str, Any]:
    """The "resources" values of one log file (None where unknown)."""
    geometry = _mpi_geometry(row.get("MPI_geometry"))
    return {
        "cluster": row.get("Cluster_name"),
        "partition": row.get("Cluster_partition"),
        "nodes": row.get("Number_of_nodes"),
        "mpi_geometry": geometry,
        "mpi_processes": math.prod(geometry) if geometry else None,
        "threads_per_process": row.get("Threads_per_process"),
    }


# =============================================================================
# FORMATTING VALUES
# =============================================================================


def _sort_key(value):
    """Sort numbers (and numeric strings, e.g. config labels) by value."""
    if value is None:
        return (2, 0, "")
    try:
        return (0, float(value), str(value))
    except (TypeError, ValueError):
        return (1, 0, str(value))


def _yaml_value(value) -> str:
    """
    One value as YAML flow text. Strings are always double-quoted (as
    JSON strings, which YAML reads as such), so that e.g. configuration
    labels look alike whether or not PyYAML would have to quote them.
    """
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_yaml_value(v) for v in value) + "]"
    # Dump inside a list to avoid the "..." document end marker
    return yaml.safe_dump([value], default_flow_style=True, width=1000).strip()[1:-1]


def _values_text(values: List[Any], max_listed_values: int) -> str:
    """
    Several values as YAML flow text: the list of values, or for many
    values their count and, if numeric, their range.
    """
    if len(values) <= max_listed_values:
        return "[" + ", ".join(_yaml_value(v) for v in values) + "]"
    if all(_sort_key(v)[0] == 0 for v in values):
        return (
            f"{{count: {len(values)}, range: "
            f"[{_yaml_value(values[0])}, {_yaml_value(values[-1])}]}}"
        )
    return f"{{count: {len(values)}}}"  # A range of text would mean nothing


def _distinct(values) -> List[Any]:
    return sorted(set(values), key=_sort_key)


def classify_parameters(
    rows: List[Dict[str, Any]], max_listed_values: int
) -> Dict[str, Dict[str, str]]:
    """
    Split the listed parameters into fixed and varied ones, each given
    as YAML flow text (see _values_text for varied ones).
    """
    present = {name for row in rows for name in row}
    if present & METHOD_SPECIFIC_ORDERS:
        present.discard("Rational_order")

    fixed, varied = {}, {}
    for name in listed_parameter_order():
        if name not in present:
            continue
        # A file missing the parameter counts as a value (null)
        values = _distinct(row.get(name) for row in rows)
        if len(values) == 1:
            fixed[name] = _yaml_value(values[0])
        else:
            varied[name] = _values_text(values, max_listed_values)
    return {"varied": varied, "fixed": fixed}


def summarize_resources(
    rows: List[Dict[str, Any]], max_listed_values: int
) -> Dict[str, str]:
    """
    The "resources" entries as YAML flow text: one value where all log
    files agree (null if none records it), otherwise their values.
    """
    per_file = [resources_values(row) for row in rows]
    summary = {}
    for key in RESOURCES_KEYS:
        values = _distinct(entry[key] for entry in per_file)
        if len(values) == 1:
            summary[key] = _yaml_value(values[0])
        else:
            summary[key] = _values_text(values, max_listed_values)
    return summary


# =============================================================================
# BUILDING THE YAML TEXT
# =============================================================================


def needs_initial_APE_iterations(rows: List[Dict[str, Any]]) -> bool:
    """
    Whether some log file's gauge field path marks the configurations as
    APE-smeared without stating how many iterations, so that only the
    YAML file can tell.
    """
    return any(
        row.get("Gauge_field_APE_smeared") is True
        and row.get("Initial_APE_iterations") is None
        for row in rows
    )


def gauge_configurations_lines() -> List[str]:
    """The "gauge_configurations" section, to be filled in by hand."""
    return [
        "# APE smearing iterations already applied to the gauge",
        '# configurations: their paths end in "-APE" but do not say how many.',
        "# Read by the processing stage; while null, APE_iterations is left",
        "# missing.",
        f"{GAUGE_CONFIGURATIONS_SECTION}:",
        f"  {INITIAL_APE_ITERATIONS_KEY}: null  # TODO",
    ]


def add_gauge_configurations_section(text: str, rows: List[Dict[str, Any]]) -> str:
    """
    Add the "gauge_configurations" section to a YAML file's text, after
    "parameters", if the log files need it and the text lacks it.
    Otherwise return the text unchanged.
    """
    lines = text.splitlines()
    if not needs_initial_APE_iterations(rows) or _section_span(
        lines, GAUGE_CONFIGURATIONS_SECTION
    ):
        return text

    span = _section_span(lines, "parameters")
    after = span[1] if span is not None else len(lines)
    insertion = ["", *gauge_configurations_lines()]
    if after < len(lines) and lines[after].strip():
        insertion.append("")
    lines[after:after] = insertion

    ending = "\n" if text.endswith("\n") or not text else ""
    return "\n".join(lines) + ending


def generated_sections(
    rows: List[Dict[str, Any]], file_counts: Counter, max_listed_values: int
) -> Dict[str, List[str]]:
    """The lines of each section read from the log files, by name."""
    parameters = classify_parameters(rows, max_listed_values)
    resources = summarize_resources(rows, max_listed_values)

    def mapping(entries: Dict[str, str], indent: str) -> List[str]:
        if not entries:
            return [f"{indent}{{}}"]
        return [f"{indent}{name}: {value}" for name, value in entries.items()]

    return {
        "files": [
            "files:",
            *[
                f'  "{extension}": {count}'
                for extension, count in sorted(file_counts.items())
            ],
        ],
        "resources": ["resources:", *mapping(resources, "  ")],
        "parameters": [
            "parameters:",
            "  varied:",
            *mapping(parameters["varied"], "    "),
            "  fixed:",
            *mapping(parameters["fixed"], "    "),
        ],
    }


def build_yaml_text(
    set_directory: str,
    rows: List[Dict[str, Any]],
    file_counts: Counter,
    max_listed_values: int,
) -> str:
    """A new YAML file's text, laid out like the experiment template."""
    set_name = os.path.basename(os.path.normpath(set_directory))
    program = os.path.basename(os.path.dirname(os.path.normpath(set_directory)))
    today = datetime.date.today().isoformat()
    sections = generated_sections(rows, file_counts, max_listed_values)

    lines = [
        f"# Experiment log of the {set_name} data files set.",
        f"# Created by {SCRIPT_NAME} on {today} from its {len(rows)} qpb log",
        "# files: fill in the TODO fields.",
        "",
        "experiment:",
        f"  name: {_yaml_value(set_name)}",
        f'  created: "{today}"',
        f'  status: "running"  # {STATUS_VALUES}',
        f"  program: {_yaml_value(program)}",
        "",
        GENERATED_COMMENT,
        *sections["files"],
        "",
        GENERATED_COMMENT,
        *sections["resources"],
        "",
        "# Why did I do this?",
        "purpose: |",
        "  TODO",
        "",
        "# Optional: anything the log files don't show (reasons for choices,",
        "# problems, exclusions).",
        "# notes: |",
        "#   ...",
        "",
        GENERATED_COMMENT,
        *sections["parameters"],
        "",
        *(
            [*gauge_configurations_lines(), ""]
            if needs_initial_APE_iterations(rows)
            else []
        ),
        "# Optional: settings the pipeline reads. Parameters to leave out of",
        "# (or put back into) plot titles, on top of the shared and per-stage",
        "# defaults. Use column names, as in TITLE_LABELS_BY_COLUMN_NAME.",
        "# plotting:",
        "#   title:",
        "#     exclude: []",
        "#     include: []",
    ]
    return "\n".join(lines) + "\n"


# =============================================================================
# UPDATING AN EXISTING YAML FILE
# =============================================================================


def _section_span(lines: List[str], key: str) -> Optional[Tuple[int, int]]:
    """
    (start, end) line indices of a top-level section: its "key:" line
    and the indented or blank lines after it, without trailing blanks.
    """
    start = next(
        (
            i
            for i, line in enumerate(lines)
            if re.match(rf"{re.escape(key)}:(\s|$)", line)
        ),
        None,
    )
    if start is None:
        return None
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or lines[end][0] in " \t"):
        end += 1
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1
    return start, end


def _hand_edited(section: List[str], name: str) -> bool:
    """
    Whether an existing section holds anything the script would not
    write there: a comment, a key that is not one of its own (e.g. a
    hand-written "kernel: KL_Standard" under "parameters"), or deeper
    nesting. Unfilled template placeholders ("{{ ... }}") do not count.
    """
    allowed = {
        "files": [None],  # "files:", then '  ".ext": count'
        "resources": [set(RESOURCES_KEYS)],
        "parameters": [{"varied", "fixed"}, set(listed_parameter_order())],
    }[name]
    for line in section[1:]:
        if not line.strip() or "{{" in line:
            continue
        if line.lstrip().startswith("#") or " #" in line:
            return True
        match = re.match(r"( +)(\"[^\"]*\"|[^\s:]+):", line)
        if (
            not match
            or len(match.group(1)) % 2
            or len(match.group(1)) // 2 > len(allowed)
        ):
            return True
        level = len(match.group(1)) // 2 - 1
        key = match.group(2)
        if allowed[level] is None:
            if not re.fullmatch(r'"(\.[^"]*|\(none\))"', key):
                return True
        elif key not in allowed[level]:
            return True
    return False


def update_yaml_text(
    text: str, sections: Dict[str, List[str]]
) -> Tuple[str, List[str]]:
    """
    Replace the generated sections in an existing YAML file's text,
    keeping every other line as it is. A missing section is added: files
    and resources after "experiment", parameters after "notes" (called
    "method" in older files) or else "purpose".

    Returns:
        The new text and the names of hand-edited sections that were
        replaced (see _hand_edited).
    """
    lines = text.splitlines()
    hand_edited = []

    for name in GENERATED_SECTIONS:
        span = _section_span(lines, name)
        if span is not None:
            start, end = span
            if _hand_edited(lines[start:end], name):
                hand_edited.append(name)
            lines[start:end] = sections[name]
            continue

        anchor = {"files": ["experiment"], "resources": ["files", "experiment"]}.get(
            name,
            ["notes", "method", "purpose", "resources", "files", "experiment"],
        )
        spans = [_section_span(lines, key) for key in anchor]
        after = next((span[1] for span in spans if span is not None), len(lines))
        insertion = ["", GENERATED_COMMENT, *sections[name]]
        if after < len(lines) and lines[after].strip():
            insertion.append("")
        lines[after:after] = insertion

    ending = "\n" if text.endswith("\n") else ""
    return "\n".join(lines) + ending, hand_edited


def _diff(old: str, new: str, path: str) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"{path} (current)",
            tofile=f"{path} (updated)",
        )
    )


def _is_valid_yaml(text: str) -> bool:
    try:
        yaml.safe_load(text)
        return True
    except yaml.YAMLError:
        return False


# =============================================================================
# COMMAND LINE
# =============================================================================


@click.command()
@click.option(
    "-i",
    "--set_directory",
    required=True,
    type=click.Path(exists=True, file_okay=False),
    help="Raw data files set directory containing the qpb .txt log files.",
)
@click.option(
    "-o",
    "--output_file",
    default=None,
    type=click.Path(dir_okay=False),
    help="YAML file to write. Default: <set_directory>.yaml beside the set.",
)
@click.option(
    "-max_values",
    "--max_listed_values",
    default=10,
    show_default=True,
    type=click.IntRange(min=1),
    help="Above this many values, give a varied value's count and range.",
)
@click.option(
    "--update",
    is_flag=True,
    default=False,
    help=(
        "Rewrite the sections read from the log files (files, resources, "
        "parameters) in an existing YAML file, keeping the rest."
    ),
)
@click.option(
    "--skip_existing",
    is_flag=True,
    default=False,
    help="Leave a non-empty YAML file as it is and exit successfully.",
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help=(
        "Overwrite a non-empty YAML file; with --update, also rewrite "
        "hand-edited sections."
    ),
)
@click.option(
    "--dry_run",
    is_flag=True,
    default=False,
    help="Print what would be written (a diff, with --update) and write nothing.",
)
def main(
    set_directory: str,
    output_file: Optional[str],
    max_listed_values: int,
    update: bool,
    skip_existing: bool,
    force: bool,
    dry_run: bool,
) -> None:
    """Create or update a data files set's YAML file from its qpb log files."""
    if skip_existing and (force or update):
        raise click.UsageError("--skip_existing excludes --force and --update")

    set_directory = os.path.abspath(set_directory)
    if output_file is None:
        output_file = os.path.normpath(set_directory) + ".yaml"

    existing_text = ""
    if os.path.isfile(output_file):
        with open(output_file) as file:
            existing_text = file.read()
    exists = bool(existing_text.strip())

    if exists and skip_existing:
        click.echo(f"Set YAML file already exists, left as is: {output_file}")
        return
    if exists and not (update or force or dry_run):
        click.echo(
            f"ERROR: {output_file} already has content; use --update to "
            "rewrite the sections read from the log files, --force to "
            "overwrite it, or --dry_run to see what would be written",
            err=True,
        )
        sys.exit(1)

    rows = parse_log_files(set_directory)
    if not rows:
        click.echo(f"ERROR: no .txt log files in {set_directory}", err=True)
        sys.exit(1)
    file_counts = count_files(set_directory)

    # A new file (or a full overwrite)
    if not exists or (force and not update):
        text = build_yaml_text(set_directory, rows, file_counts, max_listed_values)
        yaml.safe_load(text)  # It must be valid YAML
        if dry_run:
            click.echo(text, nl=False)
            return
        with open(output_file, "w") as file:
            file.write(text)
        click.echo(f"Created set YAML file: {output_file}")
        return

    # An update of the sections read from the log files
    sections = generated_sections(rows, file_counts, max_listed_values)
    new_text, hand_edited = update_yaml_text(existing_text, sections)
    new_text = add_gauge_configurations_section(new_text, rows)
    if new_text == existing_text:
        click.echo(f"Set YAML file up to date: {output_file}")
        return

    diff = _diff(existing_text, new_text, output_file)
    if dry_run:
        click.echo(diff, nl=False)
        if hand_edited and not force:
            click.echo(
                f"NOTE: without --force, {output_file} would be left unchanged: "
                f"its {', '.join(hand_edited)} section(s) hold text the script "
                "would not write.",
                err=True,
            )
        return
    if hand_edited and not force:
        click.echo(diff, nl=False)
        click.echo(
            f"WARNING: {output_file} left unchanged: its {', '.join(hand_edited)} "
            "section(s) hold text the script would not write (see the diff "
            "above). Edit them by hand, or rerun with --update --force to "
            "apply this diff.",
            err=True,
        )
        return
    if not _is_valid_yaml(new_text):
        click.echo(diff, nl=False)
        click.echo(
            f"WARNING: {output_file} left unchanged: the updated file would "
            "not be valid YAML (other sections of it do not parse).",
            err=True,
        )
        return

    with open(output_file, "w") as file:
        file.write(new_text)
    click.echo(diff, nl=False)
    click.echo(f"Updated set YAML file: {output_file}")


if __name__ == "__main__":
    main()
