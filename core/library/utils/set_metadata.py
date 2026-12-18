"""
Per-set settings read from a data files set's YAML file.

Every raw data files set may have a YAML file beside its directory,
with the same name:

    data_files/raw/<program>/<set_name>/        (the raw data files)
    data_files/raw/<program>/<set_name>.yaml    (the set's YAML file)

That file is mostly an experiment log written for people (purpose,
method, results). Its optional "plotting" section holds settings the
pipeline reads. For now this is the parameters to leave out of, or put
back into, plot titles:

    plotting:
      title:
        exclude:      # added to the default and per-stage exclusions
          - Lanczos_epsilon
        include:      # shown even if a default or stage excludes it
          - Solver_type

Both lists are optional and hold column names, as used in
TITLE_LABELS_BY_COLUMN_NAME.

Its optional "gauge_configurations" section states what the qpb log
files cannot, about the gauge configurations of the set. For now this is
the number of APE smearing iterations already applied to them, which the
processing stage uses when the gauge field path does not state it (e.g.
MILC paths ending in "-APE", with no "_apeN<n>a" token):

    gauge_configurations:
      initial_APE_iterations: 1     # null: not known yet

The pipeline's processing and visualization scripts read processed
files from data_files/processed/<program>/<set_name>/, so the YAML file
is found from the path of any of them. A script can be given another
YAML file explicitly instead.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, FrozenSet, List, Optional, Tuple, Union

import yaml

from library.constants.domain import TUNABLE_PARAMETER_NAMES_LIST
from library.constants.labels import TITLE_LABELS_BY_COLUMN_NAME
from library.constants.paths import (
    PROCESSED_DATA_FILES_DIRECTORY,
    RAW_DATA_FILES_DIRECTORY,
)
from library.constants.visualization import DEFAULT_TITLE_EXCLUDED_PARAMETERS

PathLike = Union[str, Path]

PLOTTING_SECTION = "plotting"
TITLE_SECTION = "title"
TITLE_KEYS = ("exclude", "include")
GAUGE_CONFIGURATIONS_SECTION = "gauge_configurations"
INITIAL_APE_ITERATIONS_KEY = "initial_APE_iterations"
GAUGE_CONFIGURATIONS_KEYS = (INITIAL_APE_ITERATIONS_KEY,)


def log_warnings(logger, warnings) -> None:
    """
    Log each warning and print it to stderr once, so that it is seen
    even when logging goes only to a file, or nowhere.
    """
    # A logger with no handlers (file and console logging both off)
    # would have Python print the warning itself, so log it only to
    # an actual destination and always print it once.
    inner_logger = getattr(logger, "logger", logger)
    has_handlers = getattr(inner_logger, "hasHandlers", lambda: True)()
    for message in warnings:
        if has_handlers:
            logger.warning(message)
        print(f"WARNING: {message}", file=sys.stderr)


@dataclass(frozen=True)
class TitleOverrides:
    """
    Title parameter overrides requested by a set's YAML file.

    Attributes:
        exclude: Parameters to leave out of titles, beyond the default
            and per-stage exclusions.
        include: Parameters to keep in titles even if a default or
            per-stage list excludes them.
        source: The YAML file they came from, or None if none was used.
        warnings: Problems worth telling the user about, that did not
            stop the YAML file from being used (e.g. an unknown name).
    """

    exclude: FrozenSet[str] = frozenset()
    include: FrozenSet[str] = frozenset()
    source: Optional[Path] = None
    warnings: Tuple[str, ...] = ()

    def log(self, logger) -> None:
        """
        Log where the overrides came from and what they are, and print
        any warnings, so that a typo in the YAML file gets noticed.
        """
        if self.source is None:
            logger.info("No set YAML file found: default plot title exclusions")
        else:
            logger.info(
                f"Plot title overrides from {self.source}: "
                f"exclude {sorted(self.exclude)}, include {sorted(self.include)}"
            )
        log_warnings(logger, self.warnings)


@dataclass(frozen=True)
class GaugeConfigurationSettings:
    """
    What a set's YAML file states about its gauge configurations.

    Attributes:
        initial_APE_iterations: APE smearing iterations already applied
            to the configurations, or None if not stated.
        source: The YAML file they came from, or None if none was used.
        warnings: Problems worth telling the user about, that did not
            stop the YAML file from being used.
    """

    initial_APE_iterations: Optional[int] = None
    source: Optional[Path] = None
    warnings: Tuple[str, ...] = ()

    def log(self, logger) -> None:
        """Log where the settings came from, and any warnings."""
        if self.source is None:
            logger.info("No set YAML file found: no gauge configuration settings")
        else:
            logger.info(
                f"Gauge configuration settings from {self.source}: "
                f"{INITIAL_APE_ITERATIONS_KEY} = {self.initial_APE_iterations}"
            )
        log_warnings(logger, self.warnings)


def find_set_metadata_file(data_file_path: PathLike) -> Optional[Path]:
    """
    Find the YAML file of the set a processed data file belongs to.

    Args:
        data_file_path: Any file inside
            data_files/processed/<program>/<set_name>/, at any depth.

    Returns:
        data_files/raw/<program>/<set_name>.yaml if the path lies in the
        processed data files directory and that YAML file exists,
        otherwise None.
    """
    processed_root = Path(PROCESSED_DATA_FILES_DIRECTORY).resolve()
    try:
        relative = Path(data_file_path).resolve().relative_to(processed_root)
    except ValueError:
        return None

    # Need at least <program>/<set_name>/<file>
    if len(relative.parts) < 3:
        return None

    program, set_name = relative.parts[:2]
    yaml_path = Path(RAW_DATA_FILES_DIRECTORY) / program / f"{set_name}.yaml"
    return yaml_path if yaml_path.is_file() else None


def load_title_overrides(
    data_file_path: Optional[PathLike] = None,
    set_metadata_file: Optional[PathLike] = None,
) -> TitleOverrides:
    """
    Read the plot title overrides of a data files set.

    The YAML file is set_metadata_file if given, otherwise the one found
    from data_file_path (see find_set_metadata_file). No YAML file, or
    one without a "plotting: title:" section, means no overrides.

    A YAML file found by convention is mostly a log for people, so if it
    does not parse (e.g. an unfilled template) it is skipped with a
    warning. One given explicitly must parse. In both cases a malformed
    "plotting: title:" section is an error.

    Args:
        data_file_path: A processed data file of the set.
        set_metadata_file: A YAML file to use instead of looking it up.

    Returns:
        The TitleOverrides to apply.

    Raises:
        ValueError: If the "plotting: title:" section is malformed, or
            an explicitly given YAML file cannot be read.
    """
    yaml_path, content, error = _read_set_metadata_file(
        data_file_path, set_metadata_file
    )
    if yaml_path is None:
        return TitleOverrides()
    if error is not None:
        return TitleOverrides(
            warnings=(
                f"Set YAML file {yaml_path} could not be read, so no plot "
                f"title overrides were applied: {error}",
            )
        )

    title_section = _title_section(content, yaml_path)
    warnings: List[str] = []

    unknown_keys = sorted(set(title_section) - set(TITLE_KEYS))
    if unknown_keys:
        warnings.append(
            f"{yaml_path}: ignored unknown key(s) {unknown_keys} under "
            f"'{PLOTTING_SECTION}: {TITLE_SECTION}:'; expected {list(TITLE_KEYS)}"
        )

    exclude = _parameter_names(title_section, "exclude", yaml_path)
    include = _parameter_names(title_section, "include", yaml_path)

    both = sorted(exclude & include)
    if both:
        raise ValueError(
            f"{yaml_path}: parameter(s) {both} are both excluded from and "
            f"included in plot titles"
        )

    known = (
        set(TITLE_LABELS_BY_COLUMN_NAME)
        | set(TUNABLE_PARAMETER_NAMES_LIST)
        | set(DEFAULT_TITLE_EXCLUDED_PARAMETERS)
    )
    unknown_names = sorted((exclude | include) - known)
    if unknown_names:
        warnings.append(
            f"{yaml_path}: unknown parameter name(s) {unknown_names} in "
            f"'{PLOTTING_SECTION}: {TITLE_SECTION}:'; check the spelling "
            f"against TITLE_LABELS_BY_COLUMN_NAME"
        )

    return TitleOverrides(
        exclude=exclude,
        include=include,
        source=yaml_path,
        warnings=tuple(warnings),
    )


def load_gauge_configuration_settings(
    data_file_path: Optional[PathLike] = None,
    set_metadata_file: Optional[PathLike] = None,
) -> GaugeConfigurationSettings:
    """
    Read the "gauge_configurations" section of a data files set's YAML
    file.

    The YAML file is found as in load_title_overrides, and a missing
    file or section means nothing is stated. A null value (e.g. the
    placeholder create_set_metadata_file.py writes) means the same.

    Args:
        data_file_path: A processed data file of the set.
        set_metadata_file: A YAML file to use instead of looking it up.

    Returns:
        The GaugeConfigurationSettings stated in the YAML file.

    Raises:
        ValueError: If the "gauge_configurations" section is malformed,
            or an explicitly given YAML file cannot be read.
    """
    yaml_path, content, error = _read_set_metadata_file(
        data_file_path, set_metadata_file
    )
    if yaml_path is None:
        return GaugeConfigurationSettings()
    if error is not None:
        return GaugeConfigurationSettings(
            warnings=(
                f"Set YAML file {yaml_path} could not be read, so no gauge "
                f"configuration settings were applied: {error}",
            )
        )

    section = (
        content.get(GAUGE_CONFIGURATIONS_SECTION) if isinstance(content, dict) else None
    )
    if section is None:
        return GaugeConfigurationSettings(source=yaml_path)
    if not isinstance(section, dict):
        raise ValueError(
            f"{yaml_path}: '{GAUGE_CONFIGURATIONS_SECTION}' must be a mapping"
        )

    warnings: List[str] = []
    unknown_keys = sorted(set(section) - set(GAUGE_CONFIGURATIONS_KEYS))
    if unknown_keys:
        warnings.append(
            f"{yaml_path}: ignored unknown key(s) {unknown_keys} under "
            f"'{GAUGE_CONFIGURATIONS_SECTION}:'; expected "
            f"{list(GAUGE_CONFIGURATIONS_KEYS)}"
        )

    initial_APE_iterations = section.get(INITIAL_APE_ITERATIONS_KEY)
    if initial_APE_iterations is not None and (
        isinstance(initial_APE_iterations, bool)
        or not isinstance(initial_APE_iterations, int)
        or initial_APE_iterations < 0
    ):
        raise ValueError(
            f"{yaml_path}: '{GAUGE_CONFIGURATIONS_SECTION}: "
            f"{INITIAL_APE_ITERATIONS_KEY}' must be a non-negative integer "
            f"(or null if not known), not {initial_APE_iterations!r}"
        )

    return GaugeConfigurationSettings(
        initial_APE_iterations=initial_APE_iterations,
        source=yaml_path,
        warnings=tuple(warnings),
    )


def _read_set_metadata_file(
    data_file_path: Optional[PathLike],
    set_metadata_file: Optional[PathLike],
) -> Tuple[Optional[Path], Any, Optional[Exception]]:
    """
    Find and parse a set's YAML file: set_metadata_file if given,
    otherwise the one found from data_file_path.

    Returns:
        (yaml_path, content, error): yaml_path is None if there is no
        YAML file; error is set if one found by convention could not be
        read or parsed (content is then None).

    Raises:
        ValueError: If an explicitly given YAML file cannot be read or
            parsed.
    """
    if set_metadata_file is not None:
        yaml_path = Path(set_metadata_file)
        explicit = True
    elif data_file_path is not None:
        yaml_path = find_set_metadata_file(data_file_path)
        explicit = False
    else:
        yaml_path = None

    if yaml_path is None:
        return None, None, None

    try:
        with open(yaml_path) as file:
            return yaml_path, yaml.safe_load(file), None
    except (OSError, yaml.YAMLError) as error:
        if explicit:
            raise ValueError(f"Cannot read set YAML file {yaml_path}: {error}")
        return yaml_path, None, error


def _title_section(content, yaml_path: Path) -> dict:
    """Return the "plotting: title:" mapping, or {} if there is none."""
    if content is None:  # Empty file
        return {}
    if not isinstance(content, dict):
        # Not ours to judge the rest of the file; there is no section
        return {}

    plotting = content.get(PLOTTING_SECTION)
    if plotting is None:
        return {}
    if not isinstance(plotting, dict):
        raise ValueError(f"{yaml_path}: '{PLOTTING_SECTION}' must be a mapping")

    title = plotting.get(TITLE_SECTION)
    if title is None:
        return {}
    if not isinstance(title, dict):
        raise ValueError(
            f"{yaml_path}: '{PLOTTING_SECTION}: {TITLE_SECTION}' must be a mapping"
        )
    return title


def _parameter_names(title_section: dict, key: str, yaml_path: Path) -> FrozenSet[str]:
    """Return the list under key as a set of names ({} if missing)."""
    names = title_section.get(key)
    if names is None:
        return frozenset()
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError(
            f"{yaml_path}: '{PLOTTING_SECTION}: {TITLE_SECTION}: {key}' must be "
            f"a list of parameter names"
        )
    return frozenset(name.strip() for name in names)
