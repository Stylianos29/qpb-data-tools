"""
Unit tests for file contents parameter extraction.

This module tests the extraction of scalar parameters from qpb log file
contents, focusing on the "Conf shifts" line that supplies the
Gauge_shifts parameter.
"""

from unittest.mock import Mock

from library.parsing.filename_parser import extract_scalar_parameters_from_filename
from library.parsing.file_contents_parser import (
    extract_array_parameters_from_file_contents,
    extract_scalar_parameters_from_file_contents,
)


# ==============================================================================
# FIXTURES
# ==============================================================================


def _log_header(conf_shifts_line=None):
    """
    Build a minimal qpb log header, optionally with a "Conf shifts" line.

    Args:
        - conf_shifts_line (str): Full line to insert, including its line
          terminator. If None, no "Conf shifts" line is included.

    Returns:
        List of lines as produced by file.readlines()
    """
    lines = [
        " Partition: dc\n",
        " (Lt, Lz, Ly, Lx) = (48,24,24,24)\n",
        " APE iterations = 0\n",
    ]
    if conf_shifts_line is not None:
        lines.append(conf_shifts_line)
    lines.append(" BC in time = 1\n")

    return lines


# ==============================================================================
# TESTS: SUCCESSFUL EXTRACTION
# ==============================================================================


class TestGaugeShiftsExtraction:
    """Test extraction of the Gauge_shifts parameter."""

    def test_nonzero_shifts(self):
        """Values are stored verbatim, exactly as written in the file."""
        file_contents = _log_header(" Conf shifts = 14 7 6 2\n")

        extracted_values = extract_scalar_parameters_from_file_contents(file_contents)

        assert extracted_values["Gauge_shifts"] == "14 7 6 2"

    def test_zero_shifts(self):
        """All-zero shifts are extracted rather than treated as absent."""
        file_contents = _log_header(" Conf shifts = 0 0 0 0\n")

        extracted_values = extract_scalar_parameters_from_file_contents(file_contents)

        assert extracted_values["Gauge_shifts"] == "0 0 0 0"

    def test_carriage_return_line_ending(self):
        """Windows-style line endings do not leak into the stored value."""
        file_contents = _log_header(" Conf shifts = 0 0 0 0\r\n")

        extracted_values = extract_scalar_parameters_from_file_contents(file_contents)

        assert extracted_values["Gauge_shifts"] == "0 0 0 0"

    def test_multidigit_shifts(self):
        """Shifts of more than one digit each are extracted intact."""
        file_contents = _log_header(" Conf shifts = 40 8 10 16\n")

        extracted_values = extract_scalar_parameters_from_file_contents(file_contents)

        assert extracted_values["Gauge_shifts"] == "40 8 10 16"


# ==============================================================================
# TESTS: MISSING OR MALFORMED INPUT
# ==============================================================================


class TestGaugeShiftsOmission:
    """Test that invalid "Conf shifts" lines omit the parameter."""

    def test_missing_line(self):
        """No "Conf shifts" line means no Gauge_shifts parameter."""
        file_contents = _log_header()
        logger = Mock()

        extracted_values = extract_scalar_parameters_from_file_contents(
            file_contents, logger
        )

        assert "Gauge_shifts" not in extracted_values
        # A missing line is not an error; it must not be reported as one
        assert logger.warning.call_count == 0

    def test_too_few_integers(self):
        """A line with 3 integers is omitted and a warning is logged."""
        file_contents = _log_header(" Conf shifts = 14 7 6\n")
        logger = Mock()

        extracted_values = extract_scalar_parameters_from_file_contents(
            file_contents, logger
        )

        assert "Gauge_shifts" not in extracted_values
        assert logger.warning.call_count == 1
        assert "Gauge_shifts" in logger.warning.call_args[0][0]

    def test_too_many_integers(self):
        """A line with 5 integers is omitted and a warning is logged."""
        file_contents = _log_header(" Conf shifts = 14 7 6 2 1\n")
        logger = Mock()

        extracted_values = extract_scalar_parameters_from_file_contents(
            file_contents, logger
        )

        assert "Gauge_shifts" not in extracted_values
        assert logger.warning.call_count == 1

    def test_non_integer_values(self):
        """Non-integer shift values are omitted and a warning is logged."""
        file_contents = _log_header(" Conf shifts = 1.5 7 6 2\n")
        logger = Mock()

        extracted_values = extract_scalar_parameters_from_file_contents(
            file_contents, logger
        )

        assert "Gauge_shifts" not in extracted_values
        assert logger.warning.call_count == 1


# ==============================================================================
# TESTS: MAIN PROGRAM TYPE DETECTION
# ==============================================================================


class TestMainProgramTypeDetection:
    """Main_program_type is detected from key phrases in the contents."""

    def _main_program_type(self, result_line):
        lines = _log_header() + [result_line]
        return extract_scalar_parameters_from_file_contents(lines).get(
            "Main_program_type"
        )

    def test_sign_squared_violation(self):
        line = " Done vector = 1 / 10, || Sign^2(X) - 1 ||^2 = 2.367e-10\n"
        assert self._main_program_type(line) == "sign_squared_violation"

    def test_legacy_sign_squared_violation_without_square(self):
        """Older qpb versions printed the same quantity with a label typo."""
        line = " Done vector = 1 / 1, || Sign^2(X) - 1 || = 1.230965e-06\n"
        assert self._main_program_type(line) == "sign_squared_violation"

    def test_sign_squared_values_are_not_mistaken_for_violation(self):
        line = " Done vector = 1 / 10, || Sign^2(X) ||^2 = 1.000001e+00\n"
        assert self._main_program_type(line) == "sign_squared_values"


class TestKernelEigenvalueEstimation:
    """
    Kernel eigenvalue estimation logs end with a "Done, kappa = ..." line
    and an unlabelled "index min max" line with the final eigenvalues.
    """

    LINES = _log_header() + [
        " kappa = 0.166667\n",
        " Max Lanczos iters = 1000\n",
        " iter =  999, CN = 4.724397e+01/4.984072e-05 = 9.478990e+05"
        " (change = 7.595558e-04, target = 1.000000e-03)\n",
        " iter = 1000, CN = 4.724397e+01/4.976520e-05 = 9.493376e+05"
        " (change = 7.582209e-04, target = 1.000000e-03)\n",
        " Not converged after Lanczos max iters = 1000,"
        " reporting the last estimates\n",
        " Done, kappa = 0.166667, CN = +949337.560282, in t = 190.585 sec\n",
        "   0 4.976520e-05 4.724397e+01\n",
    ]

    def test_results(self):
        result = extract_scalar_parameters_from_file_contents(self.LINES)
        assert result["Main_program_type"] == "kernel_eigenvalue_estimation"
        assert result["Minimum_eigenvalue_squared"] == 4.976520e-05
        assert result["Maximum_eigenvalue_squared"] == 4.724397e01
        assert result["Total_calculation_time"] == 190.585
        assert result["Kappa_value"] == 0.166667
        assert "Number_of_vectors" not in result

    def test_missing_eigenvalue_line(self):
        result = extract_scalar_parameters_from_file_contents(self.LINES[:-1])
        assert "Minimum_eigenvalue_squared" not in result
        assert "Maximum_eigenvalue_squared" not in result

    def test_labelled_chebyshev_eigenvalues_still_parsed(self):
        lines = _log_header() + [
            " Min eigenvalue squared = 0.0006370752582640\n",
            " Max eigenvalue squared = 1.6264183259966287\n",
        ]
        result = extract_scalar_parameters_from_file_contents(lines)
        assert result["Minimum_eigenvalue_squared"] == 0.0006370752582640
        assert result["Maximum_eigenvalue_squared"] == 1.6264183259966287


class TestKernelModes:
    """
    "kernel-modes" logs: the number of stored modes is kept apart from the
    number of deflated modes, which programs loading them print.
    """

    MODES_FILE_LINE = " Kernel modes file = /p/Brillouin_rho1_cSW0/modes.0013000.dat\n"
    MODES_TABLE = [
        " Kernel modes: eigenvalues of X / residuals ||X v - lambda v||:\n",
        "   mode   0: lambda = +8.677429279035e-02, ||res|| = 1.108936e-15\n",
        "   mode   1: lambda = -2.504240371338e-01, ||res|| = 2.319031e-15\n",
    ]
    LINES = (
        _log_header()
        + [
            " Number of modes = 2\n",
            " Kernel modes epsilon = 1.000000e-07\n",
            " Lanczos max vectors = 1024\n",
            MODES_FILE_LINE,
            " Kernel modes: Chebyshev filter of degree 13, damping theta in"
            " [1.290987e-01, 1.647618e+00]\n",
            "   m =   10, max residual estimate = 7.361544e-02"
            " (target = 1.000000e-07)\n",
            "   m =   20, max residual estimate = 6.522283e-21"
            " (target = 1.000000e-07)\n",
        ]
        + MODES_TABLE
        + [
            " X^2 Ritz values: theta_3 = 7.520338e-02, theta_max = 1.631305e+00\n",
            " Total number of Lanczos algorithm iterations = 20\n",
            " Kernel modes built in t = 71.143565 sec\n",
            " Kernel modes written in t = 0.514091 sec\n",
        ]
    )

    def test_scalars(self):
        result = extract_scalar_parameters_from_file_contents(self.LINES)
        assert result["Main_program_type"] == "kernel_modes"
        assert result["Overlap_operator_method"] == "Bare"
        assert result["Number_of_kernel_modes"] == 2
        assert "Number_of_deflated_modes" not in result
        assert result["Kernel_modes_epsilon"] == 1e-7
        assert result["Kernel_modes_filter_degree"] == 13
        assert result["Next_kernel_mode_Ritz_value"] == 7.520338e-02
        assert result["Maximum_kernel_Ritz_value"] == 1.631305
        assert result["Total_number_of_Lanczos_iterations"] == 20
        assert result["Total_calculation_time"] == 71.143565
        assert result["Kernel_modes_write_time"] == 0.514091

    def test_arrays(self):
        result = extract_array_parameters_from_file_contents(self.LINES)
        assert result["Kernel_modes_eigenvalues"].tolist() == [
            8.677429279035e-02,
            -2.504240371338e-01,
        ]
        assert result["Kernel_modes_residuals"].tolist() == [1.108936e-15, 2.319031e-15]
        counts = result["Kernel_modes_Lanczos_iterations_running_count"]
        assert counts.tolist() == [10, 20]
        estimates = result["Kernel_modes_running_max_residual_estimate"]
        assert estimates.tolist() == [7.361544e-02, 6.522283e-21]

    def test_program_loading_the_modes_keeps_its_own_type(self):
        lines = (
            _log_header()
            + [" Deflation k = 2\n", self.MODES_FILE_LINE]
            + self.MODES_TABLE
            + [" CG done, 12 vectors in t = 10.5 sec\n"]
        )
        result = extract_scalar_parameters_from_file_contents(lines)
        assert result["Main_program_type"] == "invert"
        assert "Overlap_operator_method" not in result
        assert result["Number_of_deflated_modes"] == 2
        assert "Number_of_kernel_modes" not in result

    def test_filename(self):
        result = extract_scalar_parameters_from_filename(
            "Brillouin_cSW0_NModes5_EpsModes1e-7_config0013000.txt"
        )
        assert result["Number_of_kernel_modes"] == 5
        assert result["Kernel_modes_epsilon"] == 1e-7
        assert "Number_of_deflated_modes" not in result
        assert "Additional_text" not in result


# ==============================================================================
# TESTS: GAUGE FIELD LINE ("raw_32" AND "ildg" FORMATS)
# ==============================================================================


class TestGaugeFieldLine:
    """
    Configuration_label, QCD_beta_value and Initial_APE_iterations are read
    from the "Gauge field (<format>) = <path>" line, written as "raw_32"
    for the Nf0 ensembles and "ildg" for the MILC ensembles.
    """

    RAW_32_LINE = (
        " Gauge field (raw_32) = /p/conf_Nf0_b6p20_L24T48_apeN1a0p72.0007200\n"
    )
    ILDG_LINE = (
        " Gauge field (ildg) = /p/project1/cslnpp/gregoriou1/"
        "MILC_a09m130_b6p30_L64T96-APE/conf.4336\n"
    )

    def _extract(self, gauge_field_line, logger=None):
        lines = _log_header() + [gauge_field_line]
        return extract_scalar_parameters_from_file_contents(lines, logger)

    def test_raw_32(self):
        result = self._extract(self.RAW_32_LINE)
        assert result["Configuration_label"] == "0007200"
        assert result["QCD_beta_value"] == 6.20
        assert result["Initial_APE_iterations"] == 1
        assert result["APE_iterations"] == 0

    def test_ildg(self):
        result = self._extract(self.ILDG_LINE)
        assert result["Configuration_label"] == "4336"
        assert result["QCD_beta_value"] == 6.30
        assert result["APE_iterations"] == 0

    def test_ildg_path_has_no_initial_ape_iterations(self):
        """MILC paths do not encode the number of initial APE iterations."""
        logger = Mock()
        result = self._extract(self.ILDG_LINE, logger)
        assert "Initial_APE_iterations" not in result
        # The unmatched regex is reported, and nothing else is
        assert logger.warning.call_count == 1
        assert "Initial_APE_iterations" in logger.warning.call_args[0][0]

    def test_ildg_path_without_beta(self):
        line = (
            " Gauge field (ildg) = /p/project1/cslnpp/gregoriou1/"
            "MILC_a09m130_L64T96-APE/conf.4300\n"
        )
        result = self._extract(line)
        assert result["Configuration_label"] == "4300"
        assert "QCD_beta_value" not in result


class TestGaugeFieldAPESmeared:
    """
    Gauge_field_APE_smeared tells whether the gauge field path marks the
    configurations as APE-smeared ("-APE"), whether or not it also
    states how many iterations.
    """

    def _extract(self, gauge_field_line=None, logger=None):
        lines = _log_header() + ([gauge_field_line] if gauge_field_line else [])
        return extract_scalar_parameters_from_file_contents(lines, logger)

    def test_raw_32_smeared_directory(self):
        line = (
            " Gauge field (raw_32) = /p/Nf0_b6p20_L24T48-APE/"
            "conf_Nf0_b6p20_L24T48_apeN1a0p72.0007200\n"
        )
        assert self._extract(line)["Gauge_field_APE_smeared"] is True

    def test_ildg_smeared_directory(self):
        result = self._extract(TestGaugeFieldLine.ILDG_LINE)
        assert result["Gauge_field_APE_smeared"] is True

    def test_unmarked_path_is_not_smeared_and_logs_nothing_for_it(self):
        logger = Mock()
        line = " Gauge field (ildg) = /p/MILC_a09m130_b6p30_L64T96/conf.4336\n"
        result = self._extract(line, logger)
        assert result["Gauge_field_APE_smeared"] is False
        warned = " ".join(call.args[0] for call in logger.warning.call_args_list)
        assert "Gauge_field_APE_smeared" not in warned

    def test_only_a_whole_marker_counts(self):
        line = " Gauge field (ildg) = /p/MILC_a09m130_L64T96-APEX/conf.4336\n"
        assert self._extract(line)["Gauge_field_APE_smeared"] is False

    def test_no_gauge_field_line(self):
        assert "Gauge_field_APE_smeared" not in self._extract()


class TestPreconditionerIterations:
    """Iteration counts of the level-1 preconditioner BiCGStab."""

    LINES = [
        " \t\t\tpreconditioner-2 BiCGStab: 7 iters, relative residual = 4.1e-02\n",
        " \t\tpreconditioner BiCGStab: 3 iters, relative residual = 5.157617e-03\n",
        " \titers =       10, res = 4.784169e-08\n",
        " \t\tpreconditioner BiCGStab: 36 iters, relative residual = 8.448068e-03\n",
        " \tAfter 5 iters, preconditioned BiCGStab converged, res = 4.5e-16,"
        " relative = 4.5e-16, t = 86.1217 sec\n",
        " Done vector = 1 / 3, iters = 5\n",
    ]

    def test_completed_iterations_of_level_1_only(self):
        """The printed counts are one more than the completed iterations."""
        result = extract_array_parameters_from_file_contents(self.LINES)
        assert result["Number_of_preconditioner_iterations"].tolist() == [2, 35]
