"""Regex patterns for parsing log files and extracting parameters."""

# Log files filenames might contain specific labels corresponding to
# parameters next to their values. Listed below are the parameters and
# their identifying labels
FILENAME_SCALAR_PATTERNS_DICTIONARY = {
    # =========================================================================
    # GENERAL PARAMETERS
    # =========================================================================
    "Overlap_operator_method": {
        "pattern": r"(?P<Overlap_operator_method>Chebyshev|KL|Bare|Neuberger|Zolotarev)",
        "type": str,
        # Filename labels are mapped to precise method names
        "value_map": {"KL": "Diagonal KL", "Neuberger": "Upper-Diagonal KL"},
    },
    "Kernel_operator_type": {
        "pattern": r"(?P<Kernel_operator_type>Standard|Brillouin)",
        "type": str,
    },
    "QCD_beta_value": {
        "pattern": r"beta(?P<QCD_beta_value>\d+p?\d*)",
        "type": float,
    },
    # QPB-runner prints e.g. "T48L24" with no "_" after it, so the next
    # label may be glued on ("..._T48L24NVecs1_..."); only the start of the
    # token is anchored. The value is reformatted by the filename parser
    # to match the log-file format, e.g. "(48,24,24,24)".
    "Lattice_geometry": {
        "pattern": r"(?:^|_)(?P<Lattice_geometry>T\d+L\d+)",
        "type": str,
    },
    "Configuration_label": {
        "pattern": r"config(?P<Configuration_label>\d+)",
        "type": str,
    },
    "MPI_geometry": {
        "pattern": r"_cores(?P<MPI_geometry>\d{3})",
        "type": str,
    },
    "Number_of_vectors": {
        "pattern": r"NVecs(?P<Number_of_vectors>\d+)",
        "type": int,
    },
    "APE_iterations": {
        "pattern": r"APEiters(?P<APE_iterations>\d+)",
        "type": int,
    },
    "APE_alpha": {
        "pattern": r"APEalpha(?P<APE_alpha>\d+p?\d*)",
        "type": float,
    },
    "Rho_value": {
        "pattern": r"rho(?P<Rho_value>\d+p?\d*)",
        "type": float,
    },
    "Bare_mass": {
        "pattern": r"m(?P<Bare_mass>-?\d+p?\d*)",
        "type": float,
    },
    "Kappa_value": {
        "pattern": r"kappa(?P<Kappa_value>-?\d+p?\d*)",
        "type": float,
    },
    "Clover_coefficient": {
        "pattern": r"cSW(?P<Clover_coefficient>\d+p?\d*)",
        "type": float,
    },
    # Only for invert programs
    "Number_of_spinors": {
        "pattern": r"_NSpinors(?P<Number_of_spinors>\d+)_",
        "type": int,
    },
    # =========================================================================
    # EIGENVALUE ESTIMATION PARAMETERS
    # =========================================================================
    "Lanczos_epsilon": {
        "pattern": r"EpsLanczos(?P<Lanczos_epsilon>\d+\.\d+e[+-]\d+|\d+e[+-]\d+)",
        "type": float,
    },
    # Same column name as the file-contents pattern
    "Maximum_Lanczos_iterations": {
        "pattern": r"LanczosMaxIters(?P<Maximum_Lanczos_iterations>\d+)",
        "type": int,
    },
    # Overlap-operator eigenvalue solver ("eigens" programs); distinct from
    # the kernel Lanczos solver above (EpsLanczos / LanczosMaxIters)
    "Eigensolver_epsilon": {
        "pattern": r"_EpsEigensolver(?P<Eigensolver_epsilon>\d*[\.p]?\d+e[+-]\d+|\d+e[+-]\d+)",
        "type": float,
    },
    "Delta_Min": {
        "pattern": r"dMin(?P<Delta_Min>\d+p?\d*)",
        "type": float,
    },
    "Delta_Max": {
        "pattern": r"dMax(?P<Delta_Max>\d+p?\d*)",
        "type": float,
    },
    # =========================================================================
    # DEFLATION PARAMETERS (KL pfrac and Zolotarev programs)
    # =========================================================================
    # Cap on the deflation Lanczos pass (QPB-runner DEFLATION_LANCZOS_MAX_VECTORS)
    "Deflation_Lanczos_max_vectors": {
        "pattern": r"DeflMaxVecs(?P<Deflation_Lanczos_max_vectors>\d+)",
        "type": int,
    },
    # Number of deflated low modes of X^2 (QPB-runner DEFLATION_K)
    "Number_of_deflated_modes": {
        "pattern": r"DeflK(?P<Number_of_deflated_modes>\d+)",
        "type": int,
    },
    # =========================================================================
    # KERNEL MODES PARAMETERS ("kernel-modes" program)
    # =========================================================================
    # Number of low modes of X computed and stored; distinct from the number
    # of modes a program deflates (DeflK)
    "Number_of_kernel_modes": {
        "pattern": r"NModes(?P<Number_of_kernel_modes>\d+)",
        "type": int,
    },
    "Kernel_modes_epsilon": {
        "pattern": r"EpsModes(?P<Kernel_modes_epsilon>\d*[\.p]?\d+e[+-]\d+)",
        "type": float,
    },
    # =========================================================================
    # APPROXIMATION ORDER PARAMETERS
    # =========================================================================
    "Number_of_Chebyshev_terms": {
        "pattern": r"N(?P<Number_of_Chebyshev_terms>\d+)",
        "type": int,
    },
    "Rational_order": {
        "pattern": r"_n(?P<Rational_order>\d+)",
        "type": int,
    },
    # TODO: It needs to be removed; kept for backward compatibility
    "Zolotarev_order": {
        "pattern": r"ZolOrder(?P<Zolotarev_order>\d+)",
        "type": int,
    },
    # =========================================================================
    # RATIONAL APPROXIMATION SCALING
    # =========================================================================
    "KL_scaling_factor": {
        "pattern": r"mu(?P<KL_scaling_factor>\d+p?\d*)",
        "type": float,
    },
    # mu of both preconditioner levels (KL pfrac invert only); the capital
    # "M" keeps it apart from the "mu" label of KL_scaling_factor above
    "Preconditioner_scaling_factor": {
        "pattern": r"PrecMu(?P<Preconditioner_scaling_factor>\d+p?\d*)",
        "type": float,
    },
    # =========================================================================
    # SOLVER PRECISION PARAMETERS
    # =========================================================================
    # OUTER SOLVER (for full overlap operator inversion)
    "Outer_solver_epsilon": {
        "pattern": r"_EpsCG(?P<Outer_solver_epsilon>\d*[\.p]?\d+e[+-]\d+|\d+e[+-]\d+)",
        "type": float,
    },
    "Outer_solver_max_iterations": {
        "pattern": r"CGMaxIters(?P<Outer_solver_max_iterations>\d+)",
        "type": int,
    },
    # INNER SOLVER (for sign function inversion)
    "Inner_solver_epsilon": {
        "pattern": r"_EpsMSCG(?P<Inner_solver_epsilon>\d*[\.p]?\d+e[+-]\d+|\d+e[+-]\d+)",
        "type": float,
    },
    "Inner_solver_max_iterations": {
        "pattern": r"MSCGMaxIters(?P<Inner_solver_max_iterations>\d+)",
        "type": int,
    },
    # =========================================================================
    # PRECONDITIONER PARAMETERS
    # =========================================================================
    # LEGACY (pre-cascaded preconditioner): no longer produced by
    # current qpb, retained so historical KL-invert datasets remain
    # parseable.
    "Preconditioner_order": {
        "pattern": r"nPrec(?P<Preconditioner_order>\d+)",
        "type": int,
    },
    "Preconditioner_mass": {
        "pattern": r"mPrec(?P<Preconditioner_mass>-?\d+p?\d*)",
        "type": float,
    },
    "Preconditioner_solver_epsilon": {
        "pattern": r"EpsPrecSolver(?P<Preconditioner_solver_epsilon>\d*[\.p]?\d+e[+-]\d+|\d+e[+-]\d+)",
        "type": float,
    },
    "Preconditioner_MSCG_epsilon": {
        "pattern": r"EpsPrecMSCG(?P<Preconditioner_MSCG_epsilon>\d*[\.p]?\d+e[+-]\d+|\d+e[+-]\d+)",
        "type": float,
    },
    "Preconditioner_max_iterations": {
        "pattern": r"PrecMaxIters(?P<Preconditioner_max_iterations>\d+)",
        "type": int,
    },
}


# Most of the information will be extracted from the contents of the log
# files. Listed below are the line identifiers for locating the line
# containing the parameter value, along with the regex type and the
# value type

# The gauge field line names the configuration file format: "raw_32" for
# the Nf0 ensembles, e.g.
#   "Gauge field (raw_32) = /p/Nf0_b6p20_L24T48-APE/conf_Nf0_b6p20_L24T48_apeN1a0p72.0007200"
# and "ildg" for the MILC ensembles, e.g.
#   "Gauge field (ildg) = /p/MILC_a09m130_b6p30_L64T96-APE/conf.4336"
GAUGE_FIELD_LINE_IDENTIFIERS = ("Gauge field (raw_32) = ", "Gauge field (ildg) = ")

# A gauge field path containing "-APE" (e.g. a directory named
# "...L64T96-APE") holds APE-smeared configurations, whether or not it
# also states how many iterations were applied ("_apeN<n>a"). Its match
# sets the Gauge_field_APE_smeared parameter.
GAUGE_FIELD_APE_SMEARED_PATTERN = r"-APE\b"

FILE_CONTENTS_SCALAR_PATTERNS_DICTIONARY = {
    # =========================================================================
    # GENERAL PARAMETERS (common to all overlap operator methods)
    # =========================================================================
    "Cluster_partition": {
        "line_identifier": "Partition:",
        "regex_pattern": r"Partition:\s*(.+)",
        "type": str,
    },
    "Kernel_operator_type": {
        "line_identifier": "Dslash operator is",
        "regex_pattern": r"Dslash operator is (.+)",
        "type": str,
    },
    "Lattice_geometry": {
        "line_identifier": "(Lt, Lz, Ly, Lx)",
        "regex_pattern": r"\(Lt, Lz, Ly, Lx\) =\s*(.*)",
        "type": str,
    },
    "MPI_geometry": {
        "line_identifier": "Processes =",
        "regex_pattern": r"Processes =\s*(.*)",
        "type": str,
    },
    "Threads_per_process": {
        "line_identifier": "Threads per process = ",
        "regex_pattern": r"(\d+)",
        "type": int,
    },
    # Read from the gauge field line (see GAUGE_FIELD_LINE_IDENTIFIERS).
    # MILC paths carry no "_apeN<n>a" token, so Initial_APE_iterations is
    # not found for them: the processing stage then takes it from the
    # set's YAML file (see GAUGE_FIELD_APE_SMEARED_PATTERN).
    "Configuration_label": {
        "line_identifier": GAUGE_FIELD_LINE_IDENTIFIERS,
        "regex_pattern": r"\.(\d+)$",
        "type": str,
    },
    "QCD_beta_value": {
        "line_identifier": GAUGE_FIELD_LINE_IDENTIFIERS,
        "regex_pattern": (r"Nf0_b(.*?)_L", r"_b(\d+p\d+)_L"),
        "type": float,
    },
    "Initial_APE_iterations": {
        "line_identifier": GAUGE_FIELD_LINE_IDENTIFIERS,
        "regex_pattern": r"_apeN(\d+)a",
        "type": int,
    },
    "APE_alpha": {
        "line_identifier": "APE alpha =",
        "regex_pattern": r"(\d+(\.\d+)?)",
        "type": float,
    },
    "APE_iterations": {
        "line_identifier": "APE iterations =",
        "regex_pattern": r"(\d+)",
        "type": int,
    },
    # Shifts applied to the gauge field, in (t, z, y, x) order, stored
    # verbatim as reported in the log file (e.g. "14 7 6 2"). The pattern
    # requires exactly 4 integers; anything else is left unparsed.
    "Gauge_shifts": {
        "line_identifier": "Conf shifts =",
        "regex_pattern": r"Conf shifts =\s*(-?\d+(?:\s+-?\d+){3})\s*$",
        "type": str,
    },
    "Rho_value": {
        "line_identifier": "rho =",
        "regex_pattern": r"(\d+(\.\d+)?)",
        "type": float,
    },
    "Bare_mass": {
        "line_identifier": "mass = ",
        "regex_pattern": r"(-?\d+(\.\d+)?)",
        "type": float,
    },
    "Number_of_vectors": {
        "line_identifier": "Done,",
        # Final line of kernel eigenvalue estimation, which has no vectors
        "line_exclusion": "Done, kappa",
        "regex_pattern": r"Done,\s*(\d+)\s*vectors",
        "type": int,
    },
    "Kappa_value": {
        "line_identifier": "kappa = ",
        "regex_pattern": r"(-?\d+(\.\d+)?)",
        "type": float,
    },
    "Clover_coefficient": {
        "line_identifier": "Clover param = ",
        "regex_pattern": r"(\d+(\.\d+)?)",
        "type": float,
    },
    "Plaquette": {
        "line_identifier": "Plaquette =",
        "regex_pattern": r"(\d+(\.\d+)?)",
        "type": float,
    },
    # Only for invert programs
    "Number_of_spinors": {
        "line_identifier": " done,",
        "regex_pattern": r" done, (\d+) vectors",
        "type": int,
    },
    # Wall-clock time of the whole run. Invert and forward programs print
    # "... vectors in t = 1234.5 sec"; kernel eigenvalue estimation prints
    # "Done, kappa = 0.166667, CN = +949337.560282, in t = 190.585 sec"
    # For the "kernel-modes" program it is the time to build the modes,
    # "Kernel modes built in t = 71.143565 sec"; that of writing them to a
    # file is separate (Kernel_modes_write_time)
    "Total_calculation_time": {
        "line_identifier": (
            "vectors in t =",
            "Done, kappa =",
            "Kernel modes built in t =",
        ),
        "regex_pattern": r"t = (\d+(?:\.\d+)?) sec",
        "type": float,
    },
    # =========================================================================
    # EIGENVALUE ESTIMATION PARAMETERS
    # =========================================================================
    "Lanczos_epsilon": {
        "line_identifier": "Lanczos epsilon =",
        "regex_pattern": r"(\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    # Chebyshev/Zolotarev/eigens programs print "Max Lanczos iters = ",
    # the KL pfrac ones "Lanczos max iters = "
    "Maximum_Lanczos_iterations": {
        "line_identifier": ("Max Lanczos iters = ", "Lanczos max iters = "),
        "regex_pattern": r"(\d+)",
        "type": int,
    },
    # Older logs print "Min eigenvalue squared modification ...", newer ones
    # "selected delta_min = 5.000000e-01". Alternatives are tried in order.
    # Overlap-operator eigenvalue solver ("eigens" programs); distinct from
    # the kernel Lanczos solver above ("Lanczos epsilon =")
    "Eigensolver_epsilon": {
        "line_identifier": "Eigensolver epsilon =",
        "regex_pattern": r"(\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Eigensolver_max_iterations": {
        "line_identifier": "Eigensolver max iters =",
        "regex_pattern": r"(\d+)",
        "type": int,
    },
    "Delta_Min": {
        "line_identifier": (
            "Min eigenvalue squared modification",
            "selected delta_min",
        ),
        "regex_pattern": (
            r"(\d+(\.\d+)?)",
            r"=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
        ),
        "type": float,
    },
    "Delta_Max": {
        "line_identifier": "Max eigenvalue squared modification",
        "regex_pattern": r"(\d+(\.\d+)?)",
        "type": float,
    },
    # Extreme eigenvalues of the kernel Lanczos. Chebyshev/Zolotarev
    # programs label them; kernel eigenvalue estimation programs print
    # them unlabelled, as "index min max", on the line after the final
    #   Done, kappa = 0.166667, CN = +949337.560282, in t = 190.585 sec
    #      0 4.976520e-05 4.724397e+01
    "Minimum_eigenvalue_squared": {
        "line_identifier": ("Min eigenvalue squared =", "Done, kappa ="),
        "regex_pattern": (
            r"(\d+(\.\d+)?)",
            r"^\s*\d+\s+([+-]?\d+(?:\.\d+)?e[+-]\d+)\s+[+-]?\d",
        ),
        "value_line_offset": (0, 1),
        "type": float,
    },
    "Maximum_eigenvalue_squared": {
        "line_identifier": ("Max eigenvalue squared =", "Done, kappa ="),
        "regex_pattern": (
            r"(\d+(\.\d+)?)",
            r"^\s*\d+\s+[+-]?\d+(?:\.\d+)?e[+-]\d+\s+([+-]?\d+(?:\.\d+)?e[+-]\d+)",
        ),
        "value_line_offset": (0, 1),
        "type": float,
    },
    "Total_overhead_time": {
        "line_identifier": "Total overhead time",
        "regex_pattern": r"(\d+(\.\d+)?)",
        "type": float,
    },
    "Total_number_of_Lanczos_iterations": {
        "line_identifier": "Total number of Lanczos algorithm iterations = ",
        "regex_pattern": r"(\d+)",
        "type": int,
    },
    "Leftmost_real_kernel_eigenvalue": {
        "line_identifier": "delta (leftmost real kernel mode)",
        "regex_pattern": r"(\d+(\.\d+)?)",
        "type": float,
    },
    # Deflation of the low modes of X^2 (KL pfrac and Zolotarev programs).
    # Input parameters, printed in the header as, e.g.,
    #   Lanczos max vectors = 256
    #   Deflation k = 20
    # The "kernel-modes" program prints the first line too, for the same cap
    # on its own Lanczos pass.
    "Deflation_Lanczos_max_vectors": {
        "line_identifier": "Lanczos max vectors =",
        "regex_pattern": r"Lanczos max vectors =\s*(\d+)",
        "type": int,
    },
    # Number of deflated low-lying modes of X^2 (tunable). Current qpb
    # prints the requested value in the header ("Deflation k = 20"; 0 means
    # no deflation). Older qpb chose k at runtime (from "Deflation lambda
    # target", capped by "Deflation k max") and reported it only in
    #   Deflation: subspace ready (k=1, m=138), build t = 29.1121 secs
    # which is used as a fallback. Both report the same k in current qpb.
    "Number_of_deflated_modes": {
        "line_identifier": ("Deflation k =", "Deflation: subspace ready"),
        "regex_pattern": (
            r"Deflation k =\s*(\d+)",
            r"subspace ready \(k=(\d+),",
        ),
        "type": int,
    },
    # Output quantity, from the same "subspace ready" line:
    # m: dimension of the Lanczos Krylov basis needed to converge the modes
    "Deflation_Lanczos_subspace_dimension": {
        "line_identifier": "Deflation: subspace ready",
        "regex_pattern": r"subspace ready \(k=\d+, m=(\d+)\)",
        "type": int,
    },
    # Low modes of the kernel X = g5 (D - rho) computed and stored by the
    # "kernel-modes" program. Number_of_kernel_modes is how many it stores;
    # Number_of_deflated_modes (above) is how many a program deflates,
    # whether it computes them itself or loads them from such a file.
    "Number_of_kernel_modes": {
        "line_identifier": "Number of modes =",
        "regex_pattern": r"Number of modes =\s*(\d+)",
        "type": int,
    },
    "Kernel_modes_epsilon": {
        "line_identifier": "Kernel modes epsilon =",
        "regex_pattern": r"Kernel modes epsilon =\s*(\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    # Filter chosen at runtime, e.g. "Kernel modes: Chebyshev filter of
    # degree 13, damping theta in [1.290987e-01, 1.647618e+00]"
    "Kernel_modes_filter_degree": {
        "line_identifier": "Kernel modes: Chebyshev filter of degree",
        "regex_pattern": r"filter of degree (\d+)",
        "type": int,
    },
    # Ritz values of X^2, e.g. for 5 stored modes
    #   X^2 Ritz values: theta_6 = 7.520338e-02, theta_max = 1.631305e+00
    # The first is that of the lowest mode not stored.
    "Next_kernel_mode_Ritz_value": {
        "line_identifier": "X^2 Ritz values:",
        "regex_pattern": r"theta_\d+ = (\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Maximum_kernel_Ritz_value": {
        "line_identifier": "X^2 Ritz values:",
        "regex_pattern": r"theta_max = (\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Kernel_modes_write_time": {
        "line_identifier": "Kernel modes written in t =",
        "regex_pattern": r"t = (\d+(?:\.\d+)?) sec",
        "type": float,
    },
    # Final results of the overlap-operator Lanczos solver ("eigens"
    # programs). The summary block prints, e.g.,
    #   Lanczos converged after 220 iters, t = 130.339 sec
    #    lambda_min_squared = +1.713542664994e-02   (...)
    #    lambda_max_squared = +1.112784288629e+01   (...)
    #    Condition number = 6.494057e+02
    # The per-iteration lines also contain "lambda_min_squared =" but
    # always preceded by a comma (", lambda_min_squared ="), so lines
    # with that comma are excluded to isolate the final value.
    "Overlap_lambda_min_squared": {
        "line_identifier": "lambda_min_squared =",
        "line_exclusion": ", lambda_min_squared",
        "regex_pattern": r"lambda_min_squared =\s*([+-]?\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Overlap_lambda_max_squared": {
        "line_identifier": "lambda_max_squared =",
        "line_exclusion": ", lambda_max_squared",
        "regex_pattern": r"lambda_max_squared =\s*([+-]?\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Overlap_condition_number": {
        "line_identifier": "Condition number =",
        "regex_pattern": r"Condition number =\s*(\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Final_overlap_Lanczos_iteration_count": {
        "line_identifier": "Lanczos converged after",
        "regex_pattern": r"Lanczos converged after (\d+) iters",
        "type": int,
    },
    "Overlap_Lanczos_total_calculation_time": {
        "line_identifier": "Lanczos converged after",
        "regex_pattern": r", t = (\d+(?:\.\d+)?) sec",
        "type": float,
    },
    # =========================================================================
    # APPROXIMATION ORDER PARAMETERS
    # =========================================================================
    "Number_of_Chebyshev_terms": {
        "line_identifier": "Number of Chebyshev terms = ",
        "regex_pattern": r"(\d+)",
        "type": int,
    },
    "KL_diagonal_order": {
        "line_identifier": "KL iters = ",
        "regex_pattern": r"(\d+)",
        "type": int,
    },
    "Neuberger_order": {
        "line_identifier": "Upper diagonal iters = ",
        "regex_pattern": r"(\d+)",
        "type": int,
    },
    "Zolotarev_order": {
        "line_identifier": "Zolotarev order = ",
        "regex_pattern": r"(\d+)",
        "type": int,
    },
    # =========================================================================
    # RATIONAL APPROXIMATION SCALING
    # =========================================================================
    # " Preconditioner Mu = " (KL pfrac invert) also contains "Mu =", so
    # it is excluded explicitly rather than relying on print order
    "KL_scaling_factor": {
        "line_identifier": "Mu =",
        "line_exclusion": "Preconditioner Mu",
        "regex_pattern": r"(\d+(\.\d+)?)",
        "type": float,
    },
    # mu of both preconditioner levels (KL pfrac invert only)
    "Preconditioner_scaling_factor": {
        "line_identifier": "Preconditioner Mu =",
        "regex_pattern": r"Preconditioner Mu =\s*(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
        "type": float,
    },
    # =========================================================================
    # SOLVER ALGORITHM
    #
    # Name of the iterative solver algorithm reported in the log header
    # (e.g., "CG", "BiCGStab"). Identifies which solver was actually
    # used at runtime, independent of the precision/tolerance parameters
    # below.
    # =========================================================================
    "Solver_type": {
        "line_identifier": "Solver =",
        "regex_pattern": r"Solver =\s*(\S+)",
        "type": str,
    },
    # =========================================================================
    # SOLVER PRECISION PARAMETERS
    #
    # These parameters control the precision of iterative CG/MSCG
    # solvers. The interpretation depends on the overlap operator method
    # and program type:
    #
    # INNER SOLVER:
    #   - Inverts the matrix sign function (part of overlap operator)
    #   - Used in: KL_invert, Neuberger_invert, Zolotarev_invert
    #
    # OUTER SOLVER:
    #   - Inverts the complete overlap operator
    #   - Used in: All invert programs (Bare, Chebyshev, KL, Neuberger,
    #     Zolotarev)
    #
    # GENERIC SOLVER:
    #   - Ambiguous - interpretation requires context from
    #     Overlap_operator_method
    #   - For non-invert KL/Neuberger/Zolotarev: refers to sign function
    #     inversion
    #   - For invert Bare/Chebyshev: refers to full overlap operator
    #     inversion
    #
    # NOTE: These will be resolved to canonical names in Stage 2A
    # processing:
    #   - MSCG_epsilon / MSCG_max_iterations (inner)
    #   - CG_epsilon / CG_max_iterations (outer)
    # =========================================================================
    "Inner_solver_epsilon": {
        "line_identifier": "Inner solver epsilon =",
        "regex_pattern": r"(\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Inner_solver_max_iterations": {
        "line_identifier": "Inner max solver iters = ",
        "regex_pattern": r"(\d+)",
        "type": int,
    },
    "Outer_solver_epsilon": {
        "line_identifier": "Outer solver epsilon =",
        "regex_pattern": r"(\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Outer_solver_max_iterations": {
        "line_identifier": "Outer max solver iters = ",
        "regex_pattern": r"(\d+)",
        "type": int,
    },
    "Generic_solver_epsilon": {
        "line_identifier": "Solver epsilon =",
        "regex_pattern": r"(\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Generic_solver_max_iterations": {
        "line_identifier": "Max solver iters = ",
        "regex_pattern": r"(\d+)",
        "type": int,
    },
    # =========================================================================
    # PRECONDITIONER PARAMETERS
    # =========================================================================
    # LEGACY (pre-cascaded preconditioner): no longer produced by
    # current qpb, retained so historical KL-invert datasets remain
    # parseable.
    "Preconditioner_order": {
        "line_identifier": "Preconditioner order =",
        "regex_pattern": r"(\d+)",
        "type": int,
    },
    "Preconditioner_mass": {
        "line_identifier": "Preconditioner mass =",
        "regex_pattern": r"(-?\d+(\.\d+)?)",
        "type": float,
    },
    "Preconditioner_solver_epsilon": {
        "line_identifier": "Preconditioner solver epsilon =",
        "regex_pattern": r"(\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Preconditioner_MSCG_epsilon": {
        "line_identifier": "Preconditioner MSCG epsilon =",
        "regex_pattern": r"(\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Preconditioner_max_iterations": {
        "line_identifier": "Preconditioner max iters =",
        "regex_pattern": r"(\d+)",
        "type": int,
    },
}


FILE_CONTENTS_ARRAY_PATTERNS_DICTIONARY = {
    "Calculation_result_per_vector": {
        "line_identifier": "Done vector",
        "regex_pattern": r"= (\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    # Lanczos Solver (kernel operator). Lines look like
    # "iter = 101, CN = ... (change = ..., target = ...)".
    # NOTE: the overlap-operator Lanczos lines below also contain
    # " (change = "; the ", CN" anchor in the regex keeps them apart.
    "Lanczos_iterations_running_count": {
        "line_identifier": " (change = ",
        "regex_pattern": r"(\d+), CN",
        "type": int,
    },
    # Lanczos Solver (overlap operator, "eigens" programs). Lines look like
    # "Lanczos iter = 2, lambda_min_squared = 4.05e+00 (change = ...),
    #  lambda_max_squared = 7.54e+00 (change = ...), target = ...".
    # The "Lanczos iter =" identifier (with the "Lanczos " prefix) is what
    # separates these from the kernel Lanczos lines, and the final summary
    # lines ("lambda_min_squared = +1.7e-02 (m^2 = ...)") do not match it.
    "Overlap_Lanczos_iterations_running_count": {
        "line_identifier": "Lanczos iter =",
        "regex_pattern": r"Lanczos iter =\s*(\d+),",
        "type": int,
    },
    "Overlap_Lanczos_running_lambda_min_squared": {
        "line_identifier": "Lanczos iter =",
        "regex_pattern": r"lambda_min_squared = ([+-]?\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Overlap_Lanczos_running_lambda_max_squared": {
        "line_identifier": "Lanczos iter =",
        "regex_pattern": r"lambda_max_squared = ([+-]?\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    # Low modes of the kernel X, ordered by |lambda|. Printed by the
    # "kernel-modes" program, and by programs that load its file, as
    #   mode   0: lambda = +8.677429279035e-02, ||res|| = 1.108936e-15
    "Kernel_modes_eigenvalues": {
        "line_identifier": ", ||res|| =",
        "regex_pattern": r"mode\s+\d+: lambda = ([+-]?\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Kernel_modes_residuals": {
        "line_identifier": ", ||res|| =",
        "regex_pattern": r"mode\s+\d+: .*\|\|res\|\| = (\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    # Convergence of the kernel-modes Lanczos, m being its dimension:
    #   m =   10, max residual estimate = 7.361544e-02 (target = ...)
    "Kernel_modes_Lanczos_iterations_running_count": {
        "line_identifier": ", max residual estimate =",
        "regex_pattern": r"m =\s*(\d+), max residual",
        "type": int,
    },
    "Kernel_modes_running_max_residual_estimate": {
        "line_identifier": ", max residual estimate =",
        "regex_pattern": r"max residual estimate = (\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    # CG Solver
    "CG_iterations_running_count": {
        "line_identifier": " 	 iters =",
        "regex_pattern": r"(\d+)\s*, res",
        "type": int,
    },
    "CG_running_relative_residual_squared": {
        "line_identifier": " 	 iters =",
        "regex_pattern": r", res = (\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Final_CG_relative_residual_squared": {
        "line_identifier": ", CG converged,",
        "regex_pattern": r", relative = (\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "CG_total_calculation_time_per_spinor": {
        "line_identifier": ", CG converged,",
        "regex_pattern": r", t = (\d+(?:\.\d+)?) sec",
        "type": float,
    },
    "Final_BiCGStab_relative_residual_squared": {
        "line_identifier": "BiCGStab converged,",
        "regex_pattern": r", relative = (\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "BiCGStab_total_calculation_time_per_spinor": {
        "line_identifier": "BiCGStab converged,",
        "regex_pattern": r", t = (\d+(?:\.\d+)?) sec",
        "type": float,
    },
    "Total_number_of_CG_iterations_per_spinor": {
        "line_identifier": "Done vector =",
        "regex_pattern": r"Done vector = \d+ / \d+, iters = (\d+)",
        "type": int,
    },
    "True_final_relative_residual_squared": {
        "line_identifier": "Final relative residual =",
        "regex_pattern": r"Final relative residual = (\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    # MSCG Soler
    "MSCG_iterations_running_count": {
        "line_identifier": " 	iters =",
        "regex_pattern": r"(\d+)\s*, res =",
        "type": int,
    },
    "MSCG_running_relative_residual_squared": {
        "line_identifier": " 	iters =",
        "regex_pattern": r", res = (\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "Final_MSCG_relative_residual_squared": {
        "line_identifier": "Shift = ",
        "regex_pattern": r", relative = (\d+(?:\.\d+)?e[+-]\d+)",
        "type": float,
    },
    "MS_expansion_shifts": {
        "line_identifier": "Shift = ",
        "regex_pattern": r"(\d+(?:\.\d+)?),",
        "type": float,
    },
    "Total_number_of_MSCG_iterations": {
        "line_identifier": "msCG converged, t",
        "regex_pattern": r"After (\d+) iterations msCG converged,",
        "type": int,
    },
    "MSCG_total_calculation_time": {
        "line_identifier": "msCG converged, t",
        "regex_pattern": r", t = (\d+(?:\.\d+)?)",
        "type": float,
    },
    "Number_of_kernel_applications_per_MSCG": {
        "line_identifier": "Total number of dslash applications",
        "regex_pattern": r"dslash applications (\d+)",
        "type": int,
    },
    # Inner (level-1) preconditioner BiCGStab, one line per preconditioner call:
    #   preconditioner BiCGStab: 36 iters, relative residual = 8.448068e-03
    # qpb starts counting at 1 and tests convergence at the top of the loop, so
    # it prints one more than the iterations completed; "type" subtracts it.
    # Exception: Zolotarev logs from qpb versions before commit 33ec357 (July
    # 2026) count from 0, so the values stored for them are 1 too low.
    # The level-2 lines ("preconditioner-2 BiCGStab: ...") do not match.
    "Number_of_preconditioner_iterations": {
        "line_identifier": "preconditioner BiCGStab:",
        "regex_pattern": r"preconditioner BiCGStab: (\d+) iters",
        "type": lambda printed_count: int(printed_count) - 1,
    },
}

MAIN_PROGRAM_TYPE_MAPPING = {
    "|| Sign^2(X) - 1 ||^2": "sign_squared_violation",
    # Older qpb versions printed the same squared quantity with a typo in
    # its label (missing "^2"), e.g. "|| Sign^2(X) - 1 || = 1.23e-06"
    "|| Sign^2(X) - 1 ||": "sign_squared_violation",
    "|| Sign^2(X) ||^2": "sign_squared_values",
    "||[D^+D, DD^+]||": "normality",
    "GW diff": "ginsparg_wilson_relation",
    # Forward application of an operator: ||D(eta)||^2/||eta||^2
    "||D(eta)||^2/||eta||^2": "forward_operator_norm_squared",
    "CG done": "invert",
    "BiCGStab done": "invert",
    # Overlap-operator eigenvalue estimation ("eigens" programs)
    "Lanczos converged after": "overlap_eigenvalue_estimation",
    # Runs that hit the iteration cap without converging never print the
    # "Lanczos converged after" line, but still print per-iteration lines
    "Lanczos iter =": "overlap_eigenvalue_estimation",
    # Kernel (bare Dslash) eigenvalue estimation ("eigens" programs on the
    # kernel operator itself): Lanczos for the extreme eigenvalues of the
    # kernel, ending with "Done, kappa = 0.166667, CN = +9.49e+05, in t =
    # 190.6 sec", also when the iteration cap is reached. Only this final
    # line can identify it: the per-iteration "iter = ..., CN = .../... =
    # ..." lines are printed also by the Chebyshev and Zolotarev programs,
    # which estimate the kernel's spectral bounds before their main task
    "Done, kappa =": "kernel_eigenvalue_estimation",
    # Computation and storage of the low modes of the kernel X
    # ("kernel-modes" program). Only this header line is its own: programs
    # that load the stored modes also print "Kernel modes file =" and the
    # table of eigenvalues
    "Number of modes =": "kernel_modes",
}

# Overlap operator method of programs whose logs and filenames may not state
# one. "Bare" means that no overlap operator is constructed: "kernel-modes"
# works on the kernel X = g5 (D - rho) alone.
OVERLAP_OPERATOR_METHOD_BY_PROGRAM_TYPE = {
    "kernel_modes": "Bare",
}
