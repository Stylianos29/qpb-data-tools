"""
Display labels and formatting for plots and output.

This module provides standardized label mappings for visualization and
file generation throughout the QPB data analysis library. All
dictionaries follow a consistent naming convention: *_BY_COLUMN_NAME.

Dictionaries:
    - TITLE_LABELS_BY_COLUMN_NAME: Labels for plot titles (short,
      descriptive)
    - FILENAME_LABELS_BY_COLUMN_NAME: Abbreviated labels for filenames
    - AXES_LABELS_BY_COLUMN_NAME: LaTeX-formatted labels for plot axes
    - LEGEND_LABELS_BY_COLUMN_NAME: Labels for legend entries and titles
"""

# =============================================================================
# TITLE LABELS
# =============================================================================
# Short, human-readable labels for plot titles. Used by PlotTitleBuilder
# for constructing informative plot titles.

TITLE_LABELS_BY_COLUMN_NAME = {
    # Tunable parameters
    "APE_iterations": "APE iters",
    "APE_alpha": "$\\alpha_{\\text{APE}}$",
    "QCD_beta_value": "$\\beta$",
    "Configuration_label": "config",
    "Rho_value": "$\\rho$",
    "Bare_mass": "am",
    "Clover_coefficient": "$c_{\\text{SW}}$",
    "Delta_Min": "$\\delta\\lambda_{\\text{min}}^2$",
    "Delta_Max": "$\\delta\\lambda_{\\text{max}}^2$",
    "Number_of_Chebyshev_terms": "N",
    "Lanczos_epsilon": "$\\epsilon_{\\text{Lanczos}}$",
    "Eigensolver_epsilon": "$\\epsilon^{\\text{ov.}}_{\\text{Lanczos}}$",
    "Solver_epsilon": "$\\epsilon_{\\text{CG}}$",
    "Outer_solver_epsilon": "$\\epsilon_{\\text{CG}}$",
    # "Outer_solver_epsilon": "$\\epsilon_{\\text{BiCGStab}}$",
    "CG_epsilon": "$\\epsilon_{\\text{CG}}$",
    "BiCGStab_epsilon": "$\\epsilon_{\\text{BiCGStab}}$",
    "MSCG_epsilon": "$\\epsilon_{\\text{MSCG}}$",
    "Inner_solver_epsilon": "$\\epsilon_{\\text{MSCG}}$",
    "Preconditioner_order": "$n_{\\text{prec}}$",
    "Preconditioner_mass": "$am_{\\text{prec}}$",
    "Preconditioner_solver_epsilon": "$\\left(\\epsilon_{\\text{prec}}\\right)^2$",
    "Preconditioner_MSCG_epsilon": "$\\left(\\epsilon^{\\text{prec}}_{\\text{MSCG}}\\right)^2$",
    "Preconditioner_max_iterations": "$N^{\\max}_{\\text{prec}}$",
    "Preconditioner_scaling_factor": "$\\mu_{\\text{prec}}$",
    "Deflation_Lanczos_max_vectors": "$m^{\\max}_{\\text{Lanczos}}$",
    "KL_diagonal_order": "n",
    "Zolotarev_order": "n",
    "Neuberger_order": "n",
    "Rational_order": "n",
    "KL_scaling_factor": "$\\mu$",
    "Number_of_vectors": "# of vecs",
    "Kappa_value": "$\\kappa$",
    "Number_of_spinors": "$n_s$",
    # Output quantities
    "Condition_number": "$\\kappa_{\\mathbb{X}^2}$",
    "Minimum_eigenvalue_squared": "$\\lambda_{\\text{min}}^2$",
    "Minimum_eigenvalue": "$\\lambda_{\\text{min}}$",
    "Maximum_eigenvalue_squared": "$\\lambda_{\\text{max}}^2$",
    "Overlap_lambda_min_squared": "$(\\lambda^{\\text{ov.}}_{\\text{min}})^2$",
    "Overlap_lambda_max_squared": "$(\\lambda^{\\text{ov.}}_{\\text{max}})^2$",
    "Overlap_condition_number": "$\\kappa^{\\text{ov.}}$",
    "Number_of_gauge_configurations": "# of configs",
    "Threads_per_process": "$n_{\\text{OMP}}$",
    "Solver_type": "Solver",
    "Number_of_deflated_modes": "$k$",
    "Number_of_kernel_modes": "$k$",
    "Kernel_modes_epsilon": "$\\epsilon_{\\text{modes}}$",
}


# =============================================================================
# FILENAME LABELS
# =============================================================================
# Short abbreviations for constructing filenames. Used by
# PlotFilenameBuilder for generating plot file names.

FILENAME_LABELS_BY_COLUMN_NAME = {
    "QCD_beta_value": "beta",
    "Configuration_label": "config",
    "APE_iterations": "APEiters",
    "Rho_value": "rho",
    "Bare_mass": "m",
    "Kappa_value": "kappa",
    "Clover_coefficient": "cSW",
    "Delta_Min": "dMin",
    "Delta_Max": "dMax",
    "Number_of_Chebyshev_terms": "N",
    "Lanczos_epsilon": "EpsLanczos",
    "Eigensolver_epsilon": "EpsEigensolver",
    "CG_epsilon": "EpsCG",
    "MSCG_epsilon": "EpsMSCG",
    "Preconditioner_order": "nPrec",
    "Preconditioner_mass": "mPrec",
    "Preconditioner_solver_epsilon": "EpsPrecSolver",
    "Preconditioner_MSCG_epsilon": "EpsPrecMSCG",
    "Preconditioner_max_iterations": "PrecMaxIters",
    "Preconditioner_scaling_factor": "PrecMu",
    "Number_of_deflated_modes": "DeflK",
    "Number_of_kernel_modes": "NModes",
    "Kernel_modes_epsilon": "EpsModes",
    "Deflation_Lanczos_max_vectors": "DeflMaxVecs",
    "KL_diagonal_order": "n",
    "Zolotarev_order": "n",
    "Neuberger_order": "n",
    "Rational_order": "n",
    "KL_scaling_factor": "mu",
    "MPI_geometry": "MPI",
    "Threads_per_process": "OMP",
    "Solver_type": "",
}


# =============================================================================
# AXES LABELS
# =============================================================================
# LaTeX-formatted labels for plot axes. Used by PlotLayoutManager and
# PlotStyleManager for axis labeling.

AXES_LABELS_BY_COLUMN_NAME = {
    # ---------------------------------------------------------------------------
    # Critical mass and bare mass
    # ---------------------------------------------------------------------------
    "Absolute_critical_bare_mass": "|$a m^{\\text{critical}}_{\\text{bare}}$|",
    "Critical_bare_mass": "$a m^{\\text{critical}}_{\\text{bare}}$",
    "Bare_mass": "$a m$",
    # ---------------------------------------------------------------------------
    # Computational cost metrics
    # ---------------------------------------------------------------------------
    "Average_calculation_time_per_spinor_per_config": (
        "Average wall-clock time (per spinor per config) (s)"
    ),
    "Average_core_hours_per_spinor": "Computational cost (core-hours/spinor)",
    "Average_core_hours_per_spinor_per_config": (
        "Computational cost (core-hours/spinor/config)"
    ),
    "Extrapolated_cost": ("Computational cost (core-hours/spinor/config)"),
    "Average_core_hours_per_vector": "Computational cost (core-hours/vector)",
    "Core_hours_for_constant_PCAC_mass": (
        "Computational cost (core-hours/spinor/config)"
    ),
    "Average_wall_clock_time_per_spinor": "Average wall-clock time per spinor (s)",
    "Average_wall_clock_time_per_vector": "Average wall-clock time per vector (s)",
    "Total_calculation_time": "Total wall-clock time (s)",
    "Overlap_Lanczos_total_calculation_time": ("Overlap Lanczos wall-clock time (s)"),
    "Total_core_hours": "Computational cost (core-hours)",
    "Total_overhead_time": "Overhead time (s)",
    "Overhead_core_hours": "Overhead cost (core-hours)",
    "Average_overhead_core_hours_per_config": "Average overhead cost (core-hours/config)",
    # ---------------------------------------------------------------------------
    # Matrix-vector multiplication counts
    # ---------------------------------------------------------------------------
    "Average_number_of_MV_multiplications_per_spinor_per_configuration": (
        "Average number of MV multiplications (per spinor per config)"
    ),
    "Average_number_of_MV_multiplications_per_spinor": (
        "Average number of MV multiplications (per spinor)"
    ),
    "Average_number_of_MV_multiplications_per_vector": (
        "Average number of MV muls per vector"
    ),
    "Number_of_MV_multiplications_for_constant_bare_mass": (
        "Number of MV muls (per spinor per config)"
    ),
    "Number_of_MV_multiplications_for_constant_PCAC_mass": (
        "Number of MV muls (per spinor per config)"
    ),
    # ---------------------------------------------------------------------------
    # Iteration counts
    # ---------------------------------------------------------------------------
    "Average_number_of_CG_iterations_per_spinor": (
        "Average # of CG iterations (per spinor)"
    ),
    "Average_number_of_MSCG_iterations_per_spinor": (
        "Average # of MSCG iterations (per spinor)"
    ),
    "Average_number_of_preconditioner_iterations_per_call": (
        "Average # of prec. iterations (per call)"
    ),
    "Average_number_of_kernel_applications_per_spinor": (
        "Average # of kernel applications (per spinor)"
    ),
    "Average_number_of_kernel_applications_per_vector": (
        "Average # of kernel applications (per vector)"
    ),
    "Total_number_of_Lanczos_iterations": "Total Lanczos iterations",
    "Total_number_of_MSCG_iterations": "Total # of MSCG iterations",
    "Total_number_of_kernel_applications": "Total # of kernel applications",
    "Final_overlap_Lanczos_iteration_count": "Overlap Lanczos iterations",
    "Number_of_deflated_modes": "# of deflated modes",
    "Number_of_kernel_modes": "# of kernel modes",
    "Kernel_modes_epsilon": "$\\epsilon_{\\text{modes}}$",
    "Deflation_Lanczos_subspace_dimension": "Deflation Lanczos subspace dim.",
    # ---------------------------------------------------------------------------
    # PCAC mass observables
    # ---------------------------------------------------------------------------
    "PCAC_mass": "$a m_{\\mathrm{PCAC}}(t)$",
    "PCAC_mass_estimate": "$a m_{\\mathrm{PCAC}}$",
    "Plateau_PCAC_mass": "$a m_{\\mathrm{PCAC}}$",
    "Jackknife_average_of_PCAC_mass_correlator": "$a m_{\\text{PCAC}}$(t)",
    "Jackknife_average_of_PCAC_mass_correlator_mean_values": "$a m_{\\text{PCAC}}$(t)",
    "PCAC_mass_jackknife_samples": "$a m_{\\text{PCAC}}$(t)",
    "PCAC_plateau_mean": r"$am_{\mathrm{PCAC}}$",
    "PCAC_plateau_error": r"$\sigma(am_{\mathrm{PCAC}})$",
    # ---------------------------------------------------------------------------
    # Pion effective mass observables
    # ---------------------------------------------------------------------------
    "Pion_effective_mass_estimate": "$a M_{\\pi}$",
    "Pion_effective_mass_estimate_squared": "$a^2 M^2_{\\pi}$",
    "Jackknife_average_of_pion_effective_mass_correlator": "$a M_{\\pi}^{\\mathrm{eff}}(t)$",
    # Lowercase: must match the dataset name in the HDF5 files
    "pion_effective_mass_jackknife_samples": "$a M_{\\pi}^{\\mathrm{eff}}(t)$",
    "Pion_effective_mass": "$a M_{\\pi}^{\\mathrm{eff}}(t)$",
    "Pion_plateau_mean": r"$a M_{\pi}$",
    "Plateau_pion_mass": r"$a M_{\pi}$",
    "Pion_plateau_error": r"$\sigma(a M_{\pi})$",
    "Pion_mass_squared": r"$a^2 M^2_{\pi}$",
    "Plateau_pion_mass_squared": r"$a^2 M^2_{\pi}$",
    # ---------------------------------------------------------------------------
    # Correlator observables
    # ---------------------------------------------------------------------------
    "Jackknife_average_of_g5_g5_correlator": ("$C_{\\gamma_5\\text{-}\\gamma_5}$(t)"),
    "Jackknife_average_of_g5_g5_correlator_mean_values": (
        "$C_{\\gamma_5\\text{-}\\gamma_5}$(t)"
    ),
    "Jackknife_average_of_g4g5_g5_correlator": (
        "$C_{\\gamma_4\\gamma_5\\text{-}\\gamma_5}$(t)"
    ),
    "Jackknife_average_of_g4g5_g5_correlator_mean_values": (
        "$C_{\\gamma_4\\gamma_5\\text{-}\\gamma_5}$(t)"
    ),
    "Jackknife_average_of_g4g5_g5_derivative_correlator": (
        "$\\partial_t C_{\\gamma_4\\gamma_5\\text{-}\\gamma_5}'(t)$"
    ),
    "Jackknife_average_of_g4g5_g5_derivative_correlator_mean_values": (
        "$\\partial_t C_{\\gamma_4\\gamma_5\\text{-}\\gamma_5}'(t)$"
    ),
    "g5g5_jackknife_samples": r"$C_{\gamma_5\text{-}\gamma_5}(t)$",
    "g4g5g5_jackknife_samples": r"$C_{\gamma_4\gamma_5\text{-}\gamma_5}(t)$",
    "g4g5g5_derivative_jackknife_samples": r"$\partial_t C_{\gamma_4\gamma_5\text{-}\gamma_5}(t)$",
    "1-1": r"$C_{\gamma_1\text{-}\gamma_1}(t)$",
    "g5-g5": r"$C_{\gamma_5\text{-}\gamma_5}(t)$",
    "g5-g4g5": r"$C_{\gamma_5\text{-}\gamma_4\gamma_5}(t)$",
    "g4g5-g5": r"$C_{\gamma_4\gamma_5\text{-}\gamma_5}(t)$",
    "g4g5-g4g5": r"$C_{\gamma_4\gamma_5\text{-}\gamma_4\gamma_5}(t)$",
    "g1-g1": r"$C_{\gamma_1\text{-}\gamma_1}(t)$",
    "g2-g2": r"$C_{\gamma_2\text{-}\gamma_2}(t)$",
    "g3-g3": r"$C_{\gamma_3\text{-}\gamma_3}(t)$",
    # ---------------------------------------------------------------------------
    # Overlap operator quality metrics
    # ---------------------------------------------------------------------------
    "Average_sign_squared_violation_values": (
        "||(sgn$^2$(X) - I)$\\eta$||$^2$ / ||$\\eta$||$^2$"
    ),
    "Sign_squared_violation_with_no_error": (
        "||(sgn$^2$(X) - I)$\\eta$||$^2$ / ||$\\eta$||$^2$"
    ),
    "Average_sign_squared_values": "||sgn$^2$(X)||$^2$",
    "Sign_squared_value_with_no_error": "||sgn$^2$(X)||$^2$",
    # TODO: Subsbsript "ov." must become "ov." upperscript
    "Average_normality_values": (
        "||$aD_{ov.}^{\\dagger} aD_{ov.} - aD_{ov.} aD_{ov.}^{\\dagger}$||$^2$"
    ),
    "Normality_with_no_error": (
        "||$aD_{ov.}^{\\dagger} aD_{ov.} - aD_{ov.} aD_{ov.}^{\\dagger}$||$^2$"
    ),
    "Average_ginsparg_wilson_relation_values": (
        "||($aD^{\\mathrm{ov}} \\gamma_5 + \\gamma_5 aD^{\\mathrm{ov}} "
        "- aD^{\\mathrm{ov}} \\gamma_5 aD^{\\mathrm{ov}})\\eta$||$^2$"
        "/||$\\eta$||$^2$"
    ),
    "Average_forward_operator_norm_squared_values": (
        "||$D\\eta$||$^2$ / ||$\\eta$||$^2$"
    ),
    "Ginsparg_wilson_relation_with_no_error": (
        "||($aD^{\\mathrm{ov}} \\gamma_5 + \\gamma_5 aD^{\\mathrm{ov}} "
        "- aD^{\\mathrm{ov}} \\gamma_5 aD^{\\mathrm{ov}})\\eta$||$^2$"
        "/||$\\eta$||$^2$"
    ),
    # ---------------------------------------------------------------------------
    # Time and order parameters
    # ---------------------------------------------------------------------------
    "time_index": "$t/a$",
    "KL_diagonal_order": "n",
    "Zolotarev_order": "n",
    "Neuberger_order": "n",
    "Rational_order": "n",
    "Number_of_Chebyshev_terms": "N",
    "Number_of_cores": "Number of cores",
    "Minimum_eigenvalue_squared": "$\\lambda_{\\text{min}}^2$",
    "Minimum_eigenvalue": "$\\lambda_{\\text{min}}$",
    "Maximum_eigenvalue_squared": "$\\lambda_{\\text{max}}^2$",
    "Leftmost_real_kernel_eigenvalue": "$\\lambda_{\\text{L}}$",
    "Condition_number": "$\\kappa_{\\mathbb{X}^2}$",
    "Overlap_lambda_min_squared": "$(\\lambda^{\\text{ov.}}_{\\text{min}})^2$",
    "Overlap_lambda_max_squared": "$(\\lambda^{\\text{ov.}}_{\\text{max}})^2$",
    "Overlap_condition_number": "$\\kappa^{\\text{ov.}}$",
    "KL_scaling_factor": "$\\mu$",
    "Rho_value": "$\\rho$",
    "Lanczos_epsilon": "$\\epsilon_{\\text{Lanczos}}$",
    "Eigensolver_epsilon": "$\\epsilon^{\\text{ov.}}_{\\text{Lanczos}}$",
    "MSCG_epsilon": "$\\epsilon_{\\text{MSCG}}$",
    "Preconditioner_order": "$n_{\\text{prec}}$",
    "Preconditioner_mass": "$am_{\\text{prec}}$",
    "Preconditioner_solver_epsilon": "$\\left(\\epsilon_{\\text{prec}}\\right)^2$",
    "Preconditioner_MSCG_epsilon": "$\\left(\\epsilon^{\\text{prec}}_{\\text{MSCG}}\\right)^2$",
    "Preconditioner_max_iterations": "$N^{\\max}_{\\text{prec}}$",
    "Preconditioner_scaling_factor": "$\\mu_{\\text{prec}}$",
    "Deflation_Lanczos_max_vectors": "$m^{\\max}_{\\text{Lanczos}}$",
    "Delta_Min": "$\\delta\\lambda_{\\text{min}}^2$",
}


# =============================================================================
# LEGEND LABELS
# =============================================================================
# Labels for legend entries and titles. Used by PlotStyleManager for
# legend configuration.

LEGEND_LABELS_BY_COLUMN_NAME = {
    "Condition_number": "$\\kappa_{\\mathbb{X}^2}=$",
    "Overlap_condition_number": "$\\kappa^{\\text{ov.}}=$",
    "Eigensolver_epsilon": "$\\epsilon^{\\text{ov.}}_{\\text{Lanczos}}$:",
    "Configuration_label": "Config. labels:",
    "KL_diagonal_order": "n=",
    "Zolotarev_order": "$n_Z=$",
    "Neuberger_order": "n=",
    "Kernel_operator_type": "Kernel:",
    "Bare_mass": "a$m_{\\text{bare}}=$",
    "Threads_per_process": "$n_{\\text{OMP}}=$",
    "Outer_solver_epsilon": "$\\epsilon_{\\text{CG}}$:",
    "Inner_solver_epsilon": "$\\epsilon_{\\text{MSCG}}$:",
    "KL_scaling_factor": "$\\mu=$",
    "Preconditioner_order": "$n_{\\text{prec}}=$",
    "Preconditioner_mass": "$am_{\\text{prec}}=$",
    "Preconditioner_solver_epsilon": "$\\left(\\epsilon_{\\text{prec}}\\right)^2$",
    "Preconditioner_MSCG_epsilon": "$\\left(\\epsilon^{\\text{prec}}_{\\text{MSCG}}\\right)^2$",
    "Preconditioner_max_iterations": "$N^{\\max}_{\\text{prec}}$=",
    "Preconditioner_scaling_factor": "$\\mu_{\\text{prec}}=$",
    "Deflation_Lanczos_max_vectors": "$m^{\\max}_{\\text{Lanczos}}=$",
    "Solver_type": "Solver type:",
    "Number_of_deflated_modes": "$k=$",
    "Number_of_kernel_modes": "$k=$",
    "Kernel_modes_epsilon": "$\\epsilon_{\\text{modes}}$:",
}

# Legend-title overrides: used instead of LEGEND_LABELS_BY_COLUMN_NAME when
# a column appears in the legend title rather than in the legend entries
# (e.g. "k=" in the entries but "# of defl. modes" in the title).
LEGEND_TITLE_LABELS_BY_COLUMN_NAME = {
    "Number_of_deflated_modes": "# of defl. modes",
    "Number_of_kernel_modes": "# of kernel modes",
}

# Columns shown without a label prefix when they are the second labeling
# variable: the legend entry reads "<value1> (<value2>)", e.g.
# "Diagonal KL (Wilson)" rather than "Diagonal KL (Kernel:Wilson)".
LEGEND_UNPREFIXED_COLUMNS = [
    "Additional_text",
    "Kernel_operator_type",
]
