from typing import Iterable, Optional
import math
import re

from matplotlib.mathtext import MathTextParser

from library.constants.data_types import PARAMETERS_WITH_EXPONENTIAL_FORMAT


class PlotTitleBuilder:
    """
    Constructs plot titles from metadata following specific formatting
    rules.

    This class handles the construction of informative plot titles by
    combining metadata from experimental parameters, with special
    handling for scientific notation, parameter exclusion, and title
    wrapping.

    The title building process:
    1. Optional leading substring
    2. Special overlap/kernel parameters with hierarchical formatting
    3. Remaining tunable parameters with proper labeling
    4. Automatic wrapping for long titles

    Examples:
        Simple title: "Temperature=300.00, Pressure=1.50"

        Complex title: "Chebyshev Wilson 50, Temperature 300.00,
        Pressure 1.50"

        Wrapped  title: "Chebyshev Wilson 50, Temperature
        300.00,\nPressure 1.50"
    """

    # Processing stores the outer solver's tolerance as CG_epsilon
    # whatever solver ran. In a title, its label follows Solver_type:
    # with Solver_type "BiCGStab" the label is the one for
    # "BiCGStab_epsilon".
    SOLVER_DEPENDENT_EPSILONS = {"CG_epsilon", "Outer_solver_epsilon"}

    def __init__(
        self,
        title_labels: dict,
        title_number_format: str = ".2f",
        title_exponential_format: str = ".0e",
        excluded_parameters: Optional[Iterable[str]] = None,
        included_parameters: Optional[Iterable[str]] = None,
    ):
        """
        Initialize the title builder with label mappings and formatting
        options.

        Parameters:
        -----------
        title_labels : dict
            Maps parameter names to human-readable labels for titles.
            E.g., {"temperature": "Temperature (K)", "pressure":
            "Pressure (Pa)"}
        title_number_format : str, optional
            Format string for regular numeric values. Default is ".2f"
            for 2 decimal places. Examples: ".2f", ".3g", ".1e"
        title_exponential_format : str, optional
            Format string for parameters requiring exponential notation.
            Default is ".0e" for clean exponential display. Examples:
            ".0e", ".1e", ".2e"
        excluded_parameters : iterable of str, optional
            Parameters to leave out of every title this builder builds,
            on top of those passed to build() as excluded. Meant for
            per-set settings, such as those of a set's YAML file.
        included_parameters : iterable of str, optional
            Parameters never left out of a title, even if passed to
            build() as excluded or listed in excluded_parameters.
        """
        self.title_labels = title_labels
        self.excluded_parameters = frozenset(excluded_parameters or ())
        self.included_parameters = frozenset(included_parameters or ())
        self.title_number_format = title_number_format
        self.title_exponential_format = title_exponential_format

    def build(
        self,
        metadata_dict: dict,
        tunable_params: list,
        excluded: Optional[set] = None,
        leading_substring: Optional[str] = None,
        title_from_columns: Optional[list] = None,
        wrapping_length: int = 80,
        output_quantities: Optional[dict] = None,
    ) -> str:
        """
        Build a plot title from metadata following the structured
        format.

        Parameters:
        -----------
        metadata_dict : dict
            Dictionary containing parameter values for this plot group.
            May include special keys like "Overlap_operator_method" and
            "Kernel_operator_type" which get special positioning.
        tunable_params : list
            List of all tunable parameter names that could appear in
            titles.
        excluded : set, optional
            Set of parameter names to exclude from the title (e.g.,
            parameters used for grouping or labeling that shouldn't
            appear in titles). The builder's excluded_parameters are
            added to it and its included_parameters removed from it.
        leading_substring : str, optional
            Optional leading string to prepend to the title.
        title_from_columns : list, optional
            If provided, creates a simple title using only these
            columns, bypassing the complex title building logic.
        wrapping_length : int, optional
            Maximum length before wrapping. Set to 0 to disable
            wrapping. Default is 80 characters.
        output_quantities : dict, optional
            Output quantities to append after the tunable parameters,
            as {name: value}. The caller is responsible for ensuring
            each value is representative of the whole plot (e.g. that
            it is constant across the plotted data).

        Returns:
        --------
        str
            A formatted title string, potentially with newlines for
            wrapping.

        Example:
            >>> builder = PlotTitleBuilder({"temp": "Temperature (K)"})
            >>> metadata = {"Overlap_operator_method": "Chebyshev", "temp": 300}
            >>> builder.build(metadata, ["temp"])
            'Chebyshev, Temperature (K)=300.00'
        """
        # Shortcut for simple title from selected columns
        if title_from_columns:
            # Requested output quantities are shown even if not listed
            output_quantities = output_quantities or {}
            columns = list(title_from_columns) + [
                q for q in output_quantities if q not in title_from_columns
            ]
            return self._build_simple_title(
                {**metadata_dict, **output_quantities}, columns
            )

        title_parts = []
        excluded = (
            set(excluded or ()) | self.excluded_parameters
        ) - self.included_parameters

        # Add leading substring
        if leading_substring:
            title_parts.append(leading_substring)

        # Handle special overlap/kernel logic
        title_parts.extend(self._overlap_kernel_parts(metadata_dict, excluded))

        # Add remaining tunable parameters
        title_parts.extend(
            self._parameter_parts(
                metadata_dict, tunable_params, excluded, output_quantities
            )
        )

        # Finalize title
        full_title = " ".join(title_parts).strip().rstrip(",")

        # Wrap if needed
        if wrapping_length and len(full_title) > wrapping_length:
            full_title = self._wrap_title(full_title, wrapping_length)

        return full_title

    def _build_simple_title(self, metadata_dict: dict, columns: list) -> str:
        """
        Build a simple title from selected columns only.

        This bypasses the complex title building logic and creates a
        straightforward title using only the specified columns.

        Parameters:
        -----------
        metadata_dict : dict
            Dictionary containing parameter values
        columns : list
            List of column names to include in the title

        Returns:
        --------
        str
            Simple comma-separated title
        """
        parts = []
        for col in columns:
            value = metadata_dict.get(col)
            if value is None:
                continue
            label = self._label(col, metadata_dict)
            formatted_value = self._format_value(col, value)

            if "Kernel_operator_type" in col:
                parts.append(f"{formatted_value} Kernel")
            elif "Overlap_operator_method" in col:
                parts.append(f"{formatted_value}")
            else:
                parts.append(f"{label}={formatted_value}")
        return ", ".join(parts)

    def _overlap_kernel_parts(self, metadata: dict, excluded: set) -> list:
        """
        Get title parts for overlap operator and kernel parameters.

        Handles the hierarchical structure:
            - Overlap method (Chebyshev/KL/Bare)
            - Kernel type (Wilson/Brillouin)
            - Method-specific parameters (Chebyshev terms, KL order)

        Parameters:
        -----------
        metadata : dict
            Dictionary containing parameter values
        excluded : set
            Set of parameters to exclude from title

        Returns:
        --------
        list
            List of formatted title parts for overlap/kernel parameters
        """
        parts = []
        overlap_method = metadata.get("Overlap_operator_method")
        kernel_type = metadata.get("Kernel_operator_type")

        # Build the title part independently for each parameter
        components = []

        # Add overlap method if present and not excluded
        if overlap_method and "Overlap_operator_method" not in excluded:
            components.append(str(overlap_method))

        # Add kernel type if present and not excluded (INDEPENDENT CHECK)
        if kernel_type and "Kernel_operator_type" not in excluded:
            components.append(str(kernel_type))

        # Add method-specific parameters only if overlap_method exists and is not excluded
        if overlap_method and "Overlap_operator_method" not in excluded:
            if overlap_method == "Chebyshev":
                terms = metadata.get("Number_of_Chebyshev_terms")
                if terms is not None and "Number_of_Chebyshev_terms" not in excluded:
                    components.append("N=" + str(terms))
            elif overlap_method == "Diagonal KL":
                # Try method-specific parameter first
                order = metadata.get("KL_diagonal_order")
                param_excluded = "KL_diagonal_order" in excluded

                # Fall back to generic Rational_order if method-specific not available
                if order is None:
                    order = metadata.get("Rational_order")
                    param_excluded = "Rational_order" in excluded

                if order is not None and not param_excluded:
                    components.append("n=" + str(order))
            elif overlap_method == "Upper-Diagonal KL":
                # Try method-specific parameter first
                order = metadata.get("Neuberger_order")
                param_excluded = "Neuberger_order" in excluded

                # Fall back to generic Rational_order if method-specific not available
                if order is None:
                    order = metadata.get("Rational_order")
                    param_excluded = "Rational_order" in excluded

                if order is not None and not param_excluded:
                    components.append("n=" + str(order))
            elif overlap_method == "Zolotarev":
                # Try method-specific parameter first
                order = metadata.get("Zolotarev_order")
                param_excluded = "Zolotarev_order" in excluded

                # Fall back to generic Rational_order if method-specific not available
                if order is None:
                    order = metadata.get("Rational_order")
                    param_excluded = "Rational_order" in excluded

                if order is not None and not param_excluded:
                    components.append("n=" + str(order))

        # Only add to parts if we have something to show
        if components:
            parts.append(" ".join(components) + ",")

        return parts

    def _parameter_parts(
        self,
        metadata: dict,
        tunable_params: list,
        excluded: set,
        output_quantities: Optional[dict] = None,
    ) -> list:
        """
        Get title parts for remaining tunable parameters.

        Processes all tunable parameters except those already handled
        by the overlap/kernel logic or explicitly excluded.

        Parameters:
        -----------
        metadata : dict
            Dictionary containing parameter values
        tunable_params : list
            List of all tunable parameter names
        excluded : set
            Set of parameters to exclude
        output_quantities : dict, optional
            Output quantities {name: value} appended after the tunable
            parameters (but before Additional_text)

        Returns:
        --------
        list
            List of formatted parameter strings
        """
        parts = []

        # Add these special parameters to excluded set to avoid duplication
        special_params = {
            "Overlap_operator_method",
            "Kernel_operator_type",
            "Number_of_Chebyshev_terms",
            "KL_diagonal_order",
            "Zolotarev_order",
            "Neuberger_order",
            "Rational_order",
        }

        additional_text_part = None  # held aside, appended at the end

        for param_name in tunable_params:
            if (
                param_name in excluded
                or param_name not in metadata
                or param_name in special_params
            ):
                continue

            value = metadata[param_name]

            if isinstance(value, float) and not math.isfinite(value):
                continue  # skip NaN/inf values from title (existing fix)

            if param_name == "Additional_text":
                # No label — just the value, deferred to end
                additional_text_part = str(value).rstrip(",")
                continue

            label = self._label(param_name, metadata)
            formatted_value = self._format_value(param_name, value)
            parts.append(f"{label}={formatted_value},")

        for name, value in (output_quantities or {}).items():
            label = self.title_labels.get(name, name)
            parts.append(f"{label}={self._format_value(name, value)},")

        # Append Additional_text value (no label) after all other params
        if additional_text_part:
            parts.append(f"{additional_text_part},")

        return parts

    def _label(self, param_name: str, metadata: dict) -> str:
        """
        Return the title label of a parameter.

        For the outer solver's tolerance, the label names the solver
        given by metadata["Solver_type"] (e.g. epsilon_BiCGStab), if
        a label "<Solver_type>_epsilon" exists. Otherwise the label is
        the one in title_labels, or the parameter name itself.
        """
        if param_name in self.SOLVER_DEPENDENT_EPSILONS:
            solver = metadata.get("Solver_type")
            if isinstance(solver, str) and solver:
                solver_label = self.title_labels.get(f"{solver}_epsilon")
                if solver_label:
                    return solver_label
        return self.title_labels.get(param_name, param_name)

    def _format_value(self, param_name: str, value) -> str:
        """
        Format a value for display in title.

        Applies the configured number formatting to numeric values and
        converts other types to strings. Uses exponential formatting for
        parameters specified in PARAMETERS_WITH_EXPONENTIAL_FORMAT.
        Parameters defined as integers are formatted without decimal places.

        Parameters:
        -----------
        param_name : str
            Name of the parameter (used to determine formatting type)
        value : any
            The value to format

        Returns:
        --------
        str
            Formatted string representation
        """
        # Import here to avoid circular dependency
        from library.constants.data_types import PARAMETERS_OF_INTEGER_VALUE

        if isinstance(value, (int, float)):
            # Check if parameter is defined as integer type. A missing
            # value (NaN) has no integer form, so it is formatted as is.
            if (
                param_name in PARAMETERS_OF_INTEGER_VALUE or isinstance(value, int)
            ) and math.isfinite(value):
                return str(int(value))

            # Float formatting
            if param_name in PARAMETERS_WITH_EXPONENTIAL_FORMAT:
                return format(value, self.title_exponential_format)
            return format(value, self.title_number_format)

        return str(value)

    def _wrap_title(self, title: str, max_length: int) -> str:
        """
        Wrap title at a comma nearest to max_length, or near the middle
        if not possible.

        Attempts to find a natural break point (comma) near the desired
        length. If no suitable comma is found, falls back to wrapping
        near the middle.

        Parameters:
        -----------
        title : str
            The title string to wrap
        max_length : int
            Target maximum length before wrapping

        Returns:
        --------
        str
            Title with newline inserted at the best wrap point
        """
        comma_positions = [pos for pos, char in enumerate(title) if char == ","]
        if not comma_positions:
            return title

        # Find the comma closest to max_length
        split_pos = min(comma_positions, key=lambda x: abs(x - max_length))

        # If max_length is too far from any comma, fall back to the middle
        if abs(split_pos - max_length) > max_length // 4:
            split_pos = min(comma_positions, key=lambda x: abs(x - len(title) // 2))

        return title[: split_pos + 1] + "\n" + title[split_pos + 1 :]

    # Tokens inside a mathtext segment, in matching priority:
    # \text{..} | kept as-is | operator names | commands | letters | digits
    _MATH_TOKEN = re.compile(
        r"\\text\{([^}]*)\}"
        r"|(\\mathbb\{[^}]*\}|\\left.|\\right.)"
        r"|\\(max|min|log|exp)\b"
        r"|(\\[A-Za-z]+)"
        r"|([A-Za-z])"
        r"|([0-9]+)"
    )
    _math_parser = MathTextParser("path")

    @classmethod
    def embolden_math(cls, title: str, replace_blackboard: bool = False) -> str:
        """
        Make the mathtext segments of a title bold.

        Matplotlib's weight="bold" does not apply to $...$ segments, so
        labels like $\\kappa_{\\mathbb{X}^2}$ stay light in a bold
        title. Each symbol is wrapped individually (\\boldsymbol for
        letters and commands, \\mathbf for \\text{} and digits), since
        mathtext's \\boldsymbol only bolds a single atom. Blackboard
        letters have no bold glyphs and are left unchanged. A segment
        that fails to parse after conversion is kept as it was.

        If replace_blackboard is True, \\mathbb{..} is turned into
        \\mathbf{..} so it is bold too, at the cost of changing the
        symbol (e.g. 𝕏 becomes a bold X).
        """

        def bold_token(match):
            text, keep, operator, command, letter, digits = match.groups()
            if text is not None:
                return r"\mathbf{" + text + "}"
            if keep:
                if replace_blackboard and keep.startswith(r"\mathbb"):
                    return r"\mathbf" + keep[len(r"\mathbb") :]
                return keep
            if operator:
                return r"\mathbf{" + operator + "}"
            if command or letter:
                return r"\boldsymbol{" + (command or letter) + "}"
            return r"\mathbf{" + digits + "}"

        def bold_segment(match):
            candidate = "$" + cls._MATH_TOKEN.sub(bold_token, match.group(1)) + "$"
            try:
                cls._math_parser.parse(candidate)
            except ValueError:
                return match.group(0)
            return candidate

        return re.sub(r"\$(.+?)\$", bold_segment, title)

    def set_number_format(self, format_string: str) -> None:
        """
        Update the number formatting for future title builds.

        Parameters:
        -----------
        format_string : str
            New format string for regular numbers (e.g., ".3f", ".2e",
            ".4g")
        """
        self.title_number_format = format_string

    def set_exponential_format(self, format_string: str) -> None:
        """
        Update the exponential formatting for future title builds.

        Parameters:
        -----------
        format_string : str
            New format string for exponential numbers (e.g., ".0e",
            ".1e", ".2e")
        """
        self.title_exponential_format = format_string

    def update_labels(self, new_labels: dict) -> None:
        """
        Update or add new label mappings.

        Parameters:
        -----------
        new_labels : dict
            Dictionary of parameter_name -> label mappings to add/update
        """
        self.title_labels.update(new_labels)
