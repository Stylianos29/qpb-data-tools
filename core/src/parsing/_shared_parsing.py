"""
Private shared processing utilities for data file processing scripts.

This module contains common functionality used by both parse_log_files and
parse_correlator_files.py. It is marked as private (underscore prefix) and
should not be part of the public API.
"""

import os
import pandas as pd
import h5py

from library.constants.data_types import PARAMETERS_OF_INTEGER_VALUE


def _classify_parameters_by_uniqueness(scalar_params_list):
    """
    Classify scalar parameters into constant and multivalued categories based on
    their uniqueness across all files.

    Args:
        scalar_params_list (list): List of parameter dictionaries from all files

    Returns:
        tuple: (dataframe, constant_params_dict, multivalued_params_list)
            - dataframe: pandas DataFrame of all parameters
            - constant_params_dict: Parameters with single unique value across
              files
            - multivalued_params_list: Parameters with multiple unique values
              across files
    """
    # Convert to DataFrame for analysis
    dataframe = pd.DataFrame(scalar_params_list)

    # Get unique value counts for each column. A missing value counts as a
    # distinct value: a parameter absent from some files (e.g. preconditioner
    # settings when preconditioning is off) is not constant, and must be
    # stored per file rather than as one value taken from the first file
    unique_counts = dataframe.nunique(dropna=False)

    # Classify parameters
    constant_params_list = unique_counts[unique_counts == 1].index.tolist()
    multivalued_params_list = unique_counts[unique_counts > 1].index.tolist()

    # Create dictionary of constant parameters
    constant_params_dict = {col: dataframe[col].iloc[0] for col in constant_params_list}

    return dataframe, constant_params_dict, multivalued_params_list


def _create_hdf5_group_structure(
    hdf5_file, base_directory, target_directory, logger=None
):
    """
    Creates an HDF5 group structure that mirrors the directory structure of
    target_directory beyond base_directory.

    This function iteratively creates HDF5 groups corresponding to each
    directory in target_directory after removing base_directory. If
    base_directory and target_directory are the same, no groups are created, and
    the root group is returned.

    Parameters:
        hdf5_file (h5py.File): Open HDF5 file handle. base_directory (str): The
        base directory to remove from target_directory. target_directory (str):
        The directory whose structure should be mirrored.
        logger (logging.Logger, optional): Logger instance for warnings
        (default: None).

    Returns:
        h5py.Group: The deepest group corresponding to target_directory.
    """

    # Convert both paths to their real full paths
    base_directory = os.path.realpath(base_directory)
    target_directory = os.path.realpath(target_directory)

    # Get the relative path beyond the base directory
    relative_path = os.path.relpath(target_directory, base_directory)

    # Start from the root group
    current_group = hdf5_file

    if relative_path:
        # Split the relative path into its hierarchical components
        group_hierarchy = relative_path.split(os.sep)

        # Iteratively create or retrieve groups
        for group_name in group_hierarchy:
            current_group = current_group.require_group(group_name)
    else:
        if logger:
            logger.warning(
                f"Target directory is the same as base directory: "
                "{base_directory}. No groups created."
            )

    return current_group  # Return the deepest group created (or the root group)


def _create_hdf5_structure_with_constant_params(
    hdf5_file, constant_params_dict, base_directory, target_directory, logger
):
    """
    Create HDF5 group structure and add constant parameters as attributes.

    Args:
        - hdf5_file (h5py.File): Open HDF5 file handle
        - constant_params_dict (dict): Constant parameters to store as
          attributes
        - base_directory (str): Base directory for HDF5 structure
        - target_directory (str): Target directory for HDF5 structure
        - logger: Logger instance

    Returns:
        h5py.Group: The data files set group with constant parameters as
        attributes
    """
    # Create HDF5 group structure mirroring directory hierarchy
    data_files_set_group = _create_hdf5_group_structure(
        hdf5_file, base_directory, target_directory, logger
    )

    # Add constant parameters as attributes to the second-to-deepest level
    for param_name, param_value in constant_params_dict.items():
        data_files_set_group.attrs[param_name] = param_value

    return data_files_set_group


def _coerce_integer_columns(dataframe):
    """
    Convert columns listed in PARAMETERS_OF_INTEGER_VALUE to pandas
    nullable Int64 type so they are written to CSV without a decimal
    point. Uses Int64 (nullable) rather than int to survive NaN values.
    """
    df = dataframe.copy()
    for col in PARAMETERS_OF_INTEGER_VALUE:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def _export_dataframe_to_csv(dataframe, output_path, logger, description="parameters"):
    """
    Export a pandas DataFrame to CSV file with logging.

    Args:
        - dataframe (pd.DataFrame): DataFrame to export
        - output_path (str): Full path to output CSV file
        - logger: Logger instance
        - description (str): Description for logging message
    """
    # dataframe.to_csv(output_path, index=False)
    _coerce_integer_columns(dataframe).to_csv(output_path, index=False)
    logger.info(
        f"Extracted {description} are stored in the "
        f"'{os.path.basename(output_path)}' file."
    )


def _export_arrays_to_hdf5_with_proper_structure(
    constant_params_dict,
    multivalued_params_list,
    arrays_dict,
    scalar_params_list,
    hdf5_path,
    base_directory,
    target_directory,
    logger,
    description="arrays",
):
    """
    Export arrays to HDF5 file following the project's structure protocol.

    This function implements the correct HDF5 structure:
    - Second-to-deepest level: constant parameters as attributes
    - File-level groups: multivalued parameters as attributes + arrays as
      datasets

    Args:
        - constant_params_dict (dict): Constant parameters to store as
          attributes at second-to-deepest level
        - multivalued_params_list (list): Names of parameters that vary across
          files
        - arrays_dict (dict): Dictionary with structure {filename: {array_name:
          numpy_array, ...}}
        - scalar_params_list (list): List of all scalar parameter dictionaries
          per file
        - hdf5_path (str): Full path to output HDF5 file
        - base_directory (str): Base directory for HDF5 structure
        - target_directory (str): Target directory for HDF5 structure
        - logger: Logger instance
        - description (str): Description for logging message
    """
    # Create a lookup dictionary for quick access to each file's parameters
    file_params_lookup = {params["Filename"]: params for params in scalar_params_list}

    with h5py.File(hdf5_path, "w") as hdf5_file:
        # Create HDF5 structure with constant parameters at second-to-deepest level
        data_files_set_group = _create_hdf5_structure_with_constant_params(
            hdf5_file, constant_params_dict, base_directory, target_directory, logger
        )

        # Create file-level groups and store arrays + multivalued parameters
        for filename, arrays in arrays_dict.items():
            file_group = data_files_set_group.create_group(filename)

            # Get this file's scalar parameters
            file_params = file_params_lookup.get(filename, {})

            # Add ONLY multivalued parameters as attributes to the file group
            for param_name in multivalued_params_list:
                if param_name in file_params:
                    file_group.attrs[param_name] = file_params[param_name]

            # Store arrays as datasets
            for array_name, array_data in arrays.items():
                file_group.create_dataset(array_name, data=array_data)

    logger.info(
        f"Extracted {description} are stored in the "
        f"'{os.path.basename(hdf5_path)}' file."
    )


def _check_parameter_mismatches(
    source1_params,
    source2_params,
    context_info,
    logger,
    source1_name="source1",
    source2_name="source2",
):
    """
    Check for mismatches between two parameter dictionaries and log warnings.

    Args:
        - source1_params (dict): First set of parameters
        - source2_params (dict): Second set of parameters
        - context_info (str): Context information for logging (e.g., filename)
        - logger: Logger instance
        - source1_name (str): Name of first source for logging
        - source2_name (str): Name of second source for logging
    """
    for param_name in source1_params.keys() & source2_params.keys():
        if source1_params[param_name] != source2_params[param_name]:
            logger.warning(
                f"Mismatch for '{param_name}' parameter in {context_info}. "
                f"{source1_name} value: {source1_params[param_name]}, "
                f"{source2_name} value: {source2_params[param_name]}."
            )
