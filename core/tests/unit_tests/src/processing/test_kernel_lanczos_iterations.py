"""
Unit tests for the HDF5 rule that gives kernel eigenvalue estimation runs
their Total_number_of_Lanczos_iterations: the last per-iteration count.

The rule is restricted to that program type: Chebyshev/Zolotarev programs
print the same per-iteration lines only every 100 iterations, and their
total is parsed directly, so it must not be overwritten.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.processing._param_transform_config import HDF5_PROCESSING_RULES
from src.processing._param_transform_engine import HDF5ParameterProcessor

DATASET = "Lanczos_iterations_running_count"
RUNNING_COUNTS = {
    "converged.txt": np.arange(3, 789),
    "capped.txt": np.arange(3, 1001),
}


def _process(dataframe):
    analyzer = SimpleNamespace(list_of_output_quantity_names_from_hdf5=[DATASET])
    processor = HDF5ParameterProcessor(analyzer, dataframe)
    processor._extract_dataset_to_dict = lambda name: RUNNING_COUNTS
    processor._process_hdf5_dataset(DATASET, HDF5_PROCESSING_RULES[DATASET])
    return processor.dataframe


def test_kernel_eigens_total_is_last_iteration():
    df = _process(
        pd.DataFrame(
            {
                "Filename": ["converged.txt", "capped.txt"],
                "Main_program_type": ["kernel_eigenvalue_estimation"] * 2,
            }
        )
    )
    assert df["Total_number_of_Lanczos_iterations"].tolist() == [788, 1000]


def test_other_programs_keep_their_parsed_total():
    df = _process(
        pd.DataFrame(
            {
                "Filename": ["converged.txt", "capped.txt"],
                "Main_program_type": ["invert"] * 2,
                "Total_number_of_Lanczos_iterations": [148, 151],
            }
        )
    )
    assert df["Total_number_of_Lanczos_iterations"].tolist() == [148, 151]
