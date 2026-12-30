"""
Unit test for the HDF5 rule that averages the preconditioner iteration counts
over the preconditioner calls of each run.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.processing._param_transform_config import HDF5_PROCESSING_RULES
from src.processing._param_transform_engine import HDF5ParameterProcessor

DATASET = "Number_of_preconditioner_iterations"
COLUMN = "Average_number_of_preconditioner_iterations_per_call"
COUNTS = {
    "preconditioned.txt": np.array([2, 8, 16, 22]),
    "unpreconditioned.txt": np.array([]),
}


def test_average_over_calls():
    dataframe = pd.DataFrame(
        {"Filename": list(COUNTS), "Main_program_type": ["invert"] * 2}
    )
    analyzer = SimpleNamespace(list_of_output_quantity_names_from_hdf5=[DATASET])
    processor = HDF5ParameterProcessor(analyzer, dataframe)
    processor._extract_dataset_to_dict = lambda name: COUNTS
    processor._process_hdf5_dataset(DATASET, HDF5_PROCESSING_RULES[DATASET])

    averaged, missing = processor.dataframe[COLUMN]
    assert averaged == pytest.approx((12.0, np.sqrt(232 / 3) / 2))
    assert pd.isna(missing)
