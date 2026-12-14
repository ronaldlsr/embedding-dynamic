"""Re-referencing of a (channels, samples) array. Rows keep their order."""
import numpy as np


def to_channels(data, reference_rows):
    """Subtract the mean of the rows ``reference_rows`` from every row."""
    data = np.asarray(data)
    rows = list(reference_rows)
    if not rows:
        raise ValueError("no reference channel")
    return data - data[rows].mean(0, keepdims=True)


def to_average(data, rows=None):
    """Subtract the mean over ``rows`` (all rows if None) from every row."""
    data = np.asarray(data)
    ref = data.mean(0, keepdims=True) if rows is None else data[list(rows)].mean(0, keepdims=True)
    return data - ref


def bipolar(data, plus, minus):
    """Row ``plus`` minus row ``minus``."""
    data = np.asarray(data)
    return data[plus] - data[minus]
