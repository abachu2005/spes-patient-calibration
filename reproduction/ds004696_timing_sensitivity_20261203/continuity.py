"""Strict native-sample epoch continuity, independent of the active certifier."""
import numpy as np


# Frozen zero-based source/trial keys, event samples, boundaries and row counts.
AFFECTED = (
    ("sub-01", 21, 4, 1408367, 1411085, 12),
    ("sub-03", 10, 6, 2743589, 2744331, 12),
    ("sub-03", 18, 7, 9511618, 9513024, 11),
    ("sub-04", 9, 3, 1408503, 1409033, 11),
    ("sub-04", 38, 3, 6822814, 6823976, 12),
    ("sub-05", 11, 1, 1411265, 1411073, 12),
    ("sub-05", 40, 4, 2760775, 2764809, 11),
    ("sub-06", 1, 5, 2751399, 2754597, 12),
    ("sub-08", 24, 5, 2065754, 2068446, 12),
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked_intervals(intervals):
    ordered = sorted(intervals)
    require(all(isinstance(a, int) and isinstance(b, int) and b > a
                for a, b in ordered)
            and all(ordered[i][1] <= ordered[i + 1][0]
                    for i in range(len(ordered) - 1)), "invalid_native_intervals")
    return ordered


def epoch_checks(sample, start_sample, sample_intervals, time_intervals):
    """Separate indexed sample coverage from one-interval clock continuity.

    Intervals are half-open. Adjacent clock intervals must NOT be merged here.
    The caller establishes time intervals from verified signed block residuals.
    """
    coverage = checked_intervals(sample_intervals)
    continuous = checked_intervals(time_intervals)
    lo, hi = sample - 1024, sample + 4096
    require(lo >= start_sample, "native_start_sample")
    cursor = lo
    for a, b in coverage:
        if a <= cursor < b:
            cursor = b
        if cursor >= hi:
            break
    require(cursor >= hi, "native_gap_or_end")
    require(any(a <= lo and hi <= b for a, b in continuous),
            "native_time_discontinuity")
    return {"sample_coverage": True, "one_time_interval": True, "epoch": [lo, hi]}


def native_epoch(chunks, factor, fs, units, start_sample, intervals, samples,
                 sample_intervals=None):
    """Drop-in isolated correction; optional separate sample-coverage grid."""
    require(fs == 2048 and units == "microvolts", "native_units_frequency")
    require(np.isfinite(factor) and factor > 0, "native_conversion")
    require(len(samples) == 8 and list(samples) == sorted(set(samples)),
            "native_distinct_trials")
    require(len(chunks) == 8, "native_chunk_count")
    for sample in samples:
        epoch_checks(sample, start_sample,
                     intervals if sample_intervals is None else sample_intervals,
                     intervals)
    rows = []
    for chunk in chunks:
        x = np.asarray(chunk, dtype=float)
        require(x.shape == (5120,) and np.isfinite(x).all(),
                "native_missing_or_ragged")
        converted = x * factor
        require(np.isfinite(converted).all(), "native_conversion_overflow")
        rows.append(converted)
    return np.stack(rows)


def exclude_sources(data, record):
    """Mask whole averaged sources; preserve all arrays and original indices."""
    excluded = []
    for subject, source, trial, event, boundary, rows in AFFECTED:
        if subject != record["subject"]:
            continue
        require(record["sources"][source]["samples"][trial] == event,
                "audited_trial_event_mismatch")
        mask = data["index"][:, 0] == source
        require(int(mask.sum()) == rows, "audited_source_row_count")
        require(data["usable"][mask].all(), "audited_rows_not_originally_usable")
        excluded.extend(data["index"][mask].tolist())
        data["usable"][mask] = False
    return excluded
