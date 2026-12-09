"""Isolated descriptive raw QC. No rejection thresholds, inference or refitting."""
import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np

FS = 2048
T = np.arange(-1024, 4096) / FS
BASE = (T >= -.5) & (T < -.05)
WINDOWS = ((.02, .10), (.10, .25), (.25, .5), (.5, 1.), (1., 2.))
MASKS = [(T >= a) & (T < b) for a, b in WINDOWS]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def strict(samples, header):
    return all(any(a <= s - 1024 and s + 4096 <= b for a, b in header["intervals"])
               for s in samples)


def convert(chunks, gain):
    x = np.asarray(chunks, dtype=np.float64)
    assert x.shape == (8, 5120) and np.isfinite(x).all()
    assert np.isfinite(gain) and gain > 0
    return x * gain


def targets(a, b):
    x = a - b
    x -= np.median(x[:, BASE], axis=1)[:, None]
    means = np.stack((x.mean(0), x[::2].mean(0), x[1::2].mean(0)))
    y = np.array([[np.log1p(np.mean(z[m] ** 2)) for m in MASKS] for z in means])
    return x, y


def correlation(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def distribution(x):
    x = np.asarray(x).ravel()
    return dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"),
                    map(float, np.quantile(x, [0, .05, .25, .5, .75, .95, 1]))))


def line_fraction(x, frequency):
    """Fraction explained by intercept + sine/cosine in short baseline.

    Not a spectral noise-floor estimate; 50/60 Hz are separate candidate fits.
    """
    t = T[BASE]
    design = np.column_stack((np.ones(len(t)), np.sin(2*np.pi*frequency*t),
                              np.cos(2*np.pi*frequency*t)))
    z = x[:, BASE]
    fit = (design @ np.linalg.lstsq(design, z.T, rcond=None)[0]).T
    energy = np.sum((z-z.mean(1)[:, None])**2, axis=1)
    return np.divide(np.sum((fit-fit.mean(1)[:, None])**2, axis=1), energy,
                     out=np.zeros(8), where=energy > 0)


def longest_plateau(z):
    equal = np.diff(z) == 0
    edges = np.flatnonzero(np.r_[True, ~equal, True])
    return int(np.diff(edges).max())


def diagnostics(a, b, counts_a, counts_b):
    x, y = targets(a, b)
    z = x[:, BASE]
    mean = x.mean(0)
    trial_energy = np.array([[np.mean(v[m]**2) for m in MASKS] for v in x])
    # Empirical variance-of-the-mean proxy; independence/stationarity not asserted.
    variance = np.array([np.mean(np.var(x[:, m], axis=0, ddof=1))/8 for m in MASKS])
    baseline_rms = np.sqrt(np.mean(z**2, axis=1))
    time = T[BASE] - T[BASE].mean()
    slopes = z @ time / (time @ time)
    baseline_halves = np.array_split(np.flatnonzero(BASE), 2)
    baseline_shift = np.median(x[:, baseline_halves[1]], axis=1) - np.median(x[:, baseline_halves[0]], axis=1)
    raw = a-b
    trial_medians = np.median(raw[:, BASE], axis=1)
    # Exact digital extremes and repeated values are diagnostics, NOT ADC clipping labels.
    digital = np.stack((counts_a, counts_b))
    at_extrema = (digital == digital.min(axis=2, keepdims=True)) | (digital == digital.max(axis=2, keepdims=True))
    result = {
        "baseline_trial_rms_uv": baseline_rms,
        "baseline_trial_median_uv": trial_medians,
        "baseline_half_shift_uv": baseline_shift,
        "baseline_slope_uv_per_s": slopes,
        "baseline_mean_log_energy": np.log1p(np.mean(mean[BASE]**2)),
        "baseline_trial_log_energy_mean": np.mean(np.log1p(baseline_rms**2)),
        "baseline_rms_max_min_ratio": float(baseline_rms.max()/max(baseline_rms.min(), np.finfo(float).tiny)),
        "baseline_line50_fraction": line_fraction(x, 50),
        "baseline_line60_fraction": line_fraction(x, 60),
        "trial_median_drift_r": correlation(np.arange(8), trial_medians),
        "trial_baseline_rms_drift_r": correlation(np.arange(8), baseline_rms),
        "early_peak_uv": float(np.max(np.abs(x[:, (T >= 0) & (T < .02)]))),
        "window_peak_uv": np.array([np.max(np.abs(x[:, m])) for m in MASKS]),
        "window_target": y[0],
        "window_mean_trial_log_energy": np.mean(np.log1p(trial_energy), axis=0),
        "window_variance_mean_proxy_log_energy": np.log1p(variance),
        "window_target_minus_variance_proxy": y[0]-np.log1p(variance),
        "window_first4_last4_target_difference": np.array([
            np.log1p(np.mean(x[4:, m].mean(0)**2))-np.log1p(np.mean(x[:4, m].mean(0)**2)) for m in MASKS]),
        "window_baseline_drift_r": np.array([correlation(baseline_rms, trial_energy[:, w])
                                             if correlation(baseline_rms, trial_energy[:, w]) is not None
                                             else np.nan for w in range(5)]),
        "digital_local_extrema_fraction": float(at_extrema.mean()),
        "digital_longest_plateau_samples": max(longest_plateau(v) for channel in digital for v in channel),
        "digital_abs_max_count": float(np.max(np.abs(digital))),
    }
    return result, y


def summary(index, values):
    result = {"rows": len(index), "sources": len(set(index[:, 0])),
              "receivers": len(set(index[:, 1])), "distributions": {}, "window_associations": {}}
    for key, x in values.items():
        finite = x[np.isfinite(x)]
        result["distributions"][key] = distribution(finite) if finite.size else None
        if x.ndim == 2 and x.shape[1] == 5:
            result["distributions"][key] = [distribution(x[:, w][np.isfinite(x[:, w])]) for w in range(5)]
    target = values["window_target"]
    predictors = {
        "baseline_mean_log_energy": values["baseline_mean_log_energy"],
        "baseline_trial_log_energy_mean": values["baseline_trial_log_energy_mean"],
        "baseline_shift_abs_mean": np.abs(values["baseline_half_shift_uv"]).mean(1),
        "baseline_line50_fraction_mean": values["baseline_line50_fraction"].mean(1),
        "baseline_line60_fraction_mean": values["baseline_line60_fraction"].mean(1),
        "early_peak_log1p": np.log1p(values["early_peak_uv"]),
        "baseline_rms_max_min_ratio": values["baseline_rms_max_min_ratio"],
    }
    for key, predictor in predictors.items():
        centered_p, centered_y = predictor.copy(), target.copy()
        for receiver in set(index[:, 1]):
            m = index[:, 1] == receiver
            centered_p[m] -= predictor[m].mean()
            centered_y[m] -= target[m].mean(0)
        # Source-level aggregation avoids presenting dependent receiver rows as samples.
        groups = [index[:, 0] == s for s in sorted(set(index[:, 0]))]
        sp = np.array([predictor[g].mean() for g in groups])
        sy = np.array([target[g].mean(0) for g in groups])
        result["window_associations"][key] = {
            "row_pearson_r": [correlation(predictor, target[:, w]) for w in range(5)],
            "within_receiver_pearson_r": [correlation(centered_p, centered_y[:, w]) for w in range(5)],
            "source_mean_pearson_r": [correlation(sp, sy[:, w]) for w in range(5)]}
    result["baseline_source_mean_log_energy_distribution"] = distribution(
        [values["baseline_mean_log_energy"][index[:, 0] == s].mean() for s in set(index[:, 0])])
    return result


def header_from_session(md):
    section = md["section_2"]
    scalar = lambda k: section[k][0].item()
    rows = sorted((int(z["start_sample"]), int(z["start_sample"]+z["number_of_samples"]), int(z["start_time"]))
                  for segment in md["segments"].values() for z in segment["indices"])
    intervals, previous = [], None
    for a, b, timestamp in rows:
        contiguous = previous is not None and abs(timestamp-previous[2]-(a-previous[0])/FS*1e6) <= 1000
        if intervals and a == intervals[-1][1] and contiguous:
            intervals[-1][1] = b
        else:
            intervals.append([a, b])
        previous = (a, b, timestamp)
    return {"units_conversion_factor": scalar("units_conversion_factor"),
            "sampling_frequency": scalar("sampling_frequency"), "start_sample": scalar("start_sample"),
            "number_of_samples": scalar("number_of_samples"), "intervals": intervals,
            "first_block_time": rows[0][2]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--producer-dir", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    assert out != root and root not in out.parents, "output must be outside retained input root"
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.producer_dir))
    producer = importlib.import_module("ds004696_preprocess_certified")
    helper = importlib.import_module("ds004696_certify")
    from pymef.mef_session import MefSession
    import pymef.mef_file.pymef3_file as reader
    bound = [root/"frozen-acquisition-plan.json", Path(__file__), Path(producer.__file__),
             Path(helper.__file__), Path(reader.__file__)]
    records = json.loads((root/"frozen-acquisition-plan.json").read_text())
    bound += [root/f"{r['subject']}-targets.npz" for r in records]
    bound += [root/"producer-receipts"/f"{r['subject']}.json" for r in records]
    hashes = {str(p): digest(p) for p in bound}
    save(out/"start.json", {"scope": "descriptive research QC; no thresholds, exclusions, transformations or model fitting tuned to outcomes",
         "hashes": hashes, "windows_sample_counts": [int(m.sum()) for m in MASKS],
         "baseline_sample_count": int(BASE.sum()), "aggregation": "8-trial mean then log1p mean squared amplitude in microvolts",
         "variance_proxy": "sample trial variance / 8, descriptive only; not physiological noise floor",
         "line_noise": "separate 50/60 Hz sinusoidal explained variance, 0.45s baseline, no filtering",
         "plateaus": "local extrema and repeated integer values, no known ADC rail assumed",
         "numpy": np.__version__})
    reports, extraction, rejected = {}, [], []
    for r in records:
        patient = r["subject"]
        receipt = json.loads((root/"producer-receipts"/f"{patient}.json").read_text())
        assert digest(Path(producer.__file__)) == receipt["producer_sha256"]
        assert digest(root/f"{patient}-targets.npz") == receipt["cache_sha256"]
        for key, expected in receipt["raw_hashes"].items():
            path = root/"raw"/key.removeprefix("ds004696/")
            assert digest(path) == expected, f"raw hash mismatch: {key}"
        session = MefSession(str(root/"raw"/r["recording_dir"]), password="", read_metadata=True)
        metrics, indices, errors, max_error, max_half_error = [], [], [], 0., 0.
        with np.load(root/f"{patient}-targets.npz") as cache:
            cached = {tuple(k): (v, h) for k, v, h in zip(cache["index"], cache["y"], cache["halves"])}
        try:
            live_headers = {}
            for channel in r["selected_channels"]:
                live = header_from_session(session.session_md["time_series_channels"][channel])
                old = receipt["headers"][channel]
                assert all(live[k] == old[k] for k in live), f"header mismatch {patient} {channel}"
                assert live["sampling_frequency"] == FS
                live_headers[channel] = live
            save(out/f"{patient}-live-headers.json", live_headers)
            for si, source in enumerate(r["sources"]):
                retained = [ri for ri in source["receivers"] if (si, ri) in cached]
                channels = sorted({c for ri in retained for c in r["receivers"][ri]})
                if not all(strict(source["samples"], live_headers[c]) for c in channels):
                    rejected.append({"patient": patient, "source": si, "rows": len(retained)})
                    continue
                counts, traces = {}, {}
                for channel in channels:
                    chunks = [session.read_ts_channels_sample([channel], [[s-1024, s+4096]])[0]
                              for s in source["samples"]]
                    h = receipt["headers"][channel]
                    counts[channel] = np.asarray(chunks, dtype=np.float64)
                    traces[channel] = convert(chunks, h["units_conversion_factor"])
                    if si in (0, len(r["sources"])-1):
                        original = helper.native_epoch(chunks, h["units_conversion_factor"], FS,
                                                       h["units_description"], h["start_sample"],
                                                       [tuple(i) for i in h["intervals"]], source["samples"])
                        assert np.array_equal(original, traces[channel])
                        reread = session.read_ts_channels_sample([channel], [[source["samples"][0]-1024,
                                                                              source["samples"][0]+4096]])[0]
                        assert np.array_equal(reread, counts[channel][0])
                        extraction.append({"patient": patient, "source": si, "channel": channel,
                                           "counts_sha256": hashlib.sha256(counts[channel].tobytes()).hexdigest(),
                                           "gained_sha256": hashlib.sha256(original.tobytes()).hexdigest()})
                for ri in retained:
                    a, b = r["receivers"][ri]
                    values, y = diagnostics(traces[a], traces[b], counts[a], counts[b])
                    original_y, original_h = helper.waveform_targets(traces[a], traces[b])
                    assert np.array_equal(y[0], original_y) and np.array_equal(y[1:], original_h)
                    old_y, old_h = cached[(si, ri)]
                    max_error = max(max_error, float(np.max(np.abs(y[0]-old_y))))
                    max_half_error = max(max_half_error, float(np.max(np.abs(y[1:]-old_h))))
                    assert np.allclose(y[0], old_y, rtol=0, atol=1e-12)
                    assert np.allclose(y[1:], old_h, rtol=0, atol=1e-12)
                    metrics.append(values)
                    indices.append([si, ri])
                print("SOURCE", patient, si, len(indices), flush=True)
        finally:
            session.close()
        index = np.asarray(indices, dtype=int)
        arrays = {k: np.asarray([m[k] if m[k] is not None else np.nan for m in metrics]) for k in metrics[0]}
        np.savez_compressed(out/f"{patient}-qc.npz", index=index, **arrays)
        reports[patient] = summary(index, arrays)
        reports[patient]["target_max_abs_error"] = max_error
        reports[patient]["halves_max_abs_error"] = max_half_error
        save(out/"summary.json", reports)
        print("PATIENT_COMPLETE", patient, len(index), max_error, flush=True)
    assert sum(v["rows"] for v in reports.values()) == 3578
    assert len(rejected) == 9 and sum(v["rows"] for v in rejected) == 105
    assert all(digest(p) == h for p, h in hashes.items()), "bound input changed"
    save(out/"extraction-checks.json", extraction)
    save(out/"verification.json", {"status": "passed_all_retained_strict_rows", "patients": len(reports),
         "rows": sum(v["rows"] for v in reports.values()), "sources": sum(v["sources"] for v in reports.values()),
         "source_receiver_trials": 8*sum(v["rows"] for v in reports.values()),
         "strict_whole_source_rejections": rejected, "deterministic_channel_checks": len(extraction),
         "raw_annex_hashes_verified": True, "input_hashes_unchanged": True,
         "all_targets_and_halves_reconstructed": True, "live_headers_match_producer": True})
    save(out/"manifest.json", {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    print("QC_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
