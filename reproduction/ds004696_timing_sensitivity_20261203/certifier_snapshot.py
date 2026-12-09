"""Isolated corrected R4 cache validation, refitting and verification.

Never imports/runs the acquisition runner, reads raw recordings, or writes inputs.
Legacy caches can support a bounded reanalysis, NOT retrospective reader custody.
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
import re
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

VERSION = "ds004696-corrected-contract-v1"
SEED = 20261203
WINDOWS = [(0.02, .10), (.10, .25), (.25, .50), (.50, 1.), (1., 2.)]
ALPHAS = (1., 10., 100.)
METHODS = ("population", "patient", "receiver", "joint", "interaction",
           "joint_simultaneous", "interaction_joint_fallback")
METRICS = ("magnitude", "row_sensitivity", "contrast", "double_difference")


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_npz(path, **arrays):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def finite_xyz(value):
    a = np.asarray(value, dtype=float)
    require(a.shape == (3,) and np.isfinite(a).all(), "invalid_coordinate")
    return a


def unique_coordinates(rows, subject_key=False, allow_unlocalized=False):
    result = {}
    seen = set()
    for row in rows:
        key = (row["sub_code"], row["name"]) if subject_key else row["name"]
        require(key not in seen, "duplicate_coordinate_join")
        seen.add(key)
        try:
            result[key] = finite_xyz([row[k] for k in ("x", "y", "z")])
        except ValueError:
            if not allow_unlocalized:
                raise
    return result


def feature(source, receiver):
    sx, rx = finite_xyz(source), finite_xyz(receiver)
    return np.r_[sx / 100., rx / 100., (sx - rx) / 100., np.linalg.norm(sx - rx) / 100.]


def validate_plan(record):
    sources, receivers = record["sources"], record["receivers"]
    require(len(receivers) == len(record["receiver_xyz"]), "receiver_coordinate_count")
    require(len(set(map(tuple, receivers))) == len(receivers), "duplicate_receiver")
    for pair, xyz in zip(receivers, record["receiver_xyz"]):
        require(len(pair) == 2, "receiver_pair_length")
        a, b = [re.fullmatch(r"(.+?)(\d+)", c) for c in pair]
        require(a is not None and b is not None and a[1] == b[1]
                and int(b[2]) == int(a[2]) + 1, "receiver_not_adjacent")
        finite_xyz(xyz)
    require(len({tuple(s["pair"]) for s in sources}) == len(sources), "duplicate_source")
    for s in sources:
        require(len(s["pair"]) == 2 and s["pair"][0] != s["pair"][1], "source_pair_length")
        require(set(s["orientation"].split("-")) == set(s["pair"]), "source_orientation")
        samples = s["samples"]
        require(len(samples) == 8 and all(isinstance(x, int) for x in samples)
                and samples == sorted(set(samples)), "eight_distinct_chronological_samples")
        require(s["component"] in record["components"], "unknown_component")
        require(len(set(s["receivers"])) == len(s["receivers"])
                and all(0 <= r < len(receivers) for r in s["receivers"]), "receiver_index")
        finite_xyz(s["xyz"])


def read_table(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def metadata_invariants(root, records):
    """Verify selected metadata, graph and native/MNI positions without waveforms."""
    mpath = root / "metadata/derivatives/MNI/sub-all_ses-ieeg01_space-MNI152NLin6Sym_electrodes.tsv"
    mni = unique_coordinates(read_table(mpath), True, allow_unlocalized=True)
    files = {str(mpath): digest(mpath)}
    inventory_path = root / "eligibility.json"
    inventory = json.loads(inventory_path.read_text())
    files[str(inventory_path)] = digest(inventory_path)
    for record in records:
        subject = record["subject"]
        parent = root / "metadata" / Path(record["recording_dir"]).parent
        native_path, = parent.glob("*electrodes.tsv")
        channel_path, = parent.glob("*channels.tsv")
        event_path, = parent.glob("*events.tsv")
        json_path, = parent.glob("*ieeg.json")
        for p in (native_path, channel_path, event_path, json_path):
            files[str(p)] = digest(p)
        native = unique_coordinates(read_table(native_path), allow_unlocalized=True)
        electrodes = {r["name"]: r for r in read_table(native_path)}
        channel_rows = read_table(channel_path)
        require(len({r["name"] for r in channel_rows}) == len(channel_rows), "duplicate_channel")
        channels = {r["name"]: r for r in channel_rows}
        events = read_table(event_path)
        all_contacts = {c for r in events for c in r["electrical_stimulation_site"].split("-")}
        # Reconstruct connected endpoint graph from original events, including bad edges.
        parent_contact = {c: c for c in all_contacts}
        def find(c):
            while parent_contact[c] != c:
                c = parent_contact[c]
            return c
        for e in events:
            pair = e["electrical_stimulation_site"].split("-")
            require(len(pair) == 2, "original_event_pair_length")
            parent_contact[find(pair[0])] = find(pair[1])
        groups = {}
        for c in all_contacts:
            groups.setdefault(find(c), set()).add(c)
        component_by_contact = {c: "|".join(sorted(g)) for g in groups.values() for c in g}
        original_graph = next(r["components"] for r in inventory if r["subject"] == subject)
        inventory_groups = {frozenset(c for pair in g for c in pair.split("-")) for g in original_graph}
        require(inventory_groups == {frozenset(g) for g in groups.values()}, "inventory_graph_mismatch")
        duration = float(json.loads(json_path.read_text())["RecordingDuration"])
        times = np.array([int(e["sample_start"]) / 2048 for e in events])
        for ri, pair in enumerate(record["receivers"]):
            require(not set(pair) & all_contacts, "receiver_stimulated_anywhere")
            for c in pair:
                require(channels[c]["status"] == "good" and channels[c]["type"] == "SEEG",
                        "receiver_channel_eligibility")
                require(electrodes[c]["Destrieux_label_text"].startswith(("lh_", "rh_")),
                        "receiver_not_cortical")
            require(np.allclose(np.mean([mni[(subject[-2:], c)] for c in pair], 0),
                                record["receiver_xyz"][ri], atol=1e-10), "receiver_mni_mismatch")
        for s in record["sources"]:
            require(s["component"] == component_by_contact[s["pair"][0]], "component_graph_mismatch")
            for c in s["pair"]:
                require(channels[c]["status"] == "good" and channels[c]["type"] == "SEEG",
                        "source_channel_eligibility")
            require(np.allclose(np.mean([mni[(subject[-2:], c)] for c in s["pair"]], 0),
                                s["xyz"], atol=1e-10), "source_mni_mismatch")
            for sample in s["samples"]:
                selected = [e for e in events if int(e["sample_start"]) == sample]
                require(len(selected) == 1, "duplicate_event_sample")
                e = selected[0]
                require(e["electrical_stimulation_site"] == s["orientation"]
                        and e["status"] == "good" and e["electrical_stimulation_current"] == "6.0 mA"
                        and e["trial_type"] == "electrical_stimulation"
                        and e["electrical_stimulation_type"] == "biphasic"
                        and abs(float(e["duration"]) - .0002) <= 1e-8
                        and "onset wrong" not in e["status_description"].lower(), "event_eligibility")
                t = sample / 2048
                require(abs(t - float(e["onset"])) < 1 / 2048 and t >= .5 and t + 2 <= duration,
                        "event_alignment_bounds")
                require(not np.any(((times > t) & (times < t + 2)) |
                                   ((times < t) & (times > t - .5))), "event_overlap")
            for ri in s["receivers"]:
                distance = np.min(np.linalg.norm(
                    np.array([native[c] for c in s["pair"]])[:, None] -
                    np.array([native[c] for c in record["receivers"][ri]])[None, :], axis=-1))
                require(distance > 13, "native_endpoint_distance")
    return files


def native_epoch(chunks, factor, fs, units, start_sample, intervals, samples):
    """Isolated reader adapter contract; chunks must already use absolute samples.

    No pymef invocation or origin subtraction is guessed here. Caller provides
    verified header intervals in the same zero-based absolute sample coordinate.
    """
    require(fs == 2048 and units == "microvolts", "native_units_frequency")
    require(np.isfinite(factor) and factor > 0, "native_conversion")
    require(len(samples) == 8 and list(samples) == sorted(set(samples)), "native_distinct_trials")
    require(len(chunks) == 8, "native_chunk_count")
    ordered = sorted(intervals)
    require(all(isinstance(a, int) and isinstance(b, int) and b > a for a, b in ordered)
            and all(ordered[i][1] <= ordered[i + 1][0] for i in range(len(ordered) - 1)),
            "invalid_native_intervals")
    for sample in samples:
        lo, hi = sample - 1024, sample + 4096
        require(lo >= start_sample, "native_start_sample")
        cursor = lo
        for a, b in ordered:
            if a <= cursor < b:
                cursor = b
            if cursor >= hi:
                break
        require(cursor >= hi, "native_gap_or_end")
    rows = []
    for chunk in chunks:
        x = np.asarray(chunk, dtype=float)
        require(x.shape == (5120,) and np.isfinite(x).all(), "native_missing_or_ragged")
        converted = x * factor
        require(np.isfinite(converted).all(), "native_conversion_overflow")
        rows.append(converted)
    return np.stack(rows)


def waveform_targets(a, b):
    require(a.shape == b.shape == (8, 5120) and np.isfinite(a).all()
            and np.isfinite(b).all(), "bipolar_shape_finite")
    t = np.arange(-1024, 4096) / 2048
    trials = a - b
    trials -= np.median(trials[:, (t >= -.5) & (t < -.05)], axis=1)[:, None]
    means = [trials.mean(0), trials[::2].mean(0), trials[1::2].mean(0)]
    result = np.array([[np.log1p(np.mean(x[(t >= lo) & (t < hi)] ** 2))
                        for lo, hi in WINDOWS] for x in means])
    require(np.isfinite(result).all(), "derived_target_nonfinite")
    return result[0], result[1:]


def convert_count_energies(d, record, gains):
    """Exact only for equal endpoint gains, including per-trial median baselines."""
    factors = []
    for _, ri in d["index"]:
        a, b = record["receivers"][ri]
        ga, gb = float(gains[a]), float(gains[b])
        require(np.isfinite(ga) and ga > 0 and ga == gb, "unequal_channel_gains_require_waveforms")
        factors.append(ga)
    factors = np.asarray(factors)
    with np.errstate(over="raise", invalid="raise"):
        d["y"] = np.log1p(np.expm1(d["y"]) * factors[:, None] ** 2)
        d["halves"] = np.log1p(np.expm1(d["halves"]) * factors[:, None, None] ** 2)
    require(np.isfinite(d["y"]).all() and np.isfinite(d["halves"]).all(), "gain_energy_overflow")


def stable_cache(path, record):
    validate_plan(record)
    before = path.stat()
    first = digest(path)
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None, "cache_zip_crc")
        require(len(z.namelist()) == 4 and set(z.namelist()) ==
                {"y.npy", "halves.npy", "x.npy", "index.npy"}, "cache_zip_schema")
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k].copy() for k in z.files}
    n = len(d["y"])
    require(d["y"].shape == (n, 5) and d["halves"].shape == (n, 2, 5)
            and d["x"].shape == (n, 10) and d["index"].shape == (n, 2), "cache_shapes")
    require(np.issubdtype(d["index"].dtype, np.integer), "cache_index_dtype")
    require(all(np.isfinite(d[k]).all() for k in ("y", "halves", "x")), "cache_nonfinite")
    require((d["y"] >= 0).all() and (d["halves"] >= 0).all(), "negative_energy")
    expected = {(si, ri) for si, s in enumerate(record["sources"]) for ri in s["receivers"]}
    present = set(map(tuple, d["index"].tolist()))
    require(len(present) == n and present <= expected, "cache_duplicate_or_unknown_rows")
    reconstructed = np.array([feature(record["sources"][si]["xyz"], record["receiver_xyz"][ri])
                              for si, ri in d["index"]]).reshape(n, 10)
    require(np.allclose(reconstructed, d["x"], rtol=1e-12, atol=1e-12), "cache_feature_mismatch")
    second = digest(path)
    after = path.stat()
    require(first == second and (before.st_size, before.st_mtime_ns, before.st_ino) ==
            (after.st_size, after.st_mtime_ns, after.st_ino), "cache_changed_during_validation")
    d["components"] = np.array([record["sources"][si]["component"] for si in d["index"][:, 0]])
    # Usable sources must retain two receivers; exclusions remain visible.
    usable_sources = {si for si in np.unique(d["index"][:, 0])
                      if np.sum(d["index"][:, 0] == si) >= 2}
    d["usable"] = np.isin(d["index"][:, 0], list(usable_sources))
    return d, {"sha256": first, "bytes": after.st_size, "rows": n,
               "missing_rows": [list(k) for k in sorted(expected - present)],
               "insufficient_receiver_sources": sorted(set(d["index"][:, 0].tolist()) - usable_sources),
               "complete_zip_and_stable_read": True}


def partition_records(record, d, budget):
    """Retain original hash sets, reject short realized folds; no favorable rerank."""
    planned = record["components"]
    realized = set(d["components"][d["usable"]])
    parts = set()
    if len(planned) >= budget + 2:
        for seed in range(20):
            ranked = sorted(planned, key=lambda c: hashlib.sha256(
                f"ds004696-v1|{record['subject']}|{seed}|{c}".encode()).hexdigest())
            parts.add(tuple(sorted(ranked[:budget])))
    rows = []
    for part in sorted(parts):
        cal = d["usable"] & np.isin(d["components"], part)
        test = d["usable"] & ~np.isin(d["components"], part)
        actual = len(realized & set(part))
        held = len(realized - set(part))
        valid = actual == budget and held >= 2
        indices = d["index"][cal].tolist()
        rows.append({"requested": budget, "actual": actual, "held_components": held,
                     "calibration": list(part), "valid": valid,
                     "reason": None if valid else "short_calibration_or_test_support",
                     "cal": cal, "test": test, "calibration_rows": len(indices),
                     "calibration_sources": len(set(d["index"][cal, 0])),
                     "calibration_trials": 8 * len(set(d["index"][cal, 0])),
                     "calibration_receivers": len(set(d["index"][cal, 1])),
                     "calibration_row_hash": object_hash(indices)})
    return rows


def predict(prior, d, cal, method, shrink):
    pred = prior.copy()
    if not cal.any() or method == "population":
        return pred
    residual = d["y"][cal] - prior[cal]
    rx = d["index"][:, 1]
    keys = sorted(set(rx[cal]))
    patient = residual.mean(0)
    if method == "patient":
        return pred + patient
    lookup = {}
    if method in ("joint_simultaneous", "interaction_joint_fallback"):
        # Simultaneous penalized intercept and receiver effects, independent
        # candidate rather than claiming equivalence to the frozen sequential fit.
        design = np.column_stack([np.ones(cal.sum())] + [(rx[cal] == k) for k in keys])
        coef = np.linalg.solve(design.T @ design + shrink * np.eye(len(keys) + 1),
                               design.T @ residual)
        patient = coef[0]
        lookup = {k: coef[i + 1] for i, k in enumerate(keys)}
    else:
        adjusted = residual if method == "receiver" else residual - patient
        for k in keys:
            ix = rx[cal] == k
            lookup[k] = adjusted[ix].mean(0) * (ix.sum() / (ix.sum() + shrink))
    offsets = np.array([lookup.get(k, np.zeros(5)) for k in rx])
    pred += offsets if method == "receiver" else patient + offsets
    if method in ("interaction", "interaction_joint_fallback"):
        products = np.einsum("ni,nj->nij", d["x"][:, :3], d["x"][:, 3:6]).reshape(-1, 9)
        fit = Ridge(alpha=shrink, fit_intercept=method == "interaction").fit(
            products[cal], d["y"][cal] - pred[cal])
        increment = fit.predict(products)
        if method == "interaction_joint_fallback":
            increment[~np.isin(rx, keys)] = 0.
        pred += increment
    return pred


def average(values):
    return np.mean(values, axis=0).tolist() if values else None


def support(d, test):
    pairs = []
    cids, index = d["components"], d["index"]
    for a, b in itertools.combinations(sorted(set(cids[test])), 2):
        receivers = []
        for r in sorted(set(index[test, 1])):
            ma = np.flatnonzero(test & (cids == a) & (index[:, 1] == r))
            mb = np.flatnonzero(test & (cids == b) & (index[:, 1] == r))
            if len(ma) and len(mb):
                receivers.append({"receiver": int(r), "a": ma.tolist(), "b": mb.tolist(),
                                  "a_sources": index[ma, 0].tolist(), "b_sources": index[mb, 0].tolist()})
        pairs.append({"a": a, "b": b, "receivers": receivers,
                      "dd_pairs": len(receivers) * (len(receivers) - 1) // 2})
    return pairs


def contrast_values(values, pairs):
    """Return component-pair means and DD means without pooling pair denominators."""
    contrasts, doubles = [], []
    raw_contrasts, raw_doubles = [], []
    for pair in pairs:
        differences = [values[r["a"]].mean(0) - values[r["b"]].mean(0)
                       for r in pair["receivers"]]
        if differences:
            contrasts.append(np.mean(np.array(differences) ** 2, axis=0))
            raw_contrasts.extend(differences)
        dd = [differences[i] - differences[j]
              for i, j in itertools.combinations(range(len(differences)), 2)]
        if dd:
            doubles.append(np.mean(np.array(dd) ** 2, axis=0))
            raw_doubles.extend(dd)
    return contrasts, doubles, raw_contrasts, raw_doubles


def score(d, pred, test, pairs=None):
    require(len(set(d["components"][test])) >= 2, "score_requires_two_test_components")
    error = pred - d["y"]
    macro, row = [], []
    for component in sorted(set(d["components"][test])):
        cm = test & (d["components"] == component)
        sources = [np.mean(error[cm & (d["index"][:, 0] == s)] ** 2, axis=0)
                   for s in sorted(set(d["index"][cm, 0]))]
        macro.append(np.mean(sources, axis=0))
        row.append(np.mean(error[cm] ** 2, axis=0))
    pairs = support(d, test) if pairs is None else pairs
    c, dd, _, _ = contrast_values(error, pairs)
    zc, zdd, _, _ = contrast_values(d["y"], pairs)
    return {"magnitude": average(macro), "row_sensitivity": average(row),
            "contrast": average(c), "double_difference": average(dd),
            "zero_contrast": average(zc), "zero_double_difference": average(zdd),
            "denominators": {"test_rows": int(test.sum()), "test_sources": len(set(d["index"][test, 0])),
                "test_components": len(set(d["components"][test])), "planned_component_pairs": len(pairs),
                "valid_contrast_pairs": len(c), "valid_dd_component_pairs": len(dd),
                "common_receiver_observations": sum(len(p["receivers"]) for p in pairs),
                "dd_receiver_pairs": sum(p["dd_pairs"] for p in pairs)},
            "undefined": {"contrast": None if c else "no_common_receivers",
                          "double_difference": None if dd else "fewer_than_two_common_receivers"}}


def magnitude_only(d, pred, test):
    """Exact score()['magnitude'] without computing unused contrast support."""
    error = pred - d["y"]
    components = sorted(set(d["components"][test]))
    require(len(components) >= 2, "score_requires_two_test_components")
    return np.mean([np.mean([
        np.mean(error[test & (d["components"] == component) & (d["index"][:, 0] == source)] ** 2, axis=0)
        for source in sorted(set(d["index"][test & (d["components"] == component), 0]))
    ], axis=0) for component in components], axis=0)


def correlation(a, b):
    a, b = np.asarray(a).reshape(-1, 5), np.asarray(b).reshape(-1, 5)
    result, reasons = [], []
    for w in range(5):
        if len(a) < 2 or np.ptp(a[:, w]) == 0 or np.ptp(b[:, w]) == 0:
            result.append(None)
            reasons.append("insufficient_or_constant_values")
        else:
            result.append(float(np.corrcoef(a[:, w], b[:, w])[0, 1]))
            reasons.append(None)
    return {"r": result, "undefined": reasons, "observations": len(a),
            "independent_patients": False}


def reliability(d, test, pairs):
    delta = d["halves"][:, 0] - d["halves"][:, 1]
    proxy = dict(d, y=np.zeros_like(delta))
    mse = score(proxy, delta, test, pairs)
    _, _, ca, dda = contrast_values(d["halves"][:, 0], pairs)
    _, _, cb, ddb = contrast_values(d["halves"][:, 1], pairs)
    return {"half_disagreement": {m: mse[m] for m in METRICS},
            "magnitude_correlation": correlation(d["halves"][test, 0], d["halves"][test, 1]),
            "contrast_correlation": correlation(ca, cb), "dd_correlation": correlation(dda, ddb),
            "denominators": mse["denominators"], "noise_floor": "not_estimated",
            "scope": "odd_even_four_trial_log_energy_within_one_run"}


def patient_aggregate(contexts):
    return {key: average([c[key] for c in contexts if c[key] is not None])
            for key in (*METRICS, "zero_contrast", "zero_double_difference")}


def bootstrap(differences, draws=10000):
    keys = sorted(differences)
    if not keys:
        return {"patients": [], "n": 0, "mean": None, "ci": None, "reason": "no_paired_patients"}
    values = np.array([differences[k] for k in keys])
    require(values.shape == (len(keys), 5) and np.isfinite(values).all(), "bootstrap_valid_patient_vectors")
    rng = np.random.default_rng(SEED)
    samples = values[rng.integers(0, len(keys), size=(draws, len(keys)))].mean(1)
    return {"patients": keys, "n": len(keys), "mean": values.mean(0).tolist(),
            "ci": np.quantile(samples, [.025, .975], axis=0).tolist(),
            "equal_window_mean": float(values.mean()),
            "equal_window_ci": np.quantile(samples.mean(1), [.025, .975]).tolist(),
            "draws": draws, "seed": SEED, "interpretation": "descriptive_overlapping_LOPO_fits"}


def fit_population(data, patients, alpha):
    require(len(patients) >= 1, "empty_population_training")
    return Ridge(alpha=alpha).fit(np.concatenate([data[p]["x"][data[p]["usable"]] for p in patients]),
                                 np.concatenate([data[p]["y"][data[p]["usable"]] for p in patients]))


def select_alpha(data, patients, plans):
    require(len(patients) >= 2, "insufficient_patients_for_geometry_selection")
    errors = {}
    for alpha in ALPHAS:
        values = []
        for held in patients:
            rest = [p for p in patients if p != held]
            model = fit_population(data, rest, alpha)
            d = data[held]
            if len(set(d["components"][d["usable"]])) >= 2:
                values.append(np.mean(magnitude_only(d, model.predict(d["x"]), d["usable"])))
        require(bool(values), "no_geometry_validation_support")
        errors[alpha] = float(np.mean(values))
    return min(errors, key=errors.get), errors


def refit(data, plans, output, draws):
    subjects = sorted(data)
    require(len(subjects) >= 4, "need_four_validated_patients_for_nested_refit")
    patients, audits, reliability_rows = [], [], []
    for held in subjects:
        train = [p for p in subjects if p != held]
        alpha, alpha_scores = select_alpha(data, train, plans)
        model = fit_population(data, train, alpha)
        # Alpha for each adaptation inner fold uses ONLY that fold's training patients.
        inner_priors = {}
        for inner in train:
            rest = [p for p in train if p != inner]
            ia, scores = select_alpha(data, rest, plans)
            im = fit_population(data, rest, ia)
            inner_priors[inner] = im.predict(data[inner]["x"])
            audits.append({"outer": held, "inner": inner, "fit_patients": rest,
                           "geometry_selection_patients": rest, "alpha": ia,
                           "geometry_scores": scores})
        prior = model.predict(data[held]["x"])
        for budget in (0, 1, 2):
            parts = partition_records(plans[held], data[held], budget)
            serialized_parts = [{k: v for k, v in part.items() if k not in ("cal", "test")} for part in parts]
            atomic_json(output / f"{held}-budget{budget}-eligibility.json", serialized_parts)
            valid = [p for p in parts if p["valid"]]
            if not valid:
                patients.append({"patient": held, "budget": budget, "status": "ineligible",
                                 "planned_partitions": len(parts), "valid_partitions": 0})
                continue
            chosen, tuning = {}, {}
            for method in METHODS:
                errors = {}
                for shrink in ALPHAS:
                    per_patient = []
                    inner_support = {}
                    for inner in train:
                        scores = []
                        for part in partition_records(plans[inner], data[inner], budget):
                            if part["valid"]:
                                prediction = predict(inner_priors[inner], data[inner], part["cal"], method, shrink)
                                scores.append(np.mean(magnitude_only(data[inner], prediction, part["test"])))
                        inner_support[inner] = len(scores)
                        if scores:
                            per_patient.append(np.mean(scores))
                    require(bool(per_patient), "no_exact_budget_inner_support")
                    errors[shrink] = float(np.mean(per_patient))
                chosen[method] = min(errors, key=errors.get)
                tuning[method] = {"scores": errors, "selected": chosen[method], "inner_valid_partitions": inner_support}
            method_contexts = {m: [] for m in METHODS}
            for pi, part in enumerate(valid):
                d = data[held]
                pairs = support(d, part["test"])
                context = {k: v for k, v in part.items() if k not in ("cal", "test")}
                context.update(patient=held, budget=budget, partition=pi, support=pairs)
                atomic_json(output / f"{held}-b{budget}-p{pi}-support.json", context)
                predictions = {m: predict(prior, d, part["cal"], m, chosen[m]) for m in METHODS}
                # Noninteraction corrections must cancel on the common receiver support.
                population_score = score(d, predictions["population"], part["test"], pairs)
                for m in ("patient", "receiver", "joint", "joint_simultaneous"):
                    checked = score(d, predictions[m], part["test"], pairs)
                    for metric in ("contrast", "double_difference"):
                        if checked[metric] is not None:
                            require(np.allclose(checked[metric], population_score[metric], atol=1e-10),
                                    "same_base_nuisance_cancellation")
                atomic_npz(output / f"{held}-b{budget}-p{pi}-predictions.npz",
                           truth=d["y"], index=d["index"], cal=part["cal"], test=part["test"],
                           **predictions)
                for method, prediction in predictions.items():
                    method_contexts[method].append(score(d, prediction, part["test"], pairs))
                reliability_rows.append({"patient": held, "budget": budget, "partition": pi,
                                         **reliability(d, part["test"], pairs)})
            patients.append({"patient": held, "budget": budget, "status": "valid", "alpha": alpha,
                "alpha_scores": alpha_scores, "tuning": tuning, "planned_partitions": len(parts),
                "valid_partitions": len(valid), "rejected_partitions": len(parts) - len(valid),
                "metrics": {m: patient_aggregate(contexts) for m, contexts in method_contexts.items()},
                "context_metrics": method_contexts})
        atomic_json(output / f"{held}-receipt.json", {"patient": held, "finished": now(),
                    "fit_excluded": held, "outer_training": train, "complete": True})
    comparisons = []
    for budget in (0, 1, 2):
        rows = [r for r in patients if r["budget"] == budget and r["status"] == "valid"]
        for candidate, baseline in (("interaction", "joint"),
                                    ("interaction_joint_fallback", "joint_simultaneous")):
            for metric in METRICS:
                diffs = {r["patient"]: np.array(r["metrics"][candidate][metric]) -
                         np.array(r["metrics"][baseline][metric]) for r in rows
                         if r["metrics"][candidate][metric] is not None and r["metrics"][baseline][metric] is not None}
                comparisons.append({"budget": budget, "candidate": candidate, "baseline": baseline,
                                    "metric": metric, "patient_differences": {k: v.tolist() for k, v in diffs.items()},
                                    **bootstrap(diffs, draws)})
    atomic_json(output / "patient-results.json", patients)
    atomic_json(output / "paired-comparisons.json", comparisons)
    atomic_json(output / "half-diagnostics.json", reliability_rows)
    atomic_json(output / "nested-fit-audit.json", audits)


def reconcile_missingness(receipts, summary):
    by_patient = {}
    for r in summary:
        require(r["subject"] not in by_patient, "duplicate_summary_patient")
        by_patient[r["subject"]] = r
    for subject, receipt in receipts.items():
        row = by_patient.get(subject)
        missing = {tuple(k) for k in receipt["missing_rows"]}
        if row is None:
            receipt["legacy_missingness_status"] = "summary_absent_reconstructed_missing_keys_only"
        else:
            keys = [tuple(e[:2]) for e in row["errors"]]
            require(len(set(keys)) == len(keys) and set(keys) == missing
                    and row["pairs"] == receipt["rows"], "legacy_missingness_disagreement")
            receipt["legacy_missingness_status"] = "summary_reconciled"
        receipt["legacy_errors"] = row["errors"] if row else None
    return receipts


def certify(root, output, expected_source, amendment, source=None, unit_receipt=None):
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "start-receipt.json", {"started": now(), "version": VERSION,
                "implementation_sha256": digest(__file__), "amendment_sha256": digest(amendment),
                "first_target_access": "after_this_receipt", "inputs_read_only": True})
    source = source or root.parent.parent / "scripts/ds004696_replicate.py"
    actual = digest(source)
    require(actual == expected_source, "legacy_source_changed_since_review")
    atomic_json(output / "executing-source-snapshots.json",
                {"certifier": Path(__file__).read_text(), "observed_producer": source.read_text(),
                 "amendment": amendment.read_text(), "producer_is_start_attestation": False})
    plan_path = root / "frozen-acquisition-plan.json"
    plan_hash = digest(plan_path)
    records = json.loads(plan_path.read_text())
    require(len({r["subject"] for r in records}) == len(records), "duplicate_patient_plan")
    metadata_hashes = metadata_invariants(root, records)
    units = json.loads(unit_receipt.read_text()) if unit_receipt else None
    if units:
        require(units["producer_source_sha256"] == expected_source and
                units["cache_units"] in ("native_counts", "microvolts"), "unit_receipt_source_or_units")
        require(units["evidence_files"], "unit_receipt_evidence_required")
        require(all(digest(p) == h for p, h in units["evidence_files"].items()),
                "unit_receipt_evidence_identity")
    plans, data, receipts, failures = {}, {}, {}, {}
    for record in records:
        subject = record["subject"]
        try:
            d, receipt = stable_cache(root / f"{subject}-targets.npz", record)
            require(d["usable"].any(), "no_usable_sources")
            if units:
                unit = units["patients"][subject]
                require(unit["cache_sha256"] == receipt["sha256"], "unit_receipt_cache_identity")
                require(bool(unit["header_evidence_sha256"]), "unit_receipt_header_evidence")
                if units["cache_units"] == "native_counts":
                    convert_count_energies(d, record, unit["channel_gains"])
                receipt["unit_conversion"] = units["cache_units"] + "_to_microvolts"
                receipt["unit_header_evidence_sha256"] = unit["header_evidence_sha256"]
            # Snapshot validated arrays independently; original caches never rewritten.
            atomic_npz(output / f"{subject}-validated.npz",
                       **{k: d[k] for k in ("x", "y", "halves", "index")})
            receipts[subject] = receipt
            data[subject], plans[subject] = d, record
        except (OSError, ValueError, KeyError, zipfile.BadZipFile, EOFError, FloatingPointError) as e:
            failures[subject] = {"reason": type(e).__name__ + ":" + str(e), "counted_complete": False}
    summary_path = root / "preprocessing-summary.json"
    summary = []
    summary_hash = None
    if summary_path.exists():
        summary_hash = digest(summary_path)
        summary = json.loads(summary_path.read_text())
        require(digest(summary_path) == summary_hash, "summary_changed_during_validation")
    reconcile_missingness(receipts, summary)
    require(digest(plan_path) == plan_hash and digest(source) == actual, "source_or_plan_changed")
    require(all(digest(p) == h for p, h in metadata_hashes.items()), "metadata_changed")
    atomic_json(output / "validated-plan.json", list(plans.values()))
    report = {"version": VERSION, "source_sha256": actual, "plan_sha256": plan_hash,
              "metadata_hashes": metadata_hashes, "summary_sha256": summary_hash,
              "patients": receipts, "failures": failures, "validated_patients": sorted(data),
              "full_reader_provenance_certified": False,
              "provenance_limit": "legacy caches contain no producing-source/header/annex receipts; "
                 "current source hash is observed identity, not process-start attestation",
              "raw_trial_noise_floor": "not_estimable_from_log_energy_halves"}
    # A current source identity cannot certify which source produced legacy bytes.
    known_units = {
        "bb79a03aa60d55c98eb9bc627d68fb1550fedba8f931d373c81ab5db927b13c9": "microvolts_according_to_current_source",
        "516d5eb885cef156c09329132596368cda3281a17b60539b7a989ce444f39f2e": "native_counts_according_to_current_source",
    }
    report["target_units"] = known_units.get(actual, "unknown_source_requires_review")
    report["refit_units_ready"] = report["target_units"] == "microvolts_according_to_current_source"
    if units:
        require(all(digest(p) == h for p, h in units["evidence_files"].items()),
                "unit_evidence_changed_during_validation")
        report["unit_receipt_sha256"] = digest(unit_receipt)
        report["target_units"] = "microvolts_bound_to_supplied_header_receipt"
        report["refit_units_ready"] = True
    report["unit_dependency"] = None if report["refit_units_ready"] else (
        "owner producing-source attestation and per-channel header gains; equal bipolar endpoint "
        "gains allow log1p(expm1(cache_energy)*gain^2), otherwise original waveform reconstruction")
    atomic_json(output / "cache-validation.json", report)
    return data, plans, report


def seal(output, report, status):
    files = {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()
             and p.name not in ("manifest.json", "verification.json")}
    atomic_json(output / "manifest.json", {"version": VERSION, "status": status,
        "files": files, "finished": now(), "full_independent_certification": False,
        "remaining": ["owner producing-source and complete channel-reader/unit/time custody",
                      "artifact/annotation/line-noise physiology audit",
                      "raw identity and conversion reconstruction if original custody unavailable"],
        "validated_patients": report["validated_patients"], "failures": report["failures"]})


def verify(output):
    manifest = json.loads((output / "manifest.json").read_text())
    for name, sha in manifest["files"].items():
        require(digest(output / name) == sha, "manifest_changed:" + name)
    if manifest["status"] == "corrected_refit_complete":
        plans = {r["subject"]: r for r in json.loads((output / "validated-plan.json").read_text())}
        data = {p: stable_cache(output / f"{p}-validated.npz", plans[p])[0] for p in plans}
        results = json.loads((output / "patient-results.json").read_text())
        diagnostics = json.loads((output / "half-diagnostics.json").read_text())
        di = {(r["patient"], r["budget"], r["partition"]): r for r in diagnostics}
        for row in results:
            if row["status"] != "valid":
                continue
            held, budget = row["patient"], row["budget"]
            contexts = {m: [] for m in METHODS}
            parts = [p for p in partition_records(plans[held], data[held], budget) if p["valid"]]
            require(len(parts) == row["valid_partitions"], "verification_partition_count")
            for pi, part in enumerate(parts):
                pairs = support(data[held], part["test"])
                saved = json.loads((output / f"{held}-b{budget}-p{pi}-support.json").read_text())
                require(saved["support"] == pairs and saved["actual"] == budget
                        and saved["held_components"] >= 2, "verification_support")
                with np.load(output / f"{held}-b{budget}-p{pi}-predictions.npz", allow_pickle=False) as z:
                    require(np.array_equal(z["cal"], part["cal"]) and np.array_equal(z["test"], part["test"])
                            and np.array_equal(z["truth"], data[held]["y"]), "verification_prediction_keys")
                    for m in METHODS:
                        contexts[m].append(score(data[held], z[m], part["test"], pairs))
                require(reliability(data[held], part["test"], pairs) ==
                        {k: v for k, v in di[(held, budget, pi)].items()
                         if k not in ("patient", "budget", "partition")}, "verification_halves")
            require(contexts == row["context_metrics"], "verification_context_metrics")
            require({m: patient_aggregate(v) for m, v in contexts.items()} == row["metrics"],
                    "verification_patient_means")
        comparisons = json.loads((output / "paired-comparisons.json").read_text())
        for comparison in comparisons:
            b, candidate, baseline, metric = [comparison[k] for k in ("budget", "candidate", "baseline", "metric")]
            diffs = {r["patient"]: np.array(r["metrics"][candidate][metric]) -
                     np.array(r["metrics"][baseline][metric]) for r in results
                     if r["budget"] == b and r["status"] == "valid"
                     and r["metrics"][candidate][metric] is not None and r["metrics"][baseline][metric] is not None}
            recalculated = bootstrap(diffs, comparison.get("draws", 10000))
            require(all(comparison[k] == v for k, v in recalculated.items()), "verification_bootstrap")
        for audit in json.loads((output / "nested-fit-audit.json").read_text()):
            require(audit["outer"] not in audit["fit_patients"] and audit["inner"] not in audit["fit_patients"]
                    and audit["geometry_selection_patients"] == audit["fit_patients"], "verification_nested_exclusion")
    receipt = {"verified": now(), "status": "passed_bounded_saved_prediction_rescoring",
               "manifest_sha256": digest(output / "manifest.json"),
               "full_reader_certification": False}
    atomic_json(output / "verification.json", receipt)
    return receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("validate", "run", "verify"))
    ap.add_argument("--root", type=Path, default=Path.home() / "research/external/ds004696")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--expected-source", default="bb79a03aa60d55c98eb9bc627d68fb1550fedba8f931d373c81ab5db927b13c9")
    ap.add_argument("--amendment", type=Path)
    ap.add_argument("--producer-source", type=Path,
                    help="Observed producer source, never imported or executed")
    ap.add_argument("--unit-receipt", type=Path,
                    help="Owner cache/source/header identities and optional equal endpoint gains")
    ap.add_argument("--draws", type=int, default=10000)
    args = ap.parse_args()
    require(args.draws > 0, "positive_bootstrap_draws")
    require(not args.output.resolve().is_relative_to(args.root.resolve()), "output_must_be_outside_active_root")
    if args.stage == "verify":
        print(json.dumps(verify(args.output), indent=2))
        return
    require(args.amendment is not None and args.amendment.is_file(), "amendment_required_before_target_access")
    # Exclusive output creation means no resume trusts files from a failed attempt.
    require(not args.output.exists(), "existing_output_not_modified_use_new_isolated_directory")
    try:
        data, plans, report = certify(args.root, args.output, args.expected_source, args.amendment,
                                     args.producer_source, args.unit_receipt)
        if args.stage == "run" and not report["failures"] and report["refit_units_ready"]:
            refit(data, plans, args.output, args.draws)
            seal(args.output, report, "corrected_refit_complete")
            print(json.dumps(verify(args.output), indent=2))
        else:
            seal(args.output, report, "validation_only_incomplete" if report["failures"] else "validation_only")
            print(json.dumps({"status": "cache_validation_only", "patients": sorted(data),
                              "failures": report["failures"], "target_units": report["target_units"],
                              "unit_dependency": report["unit_dependency"],
                              "output": str(args.output)}, indent=2))
    except Exception as e:
        if args.output.exists() and not (args.output / "manifest.json").exists():
            atomic_json(args.output / "failure-receipt.json",
                        {"failed": now(), "reason": type(e).__name__ + ":" + str(e),
                         "complete": False, "resume_policy": "new_isolated_output_required"})
        raise


if __name__ == "__main__":
    main()
