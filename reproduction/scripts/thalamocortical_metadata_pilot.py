"""Metadata-only exploratory pilot; see docs/thalamocortical-feasibility-phase1.md."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import urllib.request
import zlib

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

BASE = "https://zenodo.org/records/16939708"
TH = {"antTH", "midTH", "pstTH"}
NONCORTEX = TH | {"BG", "AMY", "CLT", "HPC"}


def fetch_metadata():
    with urllib.request.urlopen(BASE.replace("/records/", "/api/records/"), timeout=90) as r:
        record = json.load(r)
    archive = next(f for f in record["files"] if f["key"] == "DATA.zip")
    size = archive["size"]
    receipts = []

    def get(start, length):
        url = BASE + "/files/DATA.zip"
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start+length-1}"})
        for attempt in range(3):
            with urllib.request.urlopen(req, timeout=90) as r:
                if r.status != 206:
                    raise RuntimeError("Server did not honor bounded range")
                cr = r.headers.get("Content-Range", "")
                if cr != f"bytes {start}-{start+length-1}/{size}":
                    raise RuntimeError(f"Unexpected Content-Range: {cr}")
                data = r.read(length + 1)
            if len(data) == length:
                break
            if attempt == 2:
                raise RuntimeError(f"Unexpected range size: {len(data)} versus {length}")
        receipts.append({"start": start, "length": length, "sha256": hashlib.sha256(data).hexdigest()})
        return data

    tail = get(size - 100000, 100000)
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0:
        raise RuntimeError("ZIP end record absent")
    end = struct.unpack_from("<4s4H2LH", tail, pos)
    length, offset = end[-3:-1]
    if offset == 0xFFFFFFFF:
        pos64 = tail.rfind(b"PK\x06\x06")
        if pos64 < 0:
            raise RuntimeError("ZIP64 end record absent")
        length, offset = struct.unpack_from("<4sQ2H2L4Q", tail, pos64)[-2:]
    directory = get(offset, length)
    p = 0
    entry = None
    while p < len(directory):
        if directory[p:p+4] != b"PK\x01\x02":
            raise RuntimeError("Invalid central directory")
        v = struct.unpack_from("<4s6H3L5H2L", directory, p)
        n, e, c = v[10:13]
        name = directory[p+46:p+46+n].decode()
        us, cs, off = v[9], v[8], v[-1]
        extra = directory[p+46+n:p+46+n+e]
        q = 0
        while q < len(extra):
            tag, elen = struct.unpack_from("<HH", extra, q)
            if tag == 1:
                vals = iter(struct.unpack("<" + "Q"*(elen//8), extra[q+4:q+4+elen]))
                if us == 0xFFFFFFFF:
                    us = next(vals)
                if cs == 0xFFFFFFFF:
                    cs = next(vals)
                if off == 0xFFFFFFFF:
                    off = next(vals)
            q += 4 + elen
        if name == "DATA/metaTable.csv":
            if entry is not None:
                raise RuntimeError("Duplicate metadata member")
            entry = (us, cs, off, v[4], v[7])
        p += 46+n+e+c
    if entry is None:
        raise RuntimeError("Metadata not found")
    us, cs, off, method, crc = entry
    if cs > 40_000_000 or us > 150_000_000:
        raise RuntimeError("Metadata exceeds acquisition budget")
    h = get(off, 30)
    if h[:4] != b"PK\x03\x04":
        raise RuntimeError("Invalid local header")
    n, e = struct.unpack_from("<HH", h, 26)
    start = off + 30+n+e
    chunks = [(start+i, min(262144, cs-i)) for i in range(0, cs, 262144)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        data = b"".join(pool.map(lambda chunk: get(*chunk), chunks))
    if method == 8:
        decoder = zlib.decompressobj(-15)
        data = decoder.decompress(data, us + 1)
        if not decoder.eof or decoder.unused_data:
            raise RuntimeError("Invalid deflate stream")
    elif method != 0:
        raise RuntimeError("Unsupported ZIP compression")
    if len(data) != us or zlib.crc32(data) & 0xFFFFFFFF != crc:
        raise RuntimeError("Metadata size/CRC mismatch")
    return data, {"record": record["id"], "archive": archive,
                  "member": "DATA/metaTable.csv", "member_crc32": crc,
                  "metadata_sha256": hashlib.sha256(data).hexdigest(), "ranges": receipts}


def eligible(row):
    return (row["umapAct"] in {"0", "1"}
            and row["sCrossBorder"] == "0" and row["rCrossBorder"] == "0"
            and float(row["eudDist"]) > 5)


def build_dyads(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["aSubID"], r["stim_chan"], r["record_chan"]].append(r)
    usable = {}
    for k, rr in groups.items():
        if all(eligible(r) for r in rr):
            identities = {(r["umapAct"], r["JP_label_out"], r["JP_label_in"]) for r in rr}
            if len(identities) == 1:
                usable[k] = rr[0]
    # Contact totals from unique consistent directed keys, not repeated blocks.
    send, receive = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0, 0])
    for (patient, source, target), r in usable.items():
        y = int(r["umapAct"])
        for totals, contact in ((send, source), (receive, target)):
            totals[patient, contact][0] += y
            totals[patient, contact][1] += 1
    dyads = []
    for (patient, cortex, thalamus), r in usable.items():
        if r["JP_label_out"] in NONCORTEX or r["JP_label_in"] not in TH:
            continue
        reverse = usable.get((patient, thalamus, cortex))
        if reverse is None:
            continue
        if reverse["JP_label_out"] != r["JP_label_in"] or reverse["JP_label_in"] != r["JP_label_out"]:
            raise RuntimeError("Reciprocal anatomy mismatch")
        x, y = int(r["umapAct"]), int(reverse["umapAct"])
        props = []
        for totals, contact, omitted in ((send, cortex, x), (receive, thalamus, x),
                                        (send, thalamus, y), (receive, cortex, y)):
            positives, count = totals[patient, contact]
            props.append((positives - omitted + 1) / (count - 1 + 2))
        same = np.sign(float(r["MNIout_coord_1"])) == np.sign(float(r["MNIin_coord_1"]))
        dyads.append({"patient": patient, "cortex": cortex, "thalamus": thalamus,
                      "region": r["JP_label_out"], "subdivision": r["JP_label_in"],
                      "distance": float(r["eudDist"]), "same_hemisphere": int(same),
                      "reverse_activation": x, "outcome": y, "propensities": props})
    audit = {"metadata_rows": len(rows), "unique_directed_keys": len(groups),
             "consistent_eligible_directed_keys": len(usable)}
    return dyads, audit


def design(train, test, model):
    categories = sorted({(r["region"], r["subdivision"]) for r in train})
    def encode(rr):
        out = []
        for r in rr:
            cat = (r["region"], r["subdivision"])
            v = [r["distance"], np.log1p(r["distance"]), r["same_hemisphere"]]
            v += [int(cat == c) for c in categories]
            if model >= 1:
                v += r["propensities"]
            if model >= 2:
                v += [r["reverse_activation"]]
            out.append(v)
        return np.asarray(out, dtype=float)
    a, b = encode(train), encode(test)
    mean, scale = a.mean(0), a.std(0)
    scale[scale < 1e-12] = 1
    return np.column_stack((np.ones(len(a)), (a-mean)/scale)), np.column_stack((np.ones(len(b)), (b-mean)/scale))


def logistic_fit(x, y):
    penalty = np.ones(x.shape[1])
    penalty[0] = 0
    def fun(w):
        z = x @ w
        loss = np.sum(np.logaddexp(0, z) - y*z) + 0.5*np.sum(penalty*w*w)
        grad = x.T @ (expit(z)-y) + penalty*w
        return loss, grad
    result = minimize(fun, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 1000, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(f"Logistic optimizer failed: {result.message}")
    return result.x


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(dyads):
    patients = sorted({d["patient"] for d in dyads})
    if len(patients) < 3:
        raise RuntimeError("Insufficient patients")
    predictions, scores = [], []
    names = ["anatomy", "contact_calibrated", "reverse_augmented"]
    for patient in patients:
        train = [r for r in dyads if r["patient"] != patient]
        test = [r for r in dyads if r["patient"] == patient]
        y = np.asarray([r["outcome"] for r in train], dtype=float)
        actual = np.asarray([r["outcome"] for r in test])
        score = {"patient": patient, "pairs": len(test), "positive_fraction": float(actual.mean())}
        probs = []
        for m, name in enumerate(names):
            a, b = design(train, test, m)
            p = np.clip(expit(b @ logistic_fit(a, y)), 1e-8, 1-1e-8)
            probs.append(p)
            score[name+"_brier"] = float(np.mean((p-actual)**2))
            score[name+"_logloss"] = float(-np.mean(actual*np.log(p)+(1-actual)*np.log1p(-p)))
        scores.append(score)
        for i, r in enumerate(test):
            predictions.append({k: v for k, v in r.items() if k != "propensities"} |
                               {name: float(probs[m][i]) for m, name in enumerate(names)})
        print("Finished held-out patient", patient, len(test), flush=True)
    rng = np.random.default_rng(20261202)
    results = {}
    for metric in ("brier", "logloss"):
        delta = np.asarray([s["contact_calibrated_"+metric]-s["reverse_augmented_"+metric] for s in scores])
        boot = delta[rng.integers(0, len(delta), size=(2000, len(delta)))].mean(1)
        results[metric] = {"patient_macro": {n: float(np.mean([s[n+"_"+metric] for s in scores])) for n in names},
                           "reverse_gain_over_contact_mean": float(delta.mean()),
                           "descriptive_bootstrap_95pct": np.quantile(boot, [0.025, 0.975]).tolist(),
                           "patients_improved": int(np.sum(delta > 0))}
    return predictions, scores, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.metadata:
        raw = args.metadata.read_bytes()
        receipt = {"local_source": str(args.metadata), "metadata_sha256": hashlib.sha256(raw).hexdigest()}
    else:
        raw, receipt = fetch_metadata()
    (args.output / "metadata.csv").write_bytes(raw)
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    dyads, audit = build_dyads(rows)
    sites = collections.defaultdict(list)
    for d in dyads:
        sites[d["patient"], d["thalamus"]].append(d)
    site_summary = [{"patient": k[0], "thalamus": k[1], "partners": len(v),
                     "positives": sum(r["outcome"] for r in v),
                     "has_both_classes": len({r["outcome"] for r in v}) == 2}
                    for k, v in sorted(sites.items())]
    predictions, scores, results = run(dyads)
    audit.update({"dyads": len(dyads), "patients": len(scores), "thalamic_sites": len(sites),
                  "sites_10plus_both_classes": sum(s["partners"] >= 10 and s["has_both_classes"] for s in site_summary),
                  "label_combinations": dict(collections.Counter(f'{d["reverse_activation"]}{d["outcome"]}' for d in dyads))})
    report = {"status": "exploratory_metadata_pilot", "audit": audit, "prediction": results,
              "limitations": ["Author labels inherit all-data preprocessing.",
                              "Final waveform mask and timing unresolved.",
                              "Calibration uses other dyads in each held-out patient.",
                              "No shaft-held-out or operational mapping-budget validation.",
                              "No novelty or clinical validation claim."],
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "numpy": np.__version__}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2))
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    write_csv(args.output / "sites.csv", site_summary)
    write_csv(args.output / "patients.csv", scores)
    write_csv(args.output / "predictions.csv", predictions)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
