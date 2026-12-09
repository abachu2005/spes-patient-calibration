"""Actual MEF acquisition/preprocessing with atomic gain-bound cache receipts."""
import concurrent.futures
import hashlib
import json
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
from pymef.mef_session import MefSession
from ds004696_certify import (
    atomic_json, atomic_npz, digest, feature, metadata_invariants,
    native_epoch, stable_cache, waveform_targets,
)

ROOT = Path.home() / "research/external/ds004696"


def fetch(item):
    path = ROOT / "raw" / item["key"].removeprefix("ds004696/")
    if path.exists() and path.stat().st_size == item["size"]:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen("https://s3.amazonaws.com/openneuro.org/" + item["key"], timeout=120) as inp, temp.open("wb") as out:
                shutil.copyfileobj(inp, out)
            assert temp.stat().st_size == item["size"]
            temp.replace(path)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1)


def scalar(array, name):
    value = array[name][0]
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).rstrip(b"\x00").decode()
    return value.item() if hasattr(value, "item") else value


def main():
    source_hash = digest(__file__)
    plans = json.loads((ROOT / "frozen-acquisition-plan.json").read_text())
    objects = json.loads((ROOT / "s3-object-manifest.json").read_text())
    metadata = metadata_invariants(ROOT, plans)
    receipt_dir = ROOT / "producer-receipts"
    receipt_dir.mkdir(exist_ok=True)
    start = {"producer_sha256": source_hash, "helper_sha256": digest(Path(__file__).with_name("ds004696_certify.py")),
             "plan_sha256": digest(ROOT / "frozen-acquisition-plan.json"), "metadata": metadata,
             "started": time.time(), "units": "microvolts", "reader": "pymef1.4.8"}
    atomic_json(receipt_dir / "start.json", start)
    all_receipts = []
    for r in plans:
        subject = r["subject"]
        cache = ROOT / f"{subject}-targets.npz"
        receipt_path = receipt_dir / f"{subject}.json"
        if cache.exists() and receipt_path.exists():
            _, check = stable_cache(cache, r)
            prior = json.loads(receipt_path.read_text())
            assert check["sha256"] == prior["cache_sha256"] and prior["producer_sha256"] == source_hash
            all_receipts.append(prior)
            print("VALIDATED_CACHE", subject, flush=True)
            continue
        items = [x for x in objects if x["key"].startswith("ds004696/" + r["recording_dir"] + "/")
                 and x["key"].split(".mefd/")[1].split(".timd/")[0] in r["selected_channels"]]
        assert shutil.disk_usage(ROOT).free > sum(x["size"] for x in items) + 600_000_000
        print("ACQUIRE", subject, len(items), sum(x["size"] for x in items), flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(fetch, items))
        raw_hashes = {x["key"]: digest(ROOT / "raw" / x["key"].removeprefix("ds004696/")) for x in items}
        # Verify hashes against immutable pinned git-annex identities, not only S3 size.
        tree = {x["path"]: x for x in json.loads((ROOT / "acquisition-manifest.json").read_text())["tree"]}
        for item in items:
            name = item["key"].removeprefix("ds004696/")
            sha = tree[name]["sha"]
            # Symlink blob hash ties raw pointer to pinned git tree; content sha from annex.
            url = f"https://raw.githubusercontent.com/OpenNeuroDatasets/ds004696/{json.loads((ROOT / 'acquisition-manifest.json').read_text())['commit']}/{name}"
            with urllib.request.urlopen(url, timeout=60) as response:
                pointer = response.read().decode()
            expected = pointer.split("--")[1].split(".")[0]
            assert raw_hashes[item["key"]] == expected, "annex_checksum"
        session = MefSession(str(ROOT / "raw" / r["recording_dir"]), password="", read_metadata=True)
        headers, errors = {}, []
        y, halves, x, index = [], [], [], []
        try:
            for channel in r["selected_channels"]:
                md = session.session_md["time_series_channels"][channel]
                section = md["section_2"]
                fields = {k: scalar(section, k) for k in
                          ("units_conversion_factor", "sampling_frequency", "start_sample", "number_of_samples",
                           "units_description", "number_of_discontinuities")}
                fields["encryption"] = {k: scalar(md["section_1"], k) for k in ("section_2_encryption", "section_3_encryption")}
                indices = np.concatenate([z["indices"] for z in md["segments"].values()])
                fields["index_fields"] = list(indices.dtype.names)
                # Every RED block binds absolute samples and time; contiguous only if both match.
                rows = sorted([(int(z["start_sample"]), int(z["start_sample"]) + int(z["number_of_samples"]),
                                int(z["start_time"])) for z in indices])
                intervals = []
                previous = None
                for a, b, timestamp in rows:
                    contiguous_time = previous is not None and abs(timestamp - previous[2] -
                                                                  (a - previous[0]) / 2048 * 1e6) <= 1000
                    if intervals and a == intervals[-1][1] and contiguous_time:
                        intervals[-1][1] = b
                    else:
                        intervals.append([a, b])
                    previous = (a, b, timestamp)
                fields["intervals"] = intervals
                fields["first_block_time"] = rows[0][2]
                fields["time_sample_max_error_us"] = max(abs(t - rows[0][2] - (a - rows[0][0]) / 2048 * 1e6) for a, b, t in rows)
                assert fields["sampling_frequency"] == 2048 and fields["units_description"] == "microvolts"
                fields["time_discontinuities"] = len(intervals) - 1
                headers[channel] = fields
            first_times = {h["first_block_time"] for h in headers.values()}
            assert len(first_times) == 1, "unequal_channel_origins"
            for si, s in enumerate(r["sources"]):
                traces = {}
                failures = {}
                for channel in r["selected_channels"]:
                    try:
                        h = headers[channel]
                        chunks = [session.read_ts_channels_sample([channel], [[sample - 1024, sample + 4096]])[0]
                                  for sample in s["samples"]]
                        traces[channel] = native_epoch(chunks, h["units_conversion_factor"], h["sampling_frequency"],
                                                       h["units_description"], h["start_sample"],
                                                       [tuple(i) for i in h["intervals"]], s["samples"])
                    except Exception as exc:
                        failures[channel] = str(exc)
                for ri in s["receivers"]:
                    a, b = r["receivers"][ri]
                    if a not in traces or b not in traces:
                        errors.append([si, ri, "channel_failure:" + str({c: failures.get(c) for c in (a, b)})])
                        continue
                    full, half = waveform_targets(traces[a], traces[b])
                    y.append(full)
                    halves.append(half)
                    x.append(feature(s["xyz"], r["receiver_xyz"][ri]))
                    index.append([si, ri])
                print("SOURCE", subject, si + 1, len(r["sources"]), len(y), flush=True)
        finally:
            session.close()
        arrays = dict(y=np.array(y).reshape(-1, 5), halves=np.array(halves).reshape(-1, 2, 5),
                      x=np.array(x).reshape(-1, 10), index=np.array(index, dtype=int).reshape(-1, 2))
        atomic_npz(cache, **arrays)
        _, validation = stable_cache(cache, r)
        receipt = {"subject": subject, "producer_sha256": source_hash, "cache_sha256": validation["sha256"],
                   "headers": headers, "raw_hashes": raw_hashes, "pairs": len(y), "errors": errors,
                   "plan_sha256": start["plan_sha256"], "units": "microvolts", "finished": time.time()}
        atomic_json(receipt_path, receipt)
        all_receipts.append(receipt)
        atomic_json(ROOT / "preprocessing-summary.json",
                    [{"subject": a["subject"], "pairs": a["pairs"], "errors": a["errors"]} for a in all_receipts])
        print("COMPLETE_PATIENT", subject, len(y), len(errors), flush=True)
    evidence = {str(p): digest(p) for p in receipt_dir.glob("*.json")}
    atomic_json(ROOT / "unit-receipt.json", {
        "producer_source_sha256": source_hash, "cache_units": "microvolts", "evidence_files": evidence,
        "patients": {r["subject"]: {"cache_sha256": r["cache_sha256"],
                                   "header_evidence_sha256": digest(receipt_dir / f"{r['subject']}.json")}
                     for r in all_receipts}})
    assert digest(__file__) == source_hash
    print("PREPROCESS_FINISHED", len(all_receipts), flush=True)


if __name__ == "__main__":
    main()
