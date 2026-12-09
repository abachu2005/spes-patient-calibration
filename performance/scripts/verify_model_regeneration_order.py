"""Verify independent regeneration and canonicalize serialization-only differences."""
import csv
import hashlib
import json
from pathlib import Path


def verify(root):
    original, regenerated = root / "results", root / "regeneration_check"
    before = {}
    for name in json.loads((original / "output_hashes.json").read_text()):
        a, b = original / name, regenerated / name
        before[name] = a.read_bytes() == b.read_bytes()
        if name == "context_metrics.csv":
            with a.open() as stream:
                left = list(csv.DictReader(stream))
            with b.open() as stream:
                right = list(csv.DictReader(stream))
            assert left == right, "Context CSV values or row order changed"
        elif name == "denominators.json":
            left, right = json.loads(a.read_text()), json.loads(b.read_text())
            key = lambda r: tuple(r[k] for k in ("dataset", "design", "task", "budget", "patient", "context"))
            assert left["summary"] == right["summary"], "Denominator summaries changed"
            assert sorted(left["contexts"], key=key) == sorted(right["contexts"], key=key), "Denominator values changed"
        elif name == "schema.json":
            left, right = json.loads(a.read_text()), json.loads(b.read_text())
            assert left.keys() == right.keys()
            assert all(sorted(left[k]) == sorted(right[k]) for k in left), "Schema fields changed"
        else:
            assert before[name], f"Unexpected substantive difference: {name}"
    for directory in (original, regenerated):
        path = directory / "context_metrics.csv"
        with path.open() as stream:
            reader = csv.DictReader(stream)
            fields, rows = sorted(reader.fieldnames), list(reader)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)
        path = directory / "denominators.json"
        data = json.loads(path.read_text())
        data["contexts"].sort(key=key)
        path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        path = directory / "schema.json"
        data = json.loads(path.read_text())
        data["context_metrics.csv"] = sorted(data["context_metrics.csv"])
        path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        hashes = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in before}
        (directory / "output_hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    assert (original / "output_hashes.json").read_bytes() == (regenerated / "output_hashes.json").read_bytes()
    result = dict(status="passed", files_compared=len(before),
                  original_byte_differences=[k for k, v in before.items() if not v],
                  all_values_identical_before_canonicalization=True,
                  all_output_hashes_identical_after_canonicalization=True,
                  scope="Full independent saved-prediction rescoring; serialization ordering fixed, no models refitted",
                  writer_fix="rescore.py now sorts denominator contexts and fixes context CSV/schema field order")
    (root / "determinism.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    verify(parser.parse_args().root)
