"""Canonical serialization shared by original and independent regeneration."""
import csv
import hashlib
import json
from pathlib import Path

p = Path.home() / "research/model-centered-package-20261204/performance"
for name in ["results", "regeneration_check"]:
    d = p/name
    den = json.loads((d/"denominators.json").read_text())
    den["contexts"].sort(key=lambda r: tuple(r[k] for k in
                           ["dataset", "design", "task", "budget", "patient", "context"]))
    (d/"denominators.json").write_text(json.dumps(den, indent=2, sort_keys=True, allow_nan=False)+"\n")
    schema = {}
    for path in sorted(d.glob("*.csv")):
        with path.open() as f:
            reader = csv.DictReader(f)
            fields = sorted(reader.fieldnames)
            rows = list(reader)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)
        if path.name in ["metrics.csv","comparisons.csv","patient_metrics.csv",
                         "context_metrics.csv","denominators.csv"]:
            schema[path.name] = fields
    (d/"schema.json").write_text(json.dumps(schema,indent=2,sort_keys=True)+"\n")
    hashes = {f.name:hashlib.sha256(f.read_bytes()).hexdigest()
              for f in sorted(d.iterdir()) if f.is_file() and f.name!="output_hashes.json"}
    (d/"output_hashes.json").write_text(json.dumps(hashes,indent=2,sort_keys=True)+"\n")
a=json.loads((p/"results/output_hashes.json").read_text())
b=json.loads((p/"regeneration_check/output_hashes.json").read_text())
diff={k:[a.get(k),b.get(k)] for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k)}
receipt=dict(status="passed" if not diff else "failed", files_compared=len(a),
             differences=diff, full_standalone_rescoring_completed=True,
             serialization="Sorted CSV field names, denominator context keys, and schema fields",
             numerical_recalculation=False)
(p/"determinism.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
print(json.dumps(receipt,indent=2))
assert not diff
