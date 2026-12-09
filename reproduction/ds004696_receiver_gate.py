"""Outcome-blind receiver coverage and one bounded MEF header/index fetch."""
import csv
import hashlib
import io
import json
import re
import urllib.request
from pathlib import Path

root = Path.home() / "research/external/ds004696"
for file in sorted((root / "metadata").rglob("*events.tsv")):
    def read(path):
        return list(csv.DictReader(io.StringIO(path.read_text()), delimiter="\t"))
    electrodes = {r["name"]: r for r in read(next(file.parent.glob("*electrodes.tsv")))}
    channels = {r["name"]: r for r in read(next(file.parent.glob("*channels.tsv")))}
    stimulated = {c for r in read(file) for c in r["electrical_stimulation_site"].split("-")}
    cortical = {n for n, r in electrodes.items()
                if r["Destrieux_label_text"].startswith(("lh_", "rh_"))
                and channels.get(n, {}).get("status") == "good"
                and channels.get(n, {}).get("type") == "SEEG"}
    pairs = []
    for name in cortical - stimulated:
        match = re.fullmatch(r"(.+?)(\d+)", name)
        if match:
            other = match[1] + str(int(match[2]) + 1)
            if other in cortical - stimulated:
                pairs.append([name, other])
    print("RECEIVERS", file.parts[-4], len(cortical), len(stimulated), len(pairs), pairs)
objects = json.loads((root / "s3-object-manifest.json").read_text())
stem = "ds004696/sub-01/ses-ieeg01/ieeg/sub-01_ses-ieeg01_task-ccep_run-01_ieeg.mefd/C3.timd/C3-000000.segd/C3-000000"
results = []
for suffix in (".tmet", ".tidx"):
    item = next(x for x in objects if x["key"] == stem + suffix)
    assert item["size"] < 500000
    with urllib.request.urlopen("https://s3.amazonaws.com/openneuro.org/" + item["key"], timeout=45) as response:
        data = response.read(500001)
    assert len(data) == item["size"]
    dest = root / "header-smoke" / item["key"].removeprefix("ds004696/")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    results.append({"key": item["key"], "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest()})
(root / "header-smoke-manifest.json").write_text(json.dumps(results, indent=2))
print("HEADERS", json.dumps(results))
