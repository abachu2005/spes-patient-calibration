"""Metadata eligibility, source components and public S3 metadata manifest."""
import collections
import csv
import io
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

root = Path.home() / "research/external/ds004696"
records = []
for events in sorted((root / "metadata").rglob("*events.tsv")):
    directory = events.parent
    def table(path):
        return list(csv.DictReader(io.StringIO(path.read_text()), delimiter="\t"))
    electrodes = {r["name"]: r for r in table(next(directory.glob("*electrodes.tsv")))}
    channels = table(next(directory.glob("*channels.tsv")))
    rows = table(events)
    grouped = collections.defaultdict(list)
    for row in rows:
        pair = row["electrical_stimulation_site"]
        grouped[pair].append(row)
    contacts = {p: p.split("-") for p in grouped}
    parent = {p: p for p in contacts}
    def find(p):
        while parent[p] != p:
            p = parent[p]
        return p
    for a in contacts:
        for b in contacts:
            if set(contacts[a]) & set(contacts[b]):
                parent[find(a)] = find(b)
    components = collections.defaultdict(list)
    for pair in contacts:
        components[find(pair)].append(pair)
    pair_records = []
    for pair, trials in grouped.items():
        valid = [r for r in trials if r["status"] == "good"]
        currents = dict(collections.Counter(r["electrical_stimulation_current"] for r in valid))
        labels = [electrodes.get(c, {}).get("Destrieux_label_text", "UNMATCHED") for c in contacts[pair]]
        pair_records.append({"pair": pair, "labels": labels, "good": len(valid),
                             "good_current_counts": currents,
                             "strict_thalamic": all("thalam" in label.lower() for label in labels)})
    records.append({
        "subject": events.parts[-4], "events": len(rows),
        "good": sum(r["status"] == "good" for r in rows),
        "pairs": len(grouped), "components": list(components.values()),
        "pair_trials_minmax": [min(len(x) for x in grouped.values()), max(len(x) for x in grouped.values())],
        "pairs_good_6mA_ge8": sum(x["good_current_counts"].get("6.0 mA", 0) >= 8 for x in pair_records),
        "thalamic_contacts": [k for k, v in electrodes.items() if "thalam" in str(v).lower()],
        "thalamic_pairs": [x for x in pair_records if any("thalam" in y.lower() for y in x["labels"])],
        "channel_columns": list(channels[0]), "channel_examples": channels[:2],
        "channel_status": dict(collections.Counter(r.get("status") for r in channels)),
        "unmatched_pairs": [x["pair"] for x in pair_records if "UNMATCHED" in x["labels"]],
        "pairs_inventory": pair_records,
    })
(root / "eligibility.json").write_text(json.dumps(records, indent=2))
for record in records:
    print(json.dumps({k: v for k, v in record.items() if k != "pairs_inventory"}))
url = "https://s3.amazonaws.com/openneuro.org?list-type=2&prefix=ds004696/&max-keys=1000"
objects = []
while url:
    with urllib.request.urlopen(url, timeout=45) as response:
        xml = ET.fromstring(response.read())
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    objects.extend({"key": x.find("s:Key", ns).text, "size": int(x.find("s:Size", ns).text),
                    "etag": x.find("s:ETag", ns).text}
                   for x in xml.findall("s:Contents", ns))
    token = xml.find("s:NextContinuationToken", ns)
    if token is None:
        break
    from urllib.parse import quote
    url = "https://s3.amazonaws.com/openneuro.org?list-type=2&prefix=ds004696/&max-keys=1000&continuation-token=" + quote(token.text, safe="")
(root / "s3-object-manifest.json").write_text(json.dumps(objects, indent=2))
per_subject = {}
for i in range(1, 9):
    sub = f"sub-{i:02d}"
    data = [x for x in objects if f"/{sub}/" in x["key"] and ".mefd/" in x["key"]]
    per_subject[sub] = {"files": len(data), "bytes": sum(x["size"] for x in data)}
print("S3", json.dumps({"objects": len(objects), "total_bytes": sum(x["size"] for x in objects),
                         "raw": per_subject, "examples": objects[:3]}))
