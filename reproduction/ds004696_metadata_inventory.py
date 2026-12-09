"""Metadata-only public acquisition; never downloads recordings or outcomes."""
import collections
import csv
import hashlib
import io
import json
import pathlib
import urllib.request

ROOT = pathlib.Path.home() / "research/external/ds004696"
ROOT.mkdir(parents=True, exist_ok=True)
REPO = "OpenNeuroDatasets/ds004696"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "metadata-readiness-audit"})
    with urllib.request.urlopen(req, timeout=45) as response:
        return response.read()


tree = json.loads(get(f"https://api.github.com/repos/{REPO}/git/trees/main?recursive=1"))
assert not tree["truncated"]
sha = tree["sha"]
blobs = [x for x in tree["tree"] if x["type"] == "blob"]
selected = [
    x for x in blobs
    if not x["path"].startswith(".git/")
    and (not x["path"].startswith("derivatives/")
         or x["path"] == "derivatives/MNI/sub-all_ses-ieeg01_space-MNI152NLin6Sym_electrodes.tsv")
    and (x["path"].endswith((".tsv", ".json", ".vhdr", ".vmrk"))
         or x["path"] in ("README", "CHANGES", "LICENSE", ".gitattributes"))
]
manifest = {"repository": REPO, "commit": sha, "tree": blobs, "metadata": []}
summary = {"commit": sha, "counts": dict(collections.Counter(
    pathlib.PurePosixPath(x["path"]).suffix for x in blobs)),
    "subjects": {}, "metadata_errors": []}
for item in selected:
    path = item["path"]
    try:
        data = get(f"https://raw.githubusercontent.com/{REPO}/{sha}/{path}")
        if len(data) > 5_000_000:
            raise ValueError("metadata exceeds 5 MB cap")
        destination = ROOT / "metadata" / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        manifest["metadata"].append({"path": path, "bytes": len(data),
                                     "sha256": hashlib.sha256(data).hexdigest()})
        if path.endswith(".tsv"):
            text = data.decode()
            rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
            subject = path.split("/")[0]
            record = summary["subjects"].setdefault(subject, {})
            if path.endswith("_events.tsv"):
                record.setdefault("events", []).append({
                    "path": path, "rows": len(rows),
                    "columns": list(rows[0]) if rows else [],
                    "examples": rows[:3],
                    "value_counts": {k: dict(collections.Counter(r.get(k, "") for r in rows))
                                     for k in (rows[0] if rows else {})
                                     if k not in ("onset", "duration", "sample")}
                })
            elif path.endswith("_electrodes.tsv"):
                record.setdefault("electrodes", []).append({
                    "path": path, "rows": len(rows),
                    "columns": list(rows[0]) if rows else [],
                    "examples": rows[:3],
                    "thalamic_rows": [r for r in rows if "thalam" in str(r).lower()],
                })
    except Exception as exc:
        summary["metadata_errors"].append({"path": path, "error": str(exc)})
(ROOT / "acquisition-manifest.json").write_text(json.dumps(manifest, indent=2))
(ROOT / "metadata-summary.json").write_text(json.dumps(summary, indent=2))
binary = [x for x in blobs if x["path"].endswith(".tdat")]
manifest["binary_pointer_examples"] = [
    {"path": x["path"], "pointer": get(
        f"https://raw.githubusercontent.com/{REPO}/{sha}/{x['path']}").decode()}
    for x in binary[:3] if x.get("size", 0) < 1000
]
(ROOT / "acquisition-manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps({"commit": sha, "blobs": len(blobs), "selected": len(selected),
                  "metadata_bytes": sum(x["bytes"] for x in manifest["metadata"]),
                  "errors": summary["metadata_errors"],
                  "summary": str(ROOT / "metadata-summary.json")}, indent=2))
