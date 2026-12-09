"""Seal verified exploratory outputs, including supplementary rescoring files."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thalamocortical_matched_budget_audit as m

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
output = args.output
receipt = json.loads((output / "provenance.json").read_text())
assert receipt["source_sha256"] == m.digest(Path(__file__).parent / "thalamocortical_exploratory_completion.py")
for path, expected in receipt["certified_hashes_before"].items():
    assert m.digest(path) == expected
summary = json.loads((output / "verification_summary.json").read_text())
assert summary["reconstructed_predictions"] and summary["certified_unchanged"]
hashes = {str(p.relative_to(output)): m.digest(p) for p in sorted(output.rglob("*"))
          if p.is_file() and p.name != "final_output_hashes.json"}
sources = {name: m.digest(Path(__file__).parent / name) for name in (
    "thalamocortical_exploratory_completion.py", "thalamocortical_exploratory_verify.py",
    "thalamocortical_exploratory_seal.py")}
m.put(output / "final_output_hashes.json", dict(status="sealed_post_discovery_exploratory",
                                               files=hashes, sources=sources,
                                               verified_predictions=summary["context_predictions_rescored"]))
print(json.dumps(dict(files=len(hashes), final_receipt_sha256=m.digest(output / "final_output_hashes.json"))))
