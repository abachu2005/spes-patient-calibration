"""Read-only seals/inventory check. Prints JSON; never refits or rewrites evidence."""
import hashlib,json
from pathlib import Path
ROOT=Path.home()/"research"
HERE=Path(__file__).resolve().parent

def digest(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()

def check_files(base,files):
 failures=[]
 for name,sha in files.items():
  p=Path(name) if Path(name).is_absolute() else base/name
  if not p.exists() or digest(p)!=sha: failures.append(str(p))
 return {"checked":len(files),"failures":failures}

inventory=json.loads((HERE/"source-inventory.json").read_text())
result={"copied_sources":check_files(HERE.parent,{v["copy"]:v["sha256"] for v in inventory["files"]})}
for label,relative,filename in [
 ("discovery_joint_cost","artifacts/thalamocortical_exploratory_joint_cost_20261203_v1","final_output_hashes.json"),
 ("exact_kernel","artifacts/thalamocortical_exact_kernel_capacity_20261203_v1","final_output_hashes.json"),
 ("mayo_primary","ds004696-certified-refit-20261203-final","manifest.json"),
 ("timing","ds004696-timing-sensitivity-20261203-run01","manifest.json"),
 ("plateau_baseline","ds004696-plateau-baseline-20261203-run01","manifest.json")]:
 base=ROOT/relative;seal=base/filename;data=json.loads(seal.read_text());files=data.get("files",data)
 result[label]={"seal_sha256":digest(seal),**check_files(base,files)}
stats=ROOT/"artifacts/thalamocortical_publication_statistics_v1/publication_statistics.json"
statdata=json.loads(stats.read_text());result["primary_statistics"]={"report_sha256":digest(stats),**check_files(ROOT,statdata["artifact_sha256"])}
rank=ROOT/"artifacts/rank-uncertainty-v1/rank_uncertainty.json"
data=json.loads(rank.read_text());result["rank"]={"report_sha256":digest(rank),**check_files(ROOT,data["artifact_sha256"])}
result["rank"]["expected_historical_exception"]=str(ROOT/"docs/thalamocortical-rank-uncertainty.md")
print(json.dumps(result,indent=2))
assert all(not v["failures"] for k,v in result.items() if k!="rank"),"unexpected inventory/seal failure"
assert result["rank"]["failures"]==[result["rank"]["expected_historical_exception"]],"rank custody exception changed"
