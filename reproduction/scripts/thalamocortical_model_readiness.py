"""Create metadata-only, contact-disjoint source splits. No waveform training."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

from thalamocortical_metadata_pilot import TH, NONCORTEX, eligible


def contact_components(sources):
    """Transitive shared-contact components, not merely pairwise matching."""
    pending = set(sources)
    components = []
    while pending:
        seed = min(pending)
        pending.remove(seed)
        members = {seed}
        contacts = set(sources[seed])
        changed = True
        while changed:
            changed = False
            for source in sorted(pending):
                if contacts.intersection(sources[source]):
                    pending.remove(source)
                    members.add(source)
                    contacts.update(sources[source])
                    changed = True
        components.append((sorted(members), sorted(contacts)))
    return components


def build(rows):
    groups = collections.defaultdict(list)
    for index, r in enumerate(rows):
        groups[r["aSubID"], r["stim_chan"], r["record_chan"]].append((index, r))
    entries = collections.defaultdict(list)
    for key, rr in groups.items():
        if not all(eligible(r) for _, r in rr):
            continue
        identities = {(r["umapAct"], r["JP_label_out"], r["JP_label_in"],
                       r["sc1"], r["sc2"], r["rc1"], r["rc2"]) for _, r in rr}
        if len(identities) != 1:
            continue
        r = rr[0][1]
        if r["JP_label_out"] not in TH or r["JP_label_in"] in NONCORTEX:
            continue
        entries[key[0]].append({"source": key[1], "receiver": key[2],
                               "source_contacts": [r["sc1"], r["sc2"]],
                               "receiver_contacts": [r["rc1"], r["rc2"]],
                               "metadata_row_indices_zero_based": [i for i, _ in rr],
                               "author_activation": int(r["umapAct"]),
                               "subdivision": r["JP_label_out"]})
    summaries, folds = [], []
    for patient, data in sorted(entries.items()):
        sources = {e["source"]: e["source_contacts"] for e in data}
        comps = contact_components(sources)
        ranked = sorted(comps, key=lambda c: hashlib.sha256(
            (patient + "|" + "|".join(c[0]) + "|20261202").encode()).hexdigest())
        summaries.append({"patient": patient, "sources": len(sources),
                          "contact_disjoint_source_groups": len(comps),
                          "directed_pairs": len(data),
                          "can_holdout_with_one_calibration_group": len(comps) >= 2,
                          "can_holdout_with_two_calibration_groups": len(comps) >= 3})
        # Same held-out group at all budgets; fixed outcome-blind ordering.
        if len(ranked) < 2:
            continue
        test_sources, test_contacts = set(ranked[0][0]), set(ranked[0][1])
        test = [e for e in data if e["source"] in test_sources]
        for budget in (0, 1, 2):
            if budget > len(ranked)-1:
                continue
            chosen = ranked[1:1+budget]
            calibration_sources = {s for c in chosen for s in c[0]}
            calibration = [e for e in data if e["source"] in calibration_sources
                           and not test_contacts.intersection(e["receiver_contacts"])]
            assert not test_sources.intersection(calibration_sources)
            assert all(not test_contacts.intersection(e["source_contacts"] + e["receiver_contacts"])
                       for e in calibration)
            folds.append({"outer_test_patient": patient,
                          "outer_training_patients": sorted(set(entries)-{patient}),
                          "calibration_group_budget": budget,
                          "actual_calibration_sources": len(calibration_sources),
                          "test_sources": sorted(test_sources),
                          "test_contacts": sorted(test_contacts),
                          "calibration": calibration, "test": test,
                          "unused_patient_responses": "not accessible to model"})
    return summaries, folds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    raw = args.metadata.read_bytes()
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    summaries, folds = build(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"status": "metadata_split_ready_waveform_gate_closed",
              "patients": len(summaries),
              "patients_two_or_more_source_groups": sum(s["contact_disjoint_source_groups"] >= 2 for s in summaries),
              "patients_three_or_more_source_groups": sum(s["contact_disjoint_source_groups"] >= 3 for s in summaries),
              "total_directed_pairs": sum(s["directed_pairs"] for s in summaries),
              "total_sources": sum(s["sources"] for s in summaries),
              "fold_budget_entries": len(folds),
              "metadata_sha256": hashlib.sha256(raw).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "gates": {"exact_waveform_zero": "unresolved",
                        "original_normalization": "unresolved",
                        "final_badChan_new": "unresolved"},
              "limitations": ["Metadata labels inherit global processing.",
                              "Source groups are contact-disjoint, not necessarily shaft-disjoint.",
                              "Budget is groups, not individual pulse trains or clinical time.",
                              "Repeated waveform blocks require explicit aggregation policy.",
                              "No waveforms fitted and no predictive performance measured."]}
    (args.output/"report.json").write_text(json.dumps(report, indent=2))
    (args.output/"splits.json").write_text(json.dumps(folds, indent=2))
    with (args.output/"patients.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
