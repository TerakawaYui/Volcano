"""Merge visual-inspection decisions (`accept` / `defer` / `exclude`) into a separate catalogue."""

import argparse
import hashlib
import json
from pathlib import Path

from pipeline.joint_search import deduplicate
from pipeline.storage import dump_json, read_csv, write_csv


def typed(row):
    out = {}
    for k, v in row.items():
        if v in ("True", "False"):
            out[k] = v == "True"
        else:
            try:
                out[k] = float(v) if any(c in v for c in ".eE") else int(v)
            except (ValueError, TypeError):
                out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("--decisions", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    source = a.source.resolve()
    out = a.output.resolve()
    if out == source:
        raise ValueError("Reviewed output must be separate from automatic catalogue")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8-sig"))
    rows = [typed(r) for r in read_csv(source / "catalog.csv")]
    byid = {r["candidate_id"]: r for r in rows}
    decisions = read_csv(a.decisions)
    ledger = []
    seen = {}
    for d in decisions:
        cid = d["candidate_id"]
        decision = d["decision"]
        if decision not in ("accept", "defer", "exclude"):
            raise ValueError("Unknown review decision " + decision)
        if cid in seen and seen[cid] != decision:
            raise ValueError("Conflicting human reviews " + cid)
        seen[cid] = decision
        row = byid.get(cid)
        if row is None:
            if decision == "accept":
                raise ValueError("Cannot accept an absent automatic candidate: " + cid)
            ledger.append(
                d
                | dict(
                    automatic_tier="not_in_accepted_catalogue",
                    reviewed_tier="not_in_accepted_catalogue",
                )
            )
            continue
        row.setdefault("automatic_tier", row["tier"])
        row.setdefault("automatic_reason", row["reason"])
        row.update(
            review_decision=decision,
            review_comment=d.get("comment", ""),
            review_feedback_id=d.get("feedback_id", ""),
        )
        if decision == "accept":
            row.update(tier="result", reason="human_confirmed_structure")
        elif decision == "defer":
            row.update(tier="unconfirmed_result", reason="human_deferred_structure")
        else:
            row.update(tier="excluded", reason="human_excluded_structure")
        ledger.append(
            d | dict(automatic_tier=row["automatic_tier"], reviewed_tier=row["tier"])
        )
    for row in rows:
        row.setdefault("automatic_tier", row["tier"])
        row.setdefault("automatic_reason", row["reason"])
        row.setdefault("review_decision", "none")
        row.setdefault("review_comment", "")
        row.setdefault("review_feedback_id", "")
    eligible = [r for r in rows if r["tier"] != "excluded"]

    def priority(row):
        return (
            row["tier"] != "result",
            row["review_decision"] != "accept",
            -row["shell_snr"],
            row["rank"],
        )

    kept, duplicates = deduplicate(
        eligible, manifest["beam_fwhm_px"], priority_key=priority
    )
    out.mkdir(parents=True, exist_ok=True)
    for tier in ("result", "unconfirmed_result"):
        write_csv(out / tier / "catalog.csv", [r for r in kept if r["tier"] == tier])
    write_csv(out / "catalog.csv", kept)
    write_csv(out / "review_decisions.csv", ledger)
    write_csv(out / "review_excluded.csv", [r for r in rows if r["tier"] == "excluded"])
    sha = hashlib.sha256(
        (source / "manifest.json").read_bytes()
        + a.decisions.read_bytes()
        + Path(__file__).read_bytes()
    ).hexdigest()
    report = dict(
        result=sum(r["tier"] == "result" for r in kept),
        unconfirmed_result=sum(r["tier"] == "unconfirmed_result" for r in kept),
        review_accept_from_weak=sum(
            r.get("automatic_tier") != "result" and r["tier"] == "result" for r in kept
        ),
        review_defer_from_result=sum(
            r.get("automatic_tier") == "result" and r["tier"] == "unconfirmed_result"
            for r in kept
        ),
        review_duplicates=len(duplicates),
        decisions=len(ledger),
    )
    dump_json(
        out / "source_cache.json",
        dict(
            automatic_run=str(source),
            joint_cache=str(source / "joint_state.sqlite"),
            config=manifest["config"],
        ),
    )
    dump_json(
        out / "manifest.json",
        manifest
        | dict(
            method="human_reviewed_catalogue",
            source_automatic_run=str(source),
            source_signature=manifest["signature"],
            signature=sha,
            manual_review_applied=True,
            manual_labels_used=True,
            detector_labels_used=False,
            review_decisions_sha256=hashlib.sha256(
                a.decisions.read_bytes()
            ).hexdigest(),
            figures_written=False,
            status="complete",
        )
        | report,
    )
    print("REVIEWED CATALOGUE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
