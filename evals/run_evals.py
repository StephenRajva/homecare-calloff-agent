"""Evals: (1) assignment strategies on 300 call-off scenarios, (2) the agent end to end, (3) intake extraction.

Writes evals/results.md and evals/results.json. Run:  python evals/run_evals.py
"""
from __future__ import annotations

import copy
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from carepilot import agent, intake, matching, synthetic  # noqa: E402

STRATEGIES = {"Nearest free caregiver (baseline)": matching.assign_nearest,
              "Greedy best score": matching.assign_greedy,
              "Optimal batch (Hungarian)": matching.assign_optimal}


def check(assign, batch, ag, booked):
    """Re-check every assignment against hard rules, including clashes created inside the batch."""
    taken = {k: list(v) for k, v in booked.items()}
    added: dict[str, float] = {}
    filled = bad = cont = 0
    miles, scores, cost = [], [], 0.0
    for s in sorted(batch, key=lambda s: (s.weekday, s.start_hour)):
        cid = assign.get(s.id)
        if not cid:
            continue
        filled += 1
        cg, cl = ag.caregivers[cid], ag.clients[s.client_id]
        if matching.violations(cg, cl, s, taken, added.get(cid, 0)):
            bad += 1
        c = matching.score(cg, cl, s, added.get(cid, 0))
        cont += c.continuity
        miles.append(c.miles)
        scores.append(c.score)
        cost += c.cost
        taken.setdefault(cid, []).append(s)
        added[cid] = added.get(cid, 0) + s.hours
    return filled, bad, cont, miles, scores, cost


def eval_strategies(ag, booked, scenarios):
    rows = {}
    for name, fn in STRATEGIES.items():
        tot = filled = bad = cont = 0
        miles, scores, cost, ms = [], [], 0.0, []
        for batch in scenarios:
            t0 = time.perf_counter()
            a = fn(batch, ag.clients, ag.caregivers, booked)
            ms.append((time.perf_counter() - t0) * 1000)
            f, b, c, m, s, co = check(a, batch, ag, booked)
            tot += len(batch); filled += f; bad += b; cont += c; miles += m; scores += s; cost += co
        rows[name] = {"visits": tot, "fill_rate_pct": round(100 * filled / tot, 1),
                      "rule_violation_pct": round(100 * bad / max(filled, 1), 1),
                      "continuity_pct": round(100 * cont / max(filled, 1), 1), "avg_miles": round(statistics.mean(miles), 1),
                      "avg_match_score": round(statistics.mean(scores), 1), "cost_per_filled_visit_usd": round(cost / max(filled, 1), 2),
                      "p95_latency_ms": round(sorted(ms)[int(0.95 * len(ms))], 1)}
    return rows


def eval_agent(ag, booked, scenarios, n=150):
    outcomes, steps, viol = {"assigned": 0, "escalated": 0}, [], 0
    for batch in scenarios[:n]:
        s = batch[0]
        a = copy.copy(ag)
        a.shifts = {s.id: s}
        a.booked = {k: list(v) for k, v in booked.items()}
        a.assignments, a.outbox, a.escalations = {}, [], []
        r = agent.recover(a, s.id, agent.RulePolicy())
        outcomes[r["outcome"]] += 1
        steps.append(len(r["trace"]))
        if r["caregiver_id"]:
            before = {k: [x for x in v if x.id != s.id] for k, v in a.booked.items()}
            viol += bool(matching.violations(ag.caregivers[r["caregiver_id"]], ag.clients[s.client_id], s, before))
    return {"call_offs": n, "assigned_pct": round(100 * outcomes["assigned"] / n, 1),
            "escalated_pct": round(100 * outcomes["escalated"] / n, 1), "rule_violations": viol,
            "median_tool_calls": statistics.median(steps)}


def eval_intake():
    rows = [json.loads(l) for l in (ROOT / "data" / "intake_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fields = list(rows[0]["label"])
    correct = {f: 0 for f in fields}
    misses = []
    for r in rows:
        pred = intake.extract(r["note"])
        for f in fields:
            if pred[f] == r["label"][f]:
                correct[f] += 1
            else:
                misses.append({"note": r["note"], "field": f, "expected": r["label"][f], "got": pred[f]})
    per = {f: round(100 * c / len(rows), 1) for f, c in correct.items()}
    exact = sum(all(intake.extract(r["note"])[f] == r["label"][f] for f in fields) for r in rows)
    return {"notes": len(rows), "field_accuracy_pct": per, "all_fields_correct_pct": round(100 * exact / len(rows), 1), "misses": misses}


def main():
    ag = synthetic.build()
    booked = synthetic.base_bookings(ag)
    scenarios = synthetic.calloff_scenarios(ag)
    res = {"strategies": eval_strategies(ag, booked, scenarios), "agent": eval_agent(ag, booked, scenarios), "intake": eval_intake()}
    (ROOT / "evals" / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    st = res["strategies"]
    cols = list(next(iter(st.values())))
    md = ["# Eval results", "", f"300 call-off scenarios (1-8 overlapping morning visits each, {sum(len(b) for b in scenarios)} visits), "
          f"{len(ag.caregivers)} caregivers, {len(ag.clients)} clients. Synthetic data, fixed seeds.", "",
          "## 1. Assignment strategies", "", "| Strategy | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    md += [f"| {k} | " + " | ".join(str(v[c]) for c in cols) + " |" for k, v in st.items()]
    a = res["agent"]
    md += ["", "## 2. Agent end to end (rule policy)", "", f"- Call-offs: {a['call_offs']}", f"- Covered automatically: {a['assigned_pct']}%",
           f"- Escalated to a coordinator: {a['escalated_pct']}%", f"- Hard-rule violations in assignments: {a['rule_violations']}",
           f"- Median tool calls per call-off: {a['median_tool_calls']}"]
    i = res["intake"]
    md += ["", "## 3. Intake extraction", "", f"{i['notes']} labelled notes; all fields correct on {i['all_fields_correct_pct']}%.", "",
           "| Field | Accuracy % |", "|---|---|"] + [f"| {f} | {v} |" for f, v in i["field_accuracy_pct"].items()]
    if i["misses"]:
        md += ["", "Misses (kept visible on purpose - these are the next rules or the LLM extractor to try):", ""]
        md += [f"- `{m['field']}`: expected {m['expected']!r}, got {m['got']!r} - \"{m['note']}\"" for m in i["misses"]]
    (ROOT / "evals" / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return res


if __name__ == "__main__":
    main()
