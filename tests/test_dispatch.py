"""Software-level functional test of the dispatch rule with predefined requests."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "online" / "main_system"))
from Layer2STD_dispatch import DispatchList  # noqa: E402

S = lambda a, b, c: {"safety": a, "spatial": b, "operation": c}
rows = []

def record(name, expected, observed, note=""):
    ok = expected == observed
    rows.append({"scenario": name, "expected": expected, "observed": observed, "pass": ok, "note": note})
    assert ok, (name, expected, observed)

# 1 two simultaneous requests, different C_i -> lower index first
d = DispatchList(); d.add("WS1", S(80, 70, 70)); d.add("WS2", S(40, 60, 60))
record("S1 different C_i", ["WS2", "WS1"], [d.dispatch_next().workstation_id, (d.finish(), d.dispatch_next().workstation_id)[1]],
       "C(WS1)=73.0, C(WS2)=52.0")
# 2 equal C_i -> first come first served
d = DispatchList(); d.add("WS1", S(60, 60, 60)); d.add("WS2", S(60, 60, 60))
record("S2 tie on C_i", ["WS1", "WS2"], [d.dispatch_next().workstation_id, (d.finish(), d.dispatch_next().workstation_id)[1]],
       "C=60.0 for both; arrival order")
# 3 same overall mean, lower safety -> higher priority (safety weight 0.4)
d = DispatchList(); d.add("WS1", S(70, 50, 50)); d.add("WS2", S(50, 60, 60))
record("S3 safety weighting", "WS2", d.dispatch_next().workstation_id, "C(WS1)=58.0, C(WS2)=56.0")
# 4 request arriving while the cobot is busy waits until finish()
d = DispatchList(); d.add("WS1", S(70, 70, 70)); first = d.dispatch_next().workstation_id
d.add("WS2", S(20, 20, 20)); busy = d.dispatch_next()
d.finish(); nxt = d.dispatch_next().workstation_id
record("S4 cobot occupied", ["WS1", None, "WS2"], [first, busy, nxt], "WS2 retained while WS1 is served")
# 5 repeated diagnosis from the same workstation updates the pending request
d = DispatchList(); d.add("WS1", S(70, 70, 70)); d.add("WS2", S(65, 65, 65)); d.add("WS1", S(30, 30, 30))
record("S5 update pending request", (2, "WS1", 1), (len(d.pending), d.order()[0].workstation_id, d.pending["WS1"].request_id),
       "one pending request per workstation; C(WS1) 70.0 -> 30.0")
# 6 failed localisation removes the request and frees the cobot
d = DispatchList(); d.add("WS1", S(40, 40, 40)); d.add("WS2", S(50, 50, 50)); d.dispatch_next()
dropped = d.finish(localised=False)
record("S6 failed localisation", ("dropped", "WS2"), (dropped.status, d.dispatch_next().workstation_id), "WS1 dropped, WS2 served next")

json.dump(rows, open(Path(__file__).with_name("dispatch_test_results.json"), "w"), indent=1)
print(f"{sum(r['pass'] for r in rows)}/{len(rows)} scenarios passed")
for r in rows: print(r["scenario"], "|", r["note"], "|", "PASS" if r["pass"] else "FAIL")
