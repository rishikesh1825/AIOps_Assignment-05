"""verify_ray.py -- verify the sticky canary on a 2-CPU Ray (Module 4, Part C2).

Run from the assignment root folder (nothing else may be using port 8000):
    python partC/verify_ray.py 2>&1 | tee partC/verify_output.txt

Checks (all with assertions + printed evidence), 1000 distinct customer ids, weight = 0.2:
  (a) share routed to the candidate within +-4 pp of 0.2
  (b) 200 customers get the same arm on a second call
  (c) the same holds after redeploying the identical app (fresh replicas)
  (d) raising weight 0.2 -> 0.5: no customer who was on the candidate moves back to prod
  (e) header X-Beta: 1 forces the candidate for 50 requests
plus: replica counts, autoscaling config and CPU reservation fit on 2 CPUs.
"""
import collections
import concurrent.futures as cf
import os
import sys
import time

import requests
import ray
from ray import serve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eta_ray  # noqa: E402

URL = "http://127.0.0.1:8000/v1/models/eta:predict"
ROW = {"distance_km": 12.5, "n_stops": 4, "hour": 8, "weekday": 2,
       "traffic_index": 0.3, "rain": 0, "weight_kg": 5.0}
IDS = [f"cust-{i:05d}" for i in range(1000)]
APP = "eta"
PASSED = []


def check(name, cond, evidence):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}: {evidence}")
    assert cond, f"{name} failed: {evidence}"
    PASSED.append(name)


def deploy(weight):
    serve.run(eta_ray.build(weight=weight), name=APP, route_prefix="/")
    for _ in range(120):                                     # wait until HTTP answers
        try:
            if requests.get("http://127.0.0.1:8000/healthz", timeout=2).json()["weight"] == weight:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("app did not become ready")


def call(cid, beta=False):
    h = {"X-Beta": "1"} if beta else {}
    r = requests.post(URL, json={"customer_id": cid, "instances": [ROW]}, headers=h, timeout=30)
    r.raise_for_status()
    return r.json()


def arms(ids, beta=False):
    with cf.ThreadPoolExecutor(16) as ex:
        res = list(ex.map(lambda c: call(c, beta), ids))
    return {c: r for c, r in zip(ids, res)}


def replica_summary():
    st = serve.status().applications[APP]
    out = {}
    for name, d in st.deployments.items():
        out[name] = dict(d.replica_states)
    return out


def main():
    ray.init(num_cpus=2, runtime_env={"working_dir": HERE}, include_dashboard=False,
             logging_level="ERROR")
    serve.start(http_options={"host": "127.0.0.1", "port": 8000})
    print(f"Ray cluster resources: {ray.cluster_resources()}")

    # ------------------------------------------------------------------ deploy with weight 0.2
    deploy(0.2)
    print(f"Deployed '{APP}' with weight=0.2; replicas: {replica_summary()}")
    reserved = 2 - ray.available_resources().get("CPU", 0)
    print(f"CPU reserved by Serve replicas: {reserved:.2f} of 2 "
          f"(router 1 + prod 2 + candidate 1..3, each {eta_ray.REPLICA_CPU} CPU)")
    check("fits on 2 CPUs", reserved <= 2.0 and eta_ray.REPLICA_CPU * (1 + 2 + 3) <= 2.0,
          f"now {reserved:.2f} CPU, worst case {eta_ray.REPLICA_CPU * 6:.2f} CPU")
    print(f"Candidate autoscaling_config: {eta_ray.CANDIDATE_AUTOSCALING}")

    # ------------------------------------------------------------------ (a) share
    first = arms(IDS)
    n_v2 = sum(r["arm"] == "v2" for r in first.values())
    share = n_v2 / len(IDS)
    mismatched = sum((r["arm"] == "v2") != (r["model_version"] == "v2") for r in first.values())
    check("(a) candidate share ~ 0.2", abs(share - 0.2) <= 0.04,
          f"{n_v2}/1000 customers on v2 = {share:.3f} (allowed 0.16-0.24); "
          f"arm/model_version mismatches = {mismatched}")
    assert mismatched == 0
    served = collections.Counter((r["model_version"], r["served_by"][:8]) for r in first.values())
    print(f"    requests per (version, replica): {dict(served)}")

    # ------------------------------------------------------------------ (b) stickiness
    sample = IDS[:200]
    second = arms(sample)
    changed = [c for c in sample if second[c]["arm"] != first[c]["arm"]]
    check("(b) same arm on second call", not changed,
          f"200 customers re-called, {len(changed)} changed arm "
          f"({sum(second[c]['arm'] == 'v2' for c in sample)} of them on v2)")

    # ------------------------------------------------------------------ (c) after identical redeploy
    before = replica_summary()
    old_replicas = {r["served_by"] for r in first.values()}
    serve.delete(APP)
    deploy(0.2)
    third = arms(sample)
    new_replicas = {r["served_by"] for r in third.values()}
    changed = [c for c in sample if third[c]["arm"] != first[c]["arm"]]
    print(f"    replicas before redeploy: {sorted(x[:8] for x in old_replicas)}")
    print(f"    replicas after  redeploy: {sorted(x[:8] for x in new_replicas)} "
          f"(overlap {len(old_replicas & new_replicas)})")
    check("(c) same arm after redeploy", not changed and not (old_replicas & new_replicas),
          f"app deleted and redeployed (new replicas), {len(changed)}/200 customers changed arm")

    # ------------------------------------------------------------------ (d) weight 0.2 -> 0.5
    on_cand_02 = {c for c, r in first.items() if r["arm"] == "v2"}
    deploy(0.5)                                              # user_config update of the router
    fourth = arms(IDS)
    on_cand_05 = {c for c, r in fourth.items() if r["arm"] == "v2"}
    back_to_prod = on_cand_02 - on_cand_05
    newly_moved = on_cand_05 - on_cand_02
    check("(d) nobody moves back to prod when weight rises", not back_to_prod,
          f"v2 customers: {len(on_cand_02)} at w=0.2 -> {len(on_cand_05)} at w=0.5 "
          f"(share {len(on_cand_05) / 1000:.3f}); moved prod->cand {len(newly_moved)}, "
          f"cand->prod {len(back_to_prod)}")

    # ------------------------------------------------------------------ (e) header override
    prod_customers = [c for c in IDS if c not in on_cand_05][:50]
    beta = arms(prod_customers, beta=True)
    forced = sum(r["arm"] == "v2" and r["model_version"] == "v2" for r in beta.values())
    normal = arms(prod_customers[:10])
    check("(e) X-Beta: 1 forces candidate", forced == 50 and all(r["arm"] == "v1" for r in normal.values()),
          f"{forced}/50 prod-bucket customers served by v2 with X-Beta: 1; "
          f"the same customers without the header stay on v1 (10/10 checked)")

    print(f"\nFinal replicas: {replica_summary()}")
    print(f"\nALL {len(PASSED)} CHECKS PASSED: {PASSED}")
    serve.shutdown()
    ray.shutdown()


if __name__ == "__main__":
    main()
