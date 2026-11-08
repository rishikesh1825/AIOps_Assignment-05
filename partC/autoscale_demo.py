"""autoscale_demo.py -- (optional evidence) watch the candidate autoscale 1 -> 3 -> 1 replicas.

Run from the assignment root folder (port 8000 must be free):
    python partC/autoscale_demo.py 2>&1 | tee partC/autoscale_output.txt

Deploys build(weight=1.0, extra_work_ms=30) so every customer goes to the candidate and each
request costs ~30 ms of CPU, sends a 25 s burst from 12 concurrent clients, then idles, and
prints the candidate's replica count every 2 s.
"""
import os
import sys
import threading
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


def n_cand():
    d = serve.status().applications["eta"].deployments["EtaModel_candidate_v2"]
    return dict(d.replica_states)


def main(burst_s=25, idle_s=80, clients=12):
    ray.init(num_cpus=2, runtime_env={"working_dir": HERE}, include_dashboard=False, logging_level="ERROR")
    serve.start(http_options={"host": "127.0.0.1", "port": 8000})
    serve.run(eta_ray.build(weight=1.0, extra_work_ms=30), name="eta", route_prefix="/")
    print("autoscaling_config:", eta_ray.CANDIDATE_AUTOSCALING)

    stop = time.time() + burst_s
    done = [0]

    def client(i):
        s = requests.Session()
        while time.time() < stop:
            s.post(URL, json={"customer_id": f"c{i}", "instances": [ROW]}, timeout=30)
            done[0] += 1

    threads = [threading.Thread(target=client, args=(i,)) for i in range(clients)]
    t0 = time.time()
    for t in threads:
        t.start()
    while time.time() - t0 < burst_s + idle_s:
        phase = "BURST" if time.time() < stop else "idle "
        print(f"t={time.time() - t0:5.1f}s  {phase}  requests so far={done[0]:5d}  candidate replicas={n_cand()}")
        time.sleep(2)
    for t in threads:
        t.join()
    serve.shutdown()
    ray.shutdown()


if __name__ == "__main__":
    main()
