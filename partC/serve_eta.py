"""serve_eta.py -- keep the Part C Ray Serve app running (for the smoke test / demo) until Ctrl+C.

Run from the assignment root folder (port 8000 must be free):
    python partC/serve_eta.py --weight 0.1
    python partC/serve_eta.py --weight 0.2 --extra-work-ms 0
Then e.g.
    curl -s -X POST http://127.0.0.1:8000/v1/models/eta:predict -H "Content-Type: application/json" \
         -H "X-Beta: 1" -d '{"customer_id":"c1","instances":[{...7 features...}]}'
"""
import argparse
import os
import signal
import sys
import time

import ray
from ray import serve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eta_ray  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight", type=float, default=0.1)
    ap.add_argument("--extra-work-ms", type=float, default=0.0)
    a = ap.parse_args()
    ray.init(num_cpus=2, runtime_env={"working_dir": HERE}, include_dashboard=False, logging_level="ERROR")
    serve.start(http_options={"host": "127.0.0.1", "port": 8000})
    serve.run(eta_ray.build(weight=a.weight, extra_work_ms=a.extra_work_ms), name="eta", route_prefix="/")
    print(f"\nETA canary app running on http://127.0.0.1:8000/v1/models/eta:predict "
          f"(weight={a.weight}, 2-CPU Ray). Press Ctrl+C to stop.\n", flush=True)
    stop = {"flag": False}

    def _stop(signum, frame):                       # Ctrl+C (SIGINT) or kill (SIGTERM)
        stop["flag"] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    while not stop["flag"]:
        time.sleep(0.5)
    print("Shutting down Serve and Ray ...", flush=True)
    serve.shutdown()
    ray.shutdown()
    print("Stopped. Port 8000 is free.", flush=True)
