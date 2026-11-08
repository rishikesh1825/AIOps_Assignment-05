# Module 4 — Assignment 5: SwiftParcel ETA service

**Name:** Rishikesh Vadlakonda · **Roll no:** DA24B050

**Machine:** Dell laptop, Ubuntu; Intel Core Ultra 7 155H (22 logical CPUs); 14 GiB RAM; Python 3.14.4; mlflow 3.15.2; ray 2.58.0; uvicorn[standard]. The load generator and the server ran on the same machine.

**Notes:** The `README.md` explains how to run everything and describes the repository layout. The screenshots are in `Screenshots/`, and `AI_Disclosure.md` describes the use of AI. The service structure (request-id middleware, hand-written Prometheus metrics, pyfunc wrapper and Serve ingress) is based on the Module 4 lecture notebooks. The code itself is for the ETA problem.

## Part A — REST service

**A1/A2.** `partA/eta_app.py` covers all seven requirements:

- The model is loaded once when the module is imported. `model` refers to the estimator, which also makes it possible to monkeypatch it in the tests.
- Pydantic checks the field ranges, while a model validator rejects deliveries that are not feasible (> 150 km and > 20 stops).
- Validation errors return the same 422 response body. Every response also includes `X-Request-ID`, either echoed from the request or generated when needed.
- `/metrics` exposes the counter and histogram. They are labelled by route template to keep the number of label values bounded, and the endpoint does not count its own requests.
- Inference errors return a generic 500 response without exposing internal details.

`partA/test_eta_app.py` has 18 tests (23 cases) covering these areas. All **23 passed**.

**A3.1 Load test** (v1, batch 1, 4 s per level). The 2-worker columns belong to A3.4.

| N | X rps (1 worker) | p50 | p95 | p99 ms | Little W = N/X ms | p95 ≤ 80? | X rps (2 workers) | p95 ms (2 w) |
|---|---|---|---|---|---|---|---|---|
| 1 | 249.5 | 3.8 | 4.6 | 5.0 | 4.0 | yes | 252.8 | 4.6 |
| 2 | 293.2 | 6.6 | 7.9 | 13.1 | 6.8 | yes | 450.0 | 5.6 |
| 4 | **314.0** | 12.4 | 17.8 | 24.4 | 12.7 | yes | **608.2** | 7.8 |
| 8 | 284.8 | 25.8 | 38.0 | 56.0 | 28.1 | yes | 579.2 | 21.7 |
| 16 | 297.0 | 52.3 | 82.5 | 109.1 | 53.9 | **no** | 538.2 | 47.9 |

There were no failed requests at any of the tested levels.

**A3.2 Saturation and capacity.**

- **Service time.** At N = 1, requests do not have to wait in a queue, so S ≈ 4 ms. This puts the maximum throughput of one worker at about 250–300 rps.
- **Saturation.** From Little's Law (N = X·W), the knee is expected around N\* ≈ X_max·S ≈ 314 × 0.004 ≈ 1.3. In the measurements, throughput stops increasing after N ≈ 2–4 and stays around 285–314 rps. After that, doubling N roughly doubles W (12.7 → 28.1 → 53.9 ms), while p50 stays close to N/X. This points to queueing as the main effect. The **saturation point is N ≈ 4, at about 300 rps**.
- **Capacity under the SLO.** The highest measured throughput that meets p95 ≤ 80 ms is **≈ 314 rps** (at N = 4). At N = 16, the SLO is no longer met, with queueing adding about 54 ms. In this case, throughput is the limiting factor rather than latency. I would leave some headroom and plan for about 80 % of the measured capacity, or roughly 250 rps per worker.

**A3.3 Cost per row** (concurrency 1).

| batch | requests/s | rows/s | p50 ms/request | **ms/row** |
|---|---|---|---|---|
| 1 | 243.5 | 244 | 3.9 | **4.107** |
| 100 | 201.0 | 20 100 | 4.8 | **0.050** |

Batching brings the cost down to about **82× cheaper per row**. A request with 100 rows takes only 0.9 ms more than a request with 1 row. This suggests that most of the 3.9 ms is fixed per-request overhead, including HTTP, JSON, middleware, pydantic, DataFrame construction and sklearn's input checks. The vectorised Ridge calculations take about 0.009 ms per row.

**A3.4 Change: `uvicorn --workers 2`.** With one worker, the Python process is CPU-bound, and the GIL limits it to one core at a time. Running a second process lets the server use another core.

With this change, capacity under the SLO increased from **314 to 608 rps (1.94×)**. N = 16 also meets the SLO now (p95 47.9 ms).

- Latency at N = 1 stayed the same. More workers allow requests to run in parallel, but do not make an individual request faster.
- The improvement is a little less than 2×. The load generator itself is a single GIL-bound Python process running on the same machine, and the 155H has a mix of performance and efficiency cores.

**A3.5** The mean does not tell the whole story. A small number of slow requests may barely affect it, even though users are likely to notice those requests. With fan-out, the chance of encountering a slow request also increases. This is why SLOs are usually expressed as percentiles: they describe the experience of almost all users. In this test at N = 16, p50 was 52 ms while p99 was 109 ms.

## Part B — MLflow (SQLite store, `sqlite:///mlflow.db`)

**B1. Registration.** In `load_context`, `EtaPyfunc` loads the joblib bundle that was logged as an artifact. It returns `eta_minutes` (1 decimal) and `model_version`. Each version is logged with the following:

- a signature inferred from real input and output (7 typed inputs; `eta_minutes` as double, `model_version` as string)
- an input example (3 rows)
- pinned `pip_requirements` (exact mlflow, scikit-learn, pandas, numpy and joblib versions)
- `code_paths`

| version | alias | bundle | run_id |
|---|---|---|---|
| 1 | prod | v1 (Ridge) | 0d02dd7ce689481f8f899023769914d1 |
| 2 | candidate | v2 (GBR) | 02f0673c7939404297d49cd35d2d1180 |

**B2. Gate.** `decide()` is a pure function. It promotes a candidate only when all three conditions are met:

- the relative MAE gain is at least `min_rel_gain`
- the candidate's p95 is at most `max_p95_ms`
- neither the rush-hour MAE nor the rain MAE is more than `max_slice_regression` **relative** worse than prod's

A value exactly on a threshold is accepted (using a 1e-9 tolerance). `promotion_gate()` loads both aliases, tests them on `make_data(2000, seed=99)`, measures p95 across 200 single-row calls after a warm-up, and then calls `decide()`. `test_gate.py` contains 16 cases. These include values just below and above the thresholds (2.9 % / 3.0 % / 3.1 %; 9.99 / 10.0 / 10.01 ms; slices +4.9 % / +5.1 %), as well as a case where a large overall improvement is still rejected because of a rush-hour regression. All **16 passed**.

| metric (fresh, n = 2000) | prod v1 | candidate v2 | criterion (defaults) | criterion (`min_rel_gain=0.60`) |
|---|---|---|---|---|
| MAE (min) | 11.955 | 6.105 (−48.9 %) | ✔ ≥ 3 % | ✘ < 60 % |
| MAE rush hours | 19.680 | 8.580 (−56.4 %) | ✔ | ✔ |
| MAE rain = 1 | 11.623 | 6.285 (−45.9 %) | ✔ | ✔ |
| single-row p95 (ms) | 2.49 | 2.33 | ✔ ≤ 10 | ✔ (2.48) |
| **promote** | | | **True** | **False** |

**B3. Shadow.** I ran prod on port 5101 and the candidate on port 5102 (`mlflow models serve --env-manager local`). After a warm-up, both servers received the **same 200 single-row requests**. I alternated which server was called first.

| (i) mean \|diff\| | (ii) \|diff\| > 10 min | (iii) p95 prod / cand | MAE vs truth prod / cand |
|---|---|---|---|
| **9.48 min** | **35.0 %** (70/200) | **9.8 / 9.5 ms** | 11.42 / 6.11 min |

**Decision.** I would promote v2 using a canary rollout. The two models often give different predictions, but v2 is much closer to the actual values for the same requests. The biggest differences occur for rush-hour, high-traffic deliveries, where v1 underestimates the ETA (for example, truth 277, v1 209.8, v2 261.5). Their latency is identical. Since about a third of the ETAs will change noticeably, I would roll out v2 gradually (Part C) and use the abort criteria in Part D as safeguards.

**Why moving an alias doesn't change a running server.** The server resolves `models:/eta-model@prod` when it starts, downloads the artifacts and loads the model into memory. The alias is just a pointer in the registry; changing it does not notify the running server. The server therefore keeps using the model it already loaded until it is restarted.

There are two ways to load a new version without dropping requests:

1. **Rolling or blue-green replacement.** Start new instances so that they resolve the alias during startup. Once their readiness check (`/ping`) passes, shift traffic at the load balancer and let the old instances finish their requests before shutting them down.
2. **In-process hot reload.** A background thread can poll `get_model_version_by_alias`, load the new model alongside the old one, and then atomically swap the reference. Requests already in progress can finish using the old model. Ray Serve's `user_config`/`reconfigure` provides a similar mechanism.

## Part C — Ray Serve sticky canary

**C1.**

- **`EtaModel`** loads the bundle once for each replica. Prod runs with `num_replicas=2`. For the candidate, `autoscaling_config` is set to min 1, max 3, `target_ongoing_requests` 2, an upscale delay of 5 s and a downscale delay of 60 s.
- **The FastAPI `Router` ingress** adds `arm` to the model's output.
- **Arm choice.** A customer is assigned to v2 when `sha256(customer_id)[:8] / 2^64 < weight`. The assignment is sticky, so increasing the weight only moves additional customers to v2.
- **`X-Beta: 1`** forces v2.
- **The weight** is stored in the Router's `user_config`, which means it can be changed without restarting the model replicas.
- **CPU.** Each replica reserves 0.25 CPU. The peak usage is 1 + 2 + 3 replicas = 1.5 CPU, so it fits within the available 2 CPUs.
- **`build(weight, extra_work_ms)`** returns the application.

**C2.** `verify_ray.py` runs on `ray.init(num_cpus=2)` with 1000 ids and weight 0.2.

| check | evidence | result |
|---|---|---|
| fits on 2 CPUs | 1.00 CPU reserved at start; worst case 1.50 | PASS |
| (a) share | **208/1000 = 0.208** (allowed 0.16–0.24); the arm always matches `model_version` | PASS |
| (b) stickiness | 200 customers called again → **0 changed arm** | PASS |
| (c) redeploy | `serve.delete` + `serve.run` gives all-new replica ids → **0/200 changed** | PASS |
| (d) 0.2 → 0.5 | 208 → 520 on v2: **312 moved prod → cand, 0 moved cand → prod** | PASS |
| (e) header | **50/50** prod-bucket customers sent with `X-Beta: 1` were served by v2 | PASS |

**Autoscaling run** (`partC/autoscale_demo.py`, output in `partC/autoscale_output.txt`). I ran the app with `build(weight=1.0, extra_work_ms=30)` while 12 clients sent a 25 s burst. The candidate increased from **1 to 2 replicas** (STARTING at t ≈ 16 s, RUNNING at 22 s), and then to **3** at t ≈ 30 s. It went back to **1** at t ≈ 92 s, about 65 s after the burst ended. This is consistent with `downscale_delay_s = 60`. The third replica only started after the burst had finished. Scaling does not happen immediately when load increases because of metric averaging and the upscale delay. This is why keeping `min_replicas = 1` and some headroom is useful for short spikes.

**C3.**

1. **Why not `hash()`.** Python's `hash()` for strings is salted per process (`PYTHONHASHSEED`). As a result, the same customer could end up in a different bucket on another replica, after a restart or on another machine. That would break stickiness and change the intended share without being obvious. SHA-256 gives the same result everywhere and is close to uniform.
2. **Why stickiness matters.**
   - *Product:* customers rely on the ETA they are shown. If it changed by 10+ minutes every time they refreshed (which could happen for about 35 % of requests, B3), the service would appear unreliable.
   - *Experiment:* customers need to be the randomisation unit. This keeps the two arms as independent groups and makes it possible to attribute customer-level outcomes (complaints, re-orders and per-customer error) to one model without contamination.
3. **Autoscaling parameters.**
   - `target_ongoing_requests = 2`: requests take a few ms, so having two in progress per replica keeps queueing well below the 80 ms SLO.
   - Upscale delay 5 s: gives the system time to distinguish sustained bursts from sub-second spikes.
   - Downscale delay 60 s: helps avoid flapping and repeatedly loading the model after cold starts.
   - `max_replicas = 3`: keeps the canary no larger than prod and keeps the whole app within 2 CPUs.
   - `min_replicas = 1`: means there is always one candidate replica ready to handle requests.

## Part D — Release gate

**D1.1** `smoke_eta.py --url … --expect-version … [--max-p95-ms 80] [--format rest|mlflow|ray] [--beta]` runs 9 checks:

1. health
2. contract (one finite ETA in (0, 1500] minutes)
3. version
4. batch equals the matching single calls
5. **sanity:** a longer distance never gives a shorter ETA (4 base deliveries)
6. **sanity:** heavier traffic never gives a shorter ETA
7. **sanity:** more stops never give a shorter ETA
8. **invalid input → 422**
9. p95 over 50 requests ≤ the limit

The script exits with 0 when all checks pass and 1 otherwise. If the server cannot be reached, that is reported as a failure rather than causing the script to crash. The full output is in `partD/smoke_output.txt`.

| target | expect | result | p95 ms | exit |
|---|---|---|---|---|
| Part A, v1 | v1 | 9/9 → allowed | 4.3 | 0 |
| Part A, v1 (wrong artifact) | v2 | 8/9, version FAIL → **blocked** | 3.8 | 1 |
| Part C router, `--beta` | v2 | 9/9 → allowed | 23.4 | 0 |
| Part C, `--max-p95-ms 1` | v2 | 8/9, latency FAIL → **blocked** | 22.4 | 1 |

**D1.2 Abort criteria for a 10 % canary of v2.** Each compares the v2 arm with the v1 arm over the same window. The action is to set the weight to 0 (a `user_config` update, no restart) and page the on-call engineer.

| # | metric (v2 arm) | abort if | window |
|---|---|---|---|
| 1 | HTTP 5xx rate | > 1 % absolute, or > 2× prod's rate | rolling 5 min, ≥ 200 requests |
| 2 | p95 latency | > 80 ms, or > 1.5× prod's p95 | 3 consecutive 1-min windows |
| 3 | live MAE on completed deliveries (overall and rush hour) | > 1.05× prod's MAE | rolling 2 h, ≥ 300 completed deliveries |
| 4 | late-delivery rate (arrival > ETA + 15 min) | > prod's rate + 3 percentage points | rolling 1 h, ≥ 300 completed deliveries |

Criteria 1–2 can react within minutes. Criteria 3–4 depend on ground-truth delivery data, so they take longer. The minimum sample sizes help prevent random variation from aborting the canary.

## Not tested

- The client and server were both run on one laptop. I did not test more than 2 workers.
- I did not run a live canary with real delivery outcomes, so abort criteria 3–4 remain a proposed design.
- Ray was run on a single node. I observed autoscaling only with the synthetic `extra_work_ms` load.
- I did not test the pinned environment (`--env-manager virtualenv`) or the B3 hot-reload option.
