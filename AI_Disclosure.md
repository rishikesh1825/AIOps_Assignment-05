**AI Disclosure — Module 4, Assignment 5**  
**Student:** Rishikesh Vadlakonda (DA24B050)  
**How AI was used**  
AI was used to get a better understanding of what was required for the assignment and for debugging purposes.  
**Errors on my machine:**  
  
|  |  |  |  |  
| - | - | - | - |  
| **#** |  **Step** |  **Error** |  **Cause and fix** |  
| 1 |  A3 |  A uvicorn server from an earlier step was still running on port 8000 |  It used the old settings and blocked the port. I stopped it (Ctrl+C or `pkill`) before starting the measured server. |  
| 2 |  A3 |  `FileNotFoundError: data/eta_sample.csv` in `load_test.py` |  I had skipped the setup command that creates the 200-row sample. I generated it and re-ran. |  
| 3 |  A3 |  `FileNotFoundError: partA/loadtest_results.json` in `analyze_loadtest.py` |  The analysis ran before any load test had saved its results, because the earlier run failed on error 2. I ran the load tests in order, then the analysis. |  
| 4 |  D1 |  Smoke test against Ray: 0/9 checks, `Connection refused` on port 8000 |  The Ray app was not up yet when the test ran. I waited for the "running" line, checked `/healthz`, re-ran (9/9 passed), and regenerated `smoke_output.txt` without the failed runs. |  
| 5 |  B, C |  Warnings: MLflow `UserWarning` (type hints in `predict`) and Ray `graceful_shutdown failed … killed by ray.kill` |  Claude confirmed both are harmless: the first is a style hint, and the second is printed during Ray's shutdown after all checks have passed. No change was needed. |  
  
   
**Integrity of results**  
Every number, table and decision in `REPORT.md` comes from commands I ran myself; the matching screenshots and output files are in the repo. Anything I did not run is listed under "Not tested" in the report.  
