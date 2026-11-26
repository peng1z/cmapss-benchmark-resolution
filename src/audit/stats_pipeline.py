#!/usr/bin/env python3
"""stats_pipeline.py: run derive_records then ranking_stats in one container process."""
import sys, runpy
for script, argv in (("derive_records.py", ["--records","/out/records.jsonl","--out","/out"]),
                     ("ranking_stats.py", ["--records","/out/records.jsonl","--out","/out"])):
    print("=== running", script, flush=True); sys.argv=[script]+argv; runpy.run_path(f"/code/{script}", run_name="__main__")
print("=== stats pipeline done", flush=True)
