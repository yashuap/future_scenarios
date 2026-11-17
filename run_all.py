import runpy
import sys

for script in ["check_data_integrity.py", "check_study1.py", "check_study2_alignment.py", "check_study2_implied_futures.py"]:
    sys.argv = [script] + sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
