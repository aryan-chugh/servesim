"""Pack the benchmark into one private Kaggle script.

    python bench/build_kernel.py KAGGLE_USERNAME OUTPUT_FOLDER [--smoke]
    kaggle kernels push -p OUTPUT_FOLDER --accelerator NvidiaTeslaT4

--holdout builds the run that checks a frozen model on new traffic (run predict.py first).
--smoke builds a few-minute version that only checks everything works.
"""

import json
import pathlib
import sys

here = pathlib.Path(__file__).parent
user, out = sys.argv[1], pathlib.Path(sys.argv[2])
smoke = "--smoke" in sys.argv

names = ("step_timer.py", "serve.py", "load.py", "plan.py")
files = {name: (here / name).read_text() for name in names}
load_args = ["--seconds", "15", "--probe", "32", "--runs", "2"] if smoke else []
holdout = "--holdout" in sys.argv
if holdout:
    load_args = ["--holdout"]
script = (here / "kernel_main.py").read_text()
script = script.replace("FILES = {}", f"FILES = {files!r}", 1)
script = script.replace("LOAD_ARGS = []", f"LOAD_ARGS = {load_args!r}", 1)

slug = "servesim-vllm-smoke" if smoke else "servesim-vllm-holdout" if holdout else "servesim-vllm-bench"
out.mkdir(parents=True, exist_ok=True)
(out / "kernel.py").write_text(script)
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{user}/{slug}", "title": slug, "code_file": "kernel.py", "language": "python",
    "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
    "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
}, indent=1))
print(f"built {out / 'kernel.py'} ({slug})")
