"""Runs on Kaggle: install vLLM, start the server, send the traffic, save the measurements.

build_kernel.py puts the other files of this folder into FILES and writes the script to upload.
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # small, open, fits easily on a 16 GB T4
FILES = {}
LOAD_ARGS = []
OUT = "/kaggle/working"
CODE = "/tmp/bench"
VENV = "/tmp/venv"


def sh(*command, check=True):
    print("$", " ".join(command), flush=True)
    return subprocess.run(command, check=check)


def main():
    os.makedirs(CODE, exist_ok=True)
    for name, text in FILES.items():
        with open(os.path.join(CODE, name), "w") as handle:
            handle.write(text)

    sh("nvidia-smi")
    print("system python", sys.version, flush=True)

    sh(sys.executable, "-m", "pip", "install", "-q", "uv")
    sh("uv", "venv", VENV, "--python", "3.12", "--seed")
    python = f"{VENV}/bin/python"
    # Plain install: the CUDA 13 build needs driver 580 or newer, which Kaggle's T4 machines have.
    sh("uv", "pip", "install", "-q", "--python", python, "vllm==0.36.0")
    sh(f"{VENV}/bin/vllm", "download-kernels", check=False)  # only newer releases need it
    sh("git", "clone", "-q", "--depth", "1", "https://github.com/aryan-chugh/servesim.git", "/tmp/servesim")

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH=f"/tmp/servesim:{CODE}",
               VLLM_LOGGING_LEVEL="INFO")
    serve_once(python, env, "", [], ["--out", f"{OUT}/runs.json", *LOAD_ARGS])
    with open(f"{OUT}/runs.json") as handle:
        maximum = json.load(handle)["maximum"]
    serve_once(python, env, "-priority", ["--scheduling-policy", "priority"],
               ["--out", f"{OUT}/runs-priority.json", "--policy", "short-prompt-first",
                "--maximum", str(maximum), *LOAD_ARGS])


def serve_once(python, env, suffix, server_args, load_args):
    """Start a server, send it the traffic, stop it."""
    env = dict(env, STEP_LOG=f"{OUT}/steps{suffix}.jsonl")
    log = open(f"{OUT}/server{suffix}.log", "w")
    server = subprocess.Popen(
        [python, f"{CODE}/serve.py", "serve", MODEL, "--host", "127.0.0.1", "--port", "8000",
         "--dtype", "float16", "--max-model-len", "10000", "--gpu-memory-utilization", "0.85",
         "--max-num-batched-tokens", "512", "--max-num-seqs", "128",
         "--no-enable-prefix-caching", "--no-async-scheduling", *server_args],
        env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(180):  # up to 15 minutes: the model is downloaded on first start
            if server.poll() is not None:
                raise RuntimeError("the server stopped while starting")
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
                break
            except OSError:
                time.sleep(5)
        else:
            raise RuntimeError("the server did not become ready")
        subprocess.run([python, f"{CODE}/load.py", "--model", MODEL, *load_args], check=True, env=env)
        sh("wc", "-l", f"{OUT}/steps{suffix}.jsonl")
    finally:
        server.terminate()
        try:
            server.wait(60)
        except subprocess.TimeoutExpired:
            server.kill()
        time.sleep(10)  # let the GPU memory be released
        with open(f"{OUT}/server{suffix}.log", errors="replace") as handle:
            print("".join(handle.readlines()[-60:]), flush=True)

if __name__ == "__main__":
    main()
