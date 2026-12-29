"""Start the normal vLLM server with the step timer switched on.

The import is at the top level on purpose: vLLM runs its engine in a second process, which re-runs
this file's top level, so the timer is installed there too.
"""

import sys

import step_timer  # noqa: F401

if __name__ == "__main__":
    from vllm.entrypoints.cli.main import main

    sys.argv[0] = "vllm"
    main()
