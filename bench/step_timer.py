"""Time every step of the real vLLM engine.

A "step" is one round of work: the scheduler picks some requests, the GPU runs them, the results come
back. We wrap the two scheduler methods at the start and end of that round and write one line per
step: when it ran, how many prompt tokens it read, and how many requests wrote a token.
"""

import json
import os
import time

from vllm.v1.core.sched.scheduler import Scheduler

_schedule = Scheduler.schedule
_update = Scheduler.update_from_output
_log = None


def schedule(self, *args, **kwargs):
    start = time.monotonic()
    output = _schedule(self, *args, **kwargs)
    counts = list(output.num_scheduled_tokens.values())
    # A request that is generating gets exactly 1 token; one reading its prompt gets a piece of it.
    self._step = (start, sum(n for n in counts if n > 1), sum(1 for n in counts if n == 1))
    return output


def update_from_output(self, *args, **kwargs):
    global _log
    result = _update(self, *args, **kwargs)
    step = getattr(self, "_step", None)
    if step and step[1] + step[2]:
        if _log is None:
            _log = open(os.environ["STEP_LOG"], "a", buffering=1)
        _log.write(json.dumps([step[0], time.monotonic(), step[1], step[2]]) + "\n")
        self._step = None
    return result


Scheduler.schedule = schedule
Scheduler.update_from_output = update_from_output
