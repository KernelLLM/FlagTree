"""Overlap native materializations while keeping receipt consumption ordered."""
from collections import deque
from itertools import islice


MAX_BATCH_PLANS = 4


class VerificationQueue:
    """At most one window of independent requests per compiler snapshot.

    Start work eagerly so that planning the next snapshot and validating this
    one can overlap. Only the coordinator consumes receipts and resolves
    aliases. The worker owner cancels and joins these futures on early exit.
    """

    def __init__(self, variants, jobs, submit):
        if type(jobs) is not int or jobs < 1:
            raise ValueError('Verification requires at least one worker')
        self._variants = iter(variants.items())
        self._submit = submit
        self._active = deque()
        # Concurrent snapshots already fill the pool. Packing small snapshots
        # avoids reconstructing their entire MLIR context on every worker.
        # Balance the final split without exceeding four plans per task.
        chunks = (len(variants) + MAX_BATCH_PLANS - 1) // MAX_BATCH_PLANS
        self._width, self._extra = divmod(len(variants), max(1, chunks))
        for _ in range(min(jobs, chunks)):
            self._fill()

    def _fill(self):
        width = self._width
        if self._extra:
            width += 1
            self._extra -= 1
        batch = dict(islice(self._variants, width))
        if batch:
            self._active.append((batch, self._submit(batch)))

    def __iter__(self):
        while self._active:
            batch, future = self._active.popleft()
            result = future.result()
            self._fill()
            yield batch, result
