"""Spend at most one existing probe on a timed-out, previously verified direction."""

from collections import deque


FULL_CHAIN = (1, 1, 1, 1)


def checks_in_budget(order, angles, budget, check, witness=None):
    pending = deque(enumerate(order, start=1))
    reused = False
    for attempt in range(1, budget+1):
        if not pending:
            return
        rank, index = pending.popleft()
        angle = angles[index]
        retry = reused and prior == (rank, index)
        outcome = check(*angle)
        labels = tuple(outcome["labels"])
        allow_retry = (witness is not None and tuple(angle) == tuple(witness) and not reused and attempt < budget and
                       labels == (1, 1, 1, 0) and outcome["details"].get("stow_after_release") == "motion planning code -6")
        yield dict(angle=angle, rank=rank, planning_attempt=attempt, repeat=retry, reserve_retry=allow_retry, **outcome)
        if labels == FULL_CHAIN:
            return
        if allow_retry:
            prior = (rank, index)
            pending.appendleft(prior)
            reused = True
