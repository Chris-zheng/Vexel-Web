"""Training jobs through the gateway: the desktop (or an administrator) sends a job, the gateway
checks it and starts it on a rented GPU. Until step D of the 0.8 plan the GPU backends are
simulated: a job that passes every check is recorded as a **dry run** with what would have been
submitted, and nothing is sent or billed.

Checks, in order: a known token (401); the organisation may train (``allow_training``, 403);
the job is well formed (``vexel.train.job``, 422); the organisation's own images only with its
consent (``allow_customer_data``, 403); a GPU backend, not ``local`` (422: local jobs run on the
desktop); the job's worst case within its own limits (422); this month's training spend plus
the job's worst case within the organisation's training budget (429).
"""

from __future__ import annotations

from typing import Any

from vexel.gateway.service import Outcome
from vexel.gateway.store import Store


def submit(store: Store, token: str, body: dict[str, Any]) -> Outcome:
    from vexel.train.backends import LimitExceeded, plan, price
    from vexel.train.job import JobError, parse

    user = store.user_for(token)
    if user is None:
        return Outcome(401, {"error": "unknown or revoked token"})
    org = user.org
    if not org.allow_training:
        return Outcome(403, {"refused": "training", "message": "本组织没有开通训练 / training is not enabled for this organisation"})
    try:
        job = parse(body.get("job") if isinstance(body.get("job"), (dict, str)) else {})
    except JobError as e:
        return Outcome(422, {"refused": "job", "message": str(e)})
    if body.get("backend"):
        job.backend = str(body["backend"])
    if job.customer_data and not org.allow_customer_data:
        return Outcome(403, {"refused": "customer_data", "message": "本组织没有同意用自己的图片训练 / this organisation has not agreed to train on its own images"})
    if job.backend == "local":
        return Outcome(422, {"refused": "job", "message": "local jobs run on the desktop (`vexel train run`), not through the gateway"})
    try:
        sub = plan(job)
    except (LimitExceeded, ValueError) as e:
        return Outcome(422, {"refused": "limits", "message": str(e)})
    worst = round(price(job.backend) * job.limits["max_minutes"] / 60, 2)
    spent = store.org_month_train_cost(org)
    if spent + worst > org.train_budget_usd:
        return Outcome(429, {"refused": "budget", "message": f"本月训练预算不够：已用 ${spent:.2f}，这个任务最多 ${worst:.2f}，预算 ${org.train_budget_usd:.2f} / "
                                                             "this month's training budget is not enough"})  # fmt: skip
    tid = store.add_train_job(user=user, job_id=job.id, backend=job.backend, status="dry_run", job=job.to_dict(), submission=sub.to_dict(),
                              est_cost_usd=sub.est_cost_usd)  # fmt: skip
    return Outcome(200, {"id": tid, "status": "dry_run", "submission": sub.to_dict()})


def status(store: Store, token: str, tid: str) -> Outcome:
    user = store.user_for(token)
    if user is None:
        return Outcome(401, {"error": "unknown or revoked token"})
    row = store.train_job(tid, user.org)
    if row is None:
        return Outcome(404, {"error": "no such training job"})
    return Outcome(200, {k: row[k] for k in ("id", "job_id", "backend", "status", "est_cost_usd", "cost_usd", "submission")})


__all__ = ["status", "submit"]
