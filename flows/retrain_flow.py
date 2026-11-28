"""Prefect flow: check drift -> retrain -> promotion gate.

Run once:        python flows/retrain_flow.py --once [--force]
Serve on cron:   python flows/retrain_flow.py   (weekly, Monday 03:00 UTC)
"""

from __future__ import annotations

import sys

from prefect import flow, get_run_logger, task

from churn.models import evaluate, train
from churn.monitoring import drift


@task
def check_drift() -> dict:
    return drift.main()


@task
def retrain() -> dict:
    return train.main()


@task
def gate() -> dict:
    return evaluate.main()


@flow(name="churn-retrain")
def retrain_flow(force: bool = False) -> dict:
    logger = get_run_logger()
    drift_result = check_drift()
    if not (force or drift_result.get("drift_detected")):
        logger.info("No significant drift - nothing to do. %s", drift_result)
        return {"retrained": False, "drift": drift_result}

    logger.info("Retraining (force=%s, drift=%s)", force, drift_result)
    retrain()
    outcome = gate()
    logger.info("Promotion outcome: %s", outcome)
    return {"retrained": True, "drift": drift_result, "evaluation": outcome}


if __name__ == "__main__":
    if "--once" in sys.argv:
        retrain_flow(force="--force" in sys.argv)
    else:
        retrain_flow.serve(name="weekly-drift-check", cron="0 3 * * 1")
