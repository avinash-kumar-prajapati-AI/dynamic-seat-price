"""
Shared Azure ML workspace configuration.

Single source of truth for the identifiers every Azure-facing module
(train.py, synthetic_gen.py, score.py) needs to reach the same workspace,
so the resource group/workspace name/region are defined once instead of
being copy-pasted with the risk of drifting out of sync.

SUBSCRIPTION_ID and TENANT_ID are read from .env (not committed - see
.gitignore) rather than hardcoded, since they are account-specific.

Resources already provisioned (2026-07-08):
  resource group : rg-seat-price-adjuster
  workspace      : ml-seat-price-adjuster
  region         : southeastasia (the only regions this subscription's
                    Azure Policy allows are koreacentral, austriaeast,
                    eastasia, southeastasia, uaenorth)
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

SUBSCRIPTION_ID = os.environ["SUBSCRIPTION_ID"]
TENANT_ID = os.environ["TENANT_ID"]

RESOURCE_GROUP = "rg-seat-price-adjuster"
WORKSPACE_NAME = "ml-seat-price-adjuster"
REGION = "southeastasia"


def get_azureml_mlflow_tracking_uri() -> str:
    return (
        f"azureml://{REGION}.api.azureml.ms/mlflow/v1.0"
        f"/subscriptions/{SUBSCRIPTION_ID}"
        f"/resourceGroups/{RESOURCE_GROUP}"
        f"/providers/Microsoft.MachineLearningServices"
        f"/workspaces/{WORKSPACE_NAME}"
    )
