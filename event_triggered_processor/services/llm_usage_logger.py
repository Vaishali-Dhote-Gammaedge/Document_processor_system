"""
LLM Usage Logger

Saves token usage from each LLM call to DynamoDB so LLM cost can be
calculated later. Writing a log must never break an LLM call, so all
errors are caught and the function just returns False.
"""

import os
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, Optional, Union

import boto3
from botocore.exceptions import ClientError
from aws_lambda_powertools import Logger

logger = Logger(service="event-processor-v3-langgraph", child=True)

dynamodb = boto3.resource("dynamodb")

# Config from environment
LLM_USAGE_TABLE = os.environ.get("LLM_USAGE_TABLE")
LLM_USAGE_EXPIRY_DAYS = int(os.environ.get("LLM_USAGE_EXPIRY_DAYS", "90"))

# None if table not configured -> writes become no-ops
llm_usage_table = dynamodb.Table(LLM_USAGE_TABLE) if LLM_USAGE_TABLE else None


def write_llm_usage(
    response: Optional[Dict[str, Any]] = None,
    *,
    job_id: Optional[str] = None,
    llm_app_id: Optional[str] = None,
    provider: str = "azure",
    purpose: Optional[str] = None,
    status: str = "SUCCESS",
    duration_ms: Optional[Union[int, float]] = None,
) -> bool:
    """
    Write one LLM usage row to DynamoDB. Returns True on success, False otherwise.

    response: dict from chat_completion (None on a failed call).
    duration_ms: wall-clock time in milliseconds for the LLM API call.
    """
    if not llm_usage_table:
        logger.warning("LLM usage table not configured (LLM_USAGE_TABLE unset)")
        return False

    try:
        now = datetime.utcnow()
        # epoch time when DynamoDB auto-deletes the row (TTL attribute)
        expires_at = int((now + timedelta(days=LLM_USAGE_EXPIRY_DAYS)).timestamp())

        # Token counts from the response (default 0 if missing)
        usage = (response or {}).get("usage") or {}

        item: Dict[str, Any] = {
            "usage_id": str(uuid.uuid4()),          # primary key
            "timestamp": now.isoformat() + "Z",     # date & time
            "model_name": (response or {}).get("model") or "UNKNOWN",
            "llm_provider": provider,               # azure / bedrock
            "prompt_tokens": usage.get("prompt_tokens", 0),       # tokens sent
            "completion_tokens": usage.get("completion_tokens", 0),  # tokens received
            "total_tokens": usage.get("total_tokens", 0),
            "status": status,                       # SUCCESS / FAILED
            "expires_at": expires_at,
            "job_id": job_id or "UNKNOWN",          # always present
            "llm_app_id": llm_app_id or "UNKNOWN",  # app id used by the LLM credential
            "llm_purpose": purpose or "UNKNOWN",    # which flow made the call
        }
        if duration_ms is not None:
            item["duration_ms"] = int(duration_ms)  # LLM turnaround time in ms

        llm_usage_table.put_item(Item=item)

        logger.info("LLM usage logged", extra={
            "usage_id": item["usage_id"],
            "job_id": item["job_id"],
            "llm_app_id": item["llm_app_id"],
            "model": item["model_name"],
            "total_tokens": item["total_tokens"],
            "duration_ms": item.get("duration_ms"),
        })
        return True

    except ClientError:
        logger.exception("DynamoDB error writing LLM usage log")
        return False
    except Exception:
        logger.exception("Unexpected error writing LLM usage log")
        return False
