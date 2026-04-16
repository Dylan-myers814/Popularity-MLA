from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import requests

from src.config import Config
from src.utils.logging_utils import get_logger


logger = get_logger(__name__)

SEATGEEK_API_BASE = "https://api.seatgeek.com/2"


def fetch_events_seatgeek(
    client_id: Optional[str],
    client_secret: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    event_type: str = "concert",
    per_page: int = 200,
    max_pages: int = 5,
    extra_params: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Fetch SeatGeek events. Uses `popularity` as a natural target when present.
    Docs: https://platform.seatgeek.com/#events
    """
    if not client_id:
        raise ValueError("SEATGEEK_CLIENT_ID is required for SeatGeek provider.")

    cfg = Config.load()
    params: Dict[str, Any] = {
        "type": event_type,
        "per_page": per_page,
        "sort": "datetime_local.asc",
        "client_id": client_id,
    }
    if client_secret:
        params["client_secret"] = client_secret
    if start_date:
        params["datetime_utc.gte"] = start_date
    if end_date:
        params["datetime_utc.lte"] = end_date
    if extra_params:
        params.update(extra_params)

    events: List[Dict[str, Any]] = []
    for page in range(1, max_pages + 1):
        params["page"] = page
        url = f"{SEATGEEK_API_BASE}/events"
        logger.info(f"SeatGeek request page {page}/{max_pages}")
        resp = requests.get(url, params=params, timeout=cfg.request_timeout_seconds)
        resp.raise_for_status()
        data = resp.json()
        batch = data.get("events", [])
        events.extend(batch)
        meta = data.get("meta", {})
        total_pages = meta.get("total_pages") or meta.get("total")  # falls back if not present
        if not batch or (isinstance(total_pages, int) and page >= total_pages):
            break
        time.sleep(0.2)  # polite pacing

    logger.info(f"SeatGeek fetched events: {len(events)}")
    return events

