from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import Config
from src.utils.io_utils import write_json
from src.utils.logging_utils import get_logger
from .providers.seatgeek import fetch_events_seatgeek
from .providers.ticketmaster import fetch_events_ticketmaster


logger = get_logger(__name__)


def fetch_events(
    provider: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    event_type: Optional[str] = None,
    classification: Optional[str] = None,
    size: Optional[int] = None,
    max_pages: Optional[int] = None,
    extra_params: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Fetch events from the configured provider.
    - provider: 'seatgeek' or 'ticketmaster'
    - start_date, end_date: ISO dates; interpretation is provider-specific
    - event_type: e.g., 'concert' for SeatGeek
    - classification: e.g., 'Music' for Ticketmaster
    """
    cfg = Config.load()
    size = size or cfg.default_page_size
    max_pages = max_pages or cfg.default_max_pages
    extra_params = extra_params or {}

    provider = (provider or cfg.api_provider).lower()
    logger.info(f"Fetching events | provider={provider} size={size} max_pages={max_pages}")

    if provider == "seatgeek":
        return fetch_events_seatgeek(
            client_id=cfg.seatgeek_client_id,
            client_secret=cfg.seatgeek_client_secret,
            start_date=start_date,
            end_date=end_date,
            event_type=event_type or "concert",
            per_page=size,
            max_pages=max_pages,
            extra_params=extra_params,
        )
    elif provider == "ticketmaster":
        return fetch_events_ticketmaster(
            api_key=cfg.ticketmaster_api_key,
            start_date=start_date,
            end_date=end_date,
            classification=classification or "Music",
            size=size,
            max_pages=max_pages,
            extra_params=extra_params,
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")


def fetch_and_save(
    out_path: str | Path,
    provider: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    event_type: Optional[str] = None,
    classification: Optional[str] = None,
    size: Optional[int] = None,
    max_pages: Optional[int] = None,
    extra_params: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    events = fetch_events(
        provider=provider or Config.load().api_provider,
        start_date=start_date,
        end_date=end_date,
        event_type=event_type,
        classification=classification,
        size=size,
        max_pages=max_pages,
        extra_params=extra_params,
    )
    write_json(events, out_path)
    logger.info(f"Wrote {len(events)} events -> {out_path}")
    return events

