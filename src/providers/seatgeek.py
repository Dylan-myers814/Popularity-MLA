from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional

import requests


SEATGEEK_BASE_URL = "https://api.seatgeek.com/2"


class SeatGeekClient:
	def __init__(self, client_id: str, client_secret: Optional[str] = None, request_timeout_s: int = 20):
		if not client_id:
			raise ValueError("SEATGEEK_CLIENT_ID is required for SeatGeek provider.")
		self.client_id = client_id
		self.client_secret = client_secret
		self.timeout = request_timeout_s

	def _auth_params(self) -> Dict[str, str]:
		params = {"client_id": self.client_id}
		# client_secret is optional for basic access; include if provided
		if self.client_secret:
			params["client_secret"] = self.client_secret
		return params

	def _get(self, path: str, params: Optional[Dict[str, str]] = None) -> Dict:
		params = params or {}
		params.update(self._auth_params())
		resp = requests.get(f"{SEATGEEK_BASE_URL}{path}", params=params, timeout=self.timeout)
		resp.raise_for_status()
		return resp.json()

	def find_venues(self, query: str, per_page: int = 10) -> List[Dict]:
		data = self._get("/venues", {"q": query, "per_page": str(per_page)})
		return data.get("venues", [])

	def fetch_events_for_venue(
		self,
		venue_id: int,
		start_date: str,
		end_date: str,
		per_page: int = 100,
		max_pages: int = 10,
		event_type: str = "concert",
		sleep_between_pages_s: float = 0.2,
	) -> List[Dict]:
		"""Fetch events for a single venue within a date window."""
		events: List[Dict] = []
		page = 1
		while page <= max_pages:
			params = {
				"venue.id": str(venue_id),
				"datetime_utc.gte": start_date,
				"datetime_utc.lte": end_date,
				"type": event_type,
				"per_page": str(per_page),
				"page": str(page),
				"sort": "datetime_utc.asc",
			}
			data = self._get("/events", params)
			batch = data.get("events", [])
			if not batch:
				break
			events.extend(batch)
			meta = data.get("meta", {}) or {}
			total = meta.get("total")
			per = meta.get("per_page", per_page)
			# Stop if we've fetched all pages
			if total is not None and len(events) >= int(total):
				break
			page += 1
			time.sleep(sleep_between_pages_s)
		return events

	@staticmethod
	def utcnow_iso() -> str:
		return datetime.now(timezone.utc).isoformat()

