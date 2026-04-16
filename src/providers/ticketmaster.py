from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import requests

TM_BASE_URL = "https://app.ticketmaster.com/discovery/v2"


class TicketmasterClient:
	def __init__(self, api_key: str, request_timeout_s: int = 20):
		if not api_key:
			raise ValueError("TICKETMASTER_API_KEY is required for Ticketmaster provider.")
		self.api_key = api_key
		self.timeout = request_timeout_s

	def _auth_params(self) -> Dict[str, str]:
		return {"apikey": self.api_key}

	def _get(self, path: str, params: Optional[Dict[str, str]] = None) -> Dict:
		params = params or {}
		params.update(self._auth_params())
		resp = requests.get(f"{TM_BASE_URL}{path}", params=params, timeout=self.timeout)
		resp.raise_for_status()
		return resp.json()

	def find_venues(
		self,
		query: str,
		country_code: Optional[str] = None,
		size: int = 20,
		max_pages: int = 5,
		sleep_between_pages_s: float = 0.2,
	) -> List[Dict]:
		venues: List[Dict] = []
		page = 0
		while page < max_pages:
			params: Dict[str, str] = {
				"keyword": query,
				"size": str(size),
				"page": str(page),
			}
			if country_code:
				params["countryCode"] = country_code
			data = self._get("/venues.json", params)
			_emb = data.get("_embedded", {}) or {}
			batch = _emb.get("venues", []) or []
			if not batch:
				break
			venues.extend(batch)
			page_obj = data.get("page", {}) or {}
			total_pages = int(page_obj.get("totalPages", 0))
			page += 1
			if page >= total_pages:
				break
			time.sleep(sleep_between_pages_s)
		return venues

	def fetch_events_for_venue(
		self,
		venue_id: str,
		start_datetime_iso: Optional[str] = None,
		end_datetime_iso: Optional[str] = None,
		size: int = 200,
		max_pages: int = 10,
		classification_name: Optional[str] = "music",
		source: Optional[str] = None,
		sleep_between_pages_s: float = 0.2,
	) -> List[Dict]:
		events: List[Dict] = []
		page = 0
		while page < max_pages:
			params: Dict[str, str] = {
				"venueId": venue_id,
				"size": str(size),
				"page": str(page),
				"sort": "date,asc",
			}
			if start_datetime_iso:
				params["startDateTime"] = start_datetime_iso
			if end_datetime_iso:
				params["endDateTime"] = end_datetime_iso
			if classification_name:
				params["classificationName"] = classification_name
			if source:
				params["source"] = source
			data = self._get("/events.json", params)
			_emb = data.get("_embedded", {}) or {}
			batch = _emb.get("events", []) or []
			if not batch:
				break
			events.extend(batch)
			page_obj = data.get("page", {}) or {}
			total_pages = int(page_obj.get("totalPages", 0))
			page += 1
			if page >= total_pages:
				break
			# Deep paging limit (size*page < 1000)
			if size * page >= 1000:
				break
			time.sleep(sleep_between_pages_s)
		return events

	def count_events_for_attraction_in_window(
		self,
		attraction_id: str,
		start_datetime_iso: str,
		end_datetime_iso: str,
		size: int = 200,
		max_pages: int = 5,
		sleep_between_pages_s: float = 0.2,
	) -> int:
		total = 0
		page = 0
		while page < max_pages:
			params: Dict[str, str] = {
				"attractionId": attraction_id,
				"startDateTime": start_datetime_iso,
				"endDateTime": end_datetime_iso,
				"size": str(size),
				"page": str(page),
			}
			data = self._get("/events.json", params)
			_emb = data.get("_embedded", {}) or {}
			batch = _emb.get("events", []) or []
			total += len(batch)
			page_obj = data.get("page", {}) or {}
			total_pages = int(page_obj.get("totalPages", 0))
			page += 1
			if page >= total_pages:
				break
			if size * page >= 1000:
				break
			time.sleep(sleep_between_pages_s)
		return total

	@staticmethod
	def utcnow_iso() -> str:
		return datetime.now(timezone.utc).isoformat()

