from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
from zoneinfo import ZoneInfo

from .config import Settings
from .providers.seatgeek import SeatGeekClient
from .providers.ticketmaster import TicketmasterClient


def _ensure_parent_dir(path: Path) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)


def _choose_best_venue_match(venues: List[Dict], desired_name: str) -> Optional[Dict]:
	if not venues:
		return None
	# Prefer exact name match (case-insensitive), fallback to first
	desired_lower = desired_name.strip().lower()
	for v in venues:
		if str(v.get("name", "")).strip().lower() == desired_lower:
			return v
	return venues[0]


def _events_to_dataframe_seatgeek(events: List[Dict], retrieval_time: datetime) -> pd.DataFrame:
	def safe_get(d: Dict, path: List[str], default=None):
		cur = d
		for key in path:
			if not isinstance(cur, dict) or key not in cur:
				return default
			cur = cur[key]
		return cur

	rows: List[Dict] = []
	for ev in events:
		# Dates
		dt_utc_str = ev.get("datetime_utc")
		try:
			dt_utc = pd.to_datetime(dt_utc_str, utc=True) if dt_utc_str else None
		except Exception:
			dt_utc = None
		# If local datetime is present, use it for weekend/month inference; else use UTC
		local_dt_str = ev.get("datetime_local")
		try:
			dt_local = pd.to_datetime(local_dt_str) if local_dt_str else None
		except Exception:
			dt_local = None
		ref_dt = dt_local or dt_utc

		days_until_event = None
		is_weekend = None
		month = None
		if ref_dt is not None:
			# Use retrieval time for horizon
			delta = (ref_dt.tz_localize("UTC") - retrieval_time) if ref_dt.tzinfo is None else (ref_dt - retrieval_time)
			days_until_event = float(delta.days)
			is_weekend = int(ref_dt.weekday() >= 5)
			month = int(ref_dt.month)

		# Target and auxiliary stats
		listing_count = safe_get(ev, ["stats", "listing_count"])
		average_price = safe_get(ev, ["stats", "average_price"])
		lowest_price = safe_get(ev, ["stats", "lowest_price"])
		highest_price = safe_get(ev, ["stats", "highest_price"])
		score = ev.get("score")

		venue_info = ev.get("venue") or {}
		venue_capacity = venue_info.get("capacity")
		venue_name = venue_info.get("name")
		venue_city = venue_info.get("city")
		venue_state = venue_info.get("state")

		rows.append(
			{
				# Target
				"listing_count": listing_count,
				# Features
				"days_until_event": days_until_event,
				"is_weekend": is_weekend,
				"month": month,
				"score": score,
				"venue_capacity": venue_capacity,
				"average_price": average_price,
				"lowest_price": lowest_price,
				"highest_price": highest_price,
				# Metadata (non-features)
				"event_id": ev.get("id"),
				"title": ev.get("title"),
				"datetime_utc": dt_utc_str,
				"venue_name": venue_name,
				"venue_city": venue_city,
				"venue_state": venue_state,
			}
		)

	df = pd.DataFrame(rows)
	# Drop rows with missing target
	df = df[pd.notnull(df["listing_count"])].reset_index(drop=True)
	return df


def _seatgeek_events_for_enrichment(
	client: SeatGeekClient,
	venue_name: str,
	start_date: str,
	end_date: str,
) -> pd.DataFrame:
	"""Fetch SeatGeek events and return a minimal DF for enrichment."""
	venues = client.find_venues(query=venue_name, per_page=10)
	best = _choose_best_venue_match(venues, venue_name)
	if not best:
		return pd.DataFrame()
	venue_id = int(best["id"])
	events = client.fetch_events_for_venue(
		venue_id=venue_id,
		start_date=start_date,
		end_date=end_date,
		per_page=100,
		max_pages=20,
		event_type="concert",
	)
	rows: List[Dict] = []
	for ev in events:
		dt_utc_str = ev.get("datetime_utc")
		try:
			event_dt_utc = pd.to_datetime(dt_utc_str, utc=True) if dt_utc_str else None
		except Exception:
			event_dt_utc = None
		venue_info = ev.get("venue") or {}
		rows.append(
			{
				"sg_event_id": ev.get("id"),
				"event_datetime_utc": event_dt_utc,
				"venue_name": venue_info.get("name"),
				"sg_listing_count": (ev.get("stats") or {}).get("listing_count"),
				"sg_average_price": (ev.get("stats") or {}).get("average_price"),
				"sg_lowest_price": (ev.get("stats") or {}).get("lowest_price"),
				"sg_highest_price": (ev.get("stats") or {}).get("highest_price"),
			}
		)
	df = pd.DataFrame(rows)
	# Normalize types
	if not df.empty and "event_datetime_utc" in df.columns:
		df = df[pd.notnull(df["event_datetime_utc"])].reset_index(drop=True)
	return df


def _enrich_with_seatgeek(df_tm: pd.DataFrame, df_sg: pd.DataFrame, max_hours_diff: float = 12.0) -> pd.DataFrame:
	"""Join nearest SeatGeek event on same venue within a time tolerance; append sg_* columns."""
	if df_tm.empty or df_sg.empty:
		return df_tm
	if "event_datetime_utc" not in df_tm.columns:
		return df_tm

	tm = df_tm.copy()
	tm["_dt"] = pd.to_datetime(tm["event_datetime_utc"], utc=True, errors="coerce")
	sg = df_sg.copy()
	sg["_dt"] = pd.to_datetime(sg["event_datetime_utc"], utc=True, errors="coerce")

	# Lowercase venue names for matching
	tm["_venue_key"] = tm["venue_name"].astype(str).str.strip().str.lower()
	sg["_venue_key"] = sg["venue_name"].astype(str).str.strip().str.lower()

	sg_groups = {k: g.reset_index(drop=True) for k, g in sg.groupby("_venue_key", dropna=False)}

	sg_listing_count: List[Optional[float]] = []
	sg_average_price: List[Optional[float]] = []
	sg_lowest_price: List[Optional[float]] = []
	sg_highest_price: List[Optional[float]] = []
	sg_event_id: List[Optional[str]] = []
	sg_time_diff_hours: List[Optional[float]] = []

	for _, row in tm.iterrows():
		key = row["_venue_key"]
		row_dt = row["_dt"]
		best = None
		best_diff = None
		if pd.notnull(row_dt) and key in sg_groups:
			cand = sg_groups[key]
			cand = cand[pd.notnull(cand["_dt"])]
			if not cand.empty:
				diffs = (cand["_dt"] - row_dt).abs().dt.total_seconds() / 3600.0
				idx_min = diffs.idxmin()
				best = cand.loc[idx_min]
				best_diff = float(diffs.loc[idx_min])
		if best is not None and best_diff is not None and best_diff <= max_hours_diff:
			sg_listing_count.append(best.get("sg_listing_count"))
			sg_average_price.append(best.get("sg_average_price"))
			sg_lowest_price.append(best.get("sg_lowest_price"))
			sg_highest_price.append(best.get("sg_highest_price"))
			sg_event_id.append(best.get("sg_event_id"))
			sg_time_diff_hours.append(best_diff)
		else:
			sg_listing_count.append(np.nan)
			sg_average_price.append(np.nan)
			sg_lowest_price.append(np.nan)
			sg_highest_price.append(np.nan)
			sg_event_id.append(None)
			sg_time_diff_hours.append(np.nan)

	tm["sg_listing_count"] = sg_listing_count
	tm["sg_average_price"] = sg_average_price
	tm["sg_lowest_price"] = sg_lowest_price
	tm["sg_highest_price"] = sg_highest_price
	tm["sg_event_id"] = sg_event_id
	tm["sg_match_time_diff_hours"] = sg_time_diff_hours

	return tm.drop(columns=["_dt", "_venue_key"], errors="ignore")

def _events_to_dataframe_ticketmaster(
	events: List[Dict],
	retrieval_time: datetime,
	artist_12mo_counts: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
	rows: List[Dict] = []
	for ev in events:
		# Venue info (timezone, id)
		_emb = ev.get("_embedded", {}) or {}
		venues = _emb.get("venues", []) or []
		venue = venues[0] if venues else {}
		venue_name = venue.get("name")
		venue_city = (venue.get("city") or {}).get("name")
		venue_state = (venue.get("state") or {}).get("stateCode")
		venue_id = venue.get("id")
		venue_tz_name = venue.get("timezone")
		venue_tz = ZoneInfo(venue_tz_name) if venue_tz_name else None

		# Datetime handling (normalize to UTC; also keep local for weekend calc)
		dates = ev.get("dates", {}) or {}
		start = dates.get("start", {}) or {}
		dt_iso = start.get("dateTime")  # usually UTC Z
		event_dt_utc = None
		event_dt_local = None
		if dt_iso:
			try:
				event_dt_utc = pd.to_datetime(dt_iso, utc=True).to_pydatetime()
				if venue_tz is not None:
					event_dt_local = event_dt_utc.astimezone(venue_tz)
			except Exception:
				event_dt_utc = None
		else:
			local_date = start.get("localDate")
			local_time = start.get("localTime")
			if local_date:
				try:
					if local_time:
						naive = pd.to_datetime(f"{local_date}T{local_time}").to_pydatetime()
					else:
						naive = pd.to_datetime(local_date).to_pydatetime()
					if venue_tz is not None:
						event_dt_local = naive.replace(tzinfo=venue_tz)
						event_dt_utc = event_dt_local.astimezone(timezone.utc)
					else:
						# Fallback: assume naive is UTC
						event_dt_utc = naive.replace(tzinfo=timezone.utc)
				except Exception:
					event_dt_utc = None

		days_until_event = None
		is_weekend = 0
		month = None
		if event_dt_utc is not None:
			delta = event_dt_utc - retrieval_time
			# Fractional days; clamp to non-negative
			days_until_event = max(delta.total_seconds() / 86400.0, 0.0)
			# weekend from local calendar if available, else UTC
			ref_local = event_dt_local or event_dt_utc
			is_weekend = int(ref_local.weekday() >= 5)
			month = int(ref_local.month)

		# Price ranges
		price_ranges = ev.get("priceRanges") or []
		min_price = None
		max_price = None
		price_midpoint = None
		price_range_count = 0
		if price_ranges:
			mins = []
			maxs = []
			for pr in price_ranges:
				if not pr:
					continue
				if pr.get("min") is not None:
					mins.append(float(pr["min"]))
				if pr.get("max") is not None:
					maxs.append(float(pr["max"]))
			if mins:
				min_price = float(np.nanmin(mins))
			if maxs:
				max_price = float(np.nanmax(maxs))
			price_range_count = int(len(price_ranges))
			if min_price is not None and max_price is not None:
				# guard against inverted ranges
				if min_price > max_price:
					min_price, max_price = max_price, min_price
				try:
					price_midpoint = (float(min_price) + float(max_price)) / 2.0
				except Exception:
					price_midpoint = None
		has_price_range = int(price_range_count > 0)

		# Attractions (artists)
		attractions = _emb.get("attractions", []) or []
		primary_attraction_id = None
		primary_attraction_name = None
		if attractions:
			primary = attractions[0] or {}
			primary_attraction_id = primary.get("id")
			primary_attraction_name = primary.get("name")

		artist_events_12mo = None
		if artist_12mo_counts is not None and primary_attraction_id:
			artist_events_12mo = int(artist_12mo_counts.get(primary_attraction_id, 0))

		row: Dict = {
			# Target candidates
			"price_midpoint": price_midpoint,
			"has_price_range": has_price_range,
			"price_range_count": price_range_count,
			# Base features
			"days_until_event": days_until_event,
			"is_weekend": is_weekend,
			"month": month,
			"artist_events_12mo": artist_events_12mo,
			# Metadata
			"event_id": ev.get("id"),
			"title": ev.get("name"),
			"event_datetime_utc": event_dt_utc.isoformat() if event_dt_utc else None,
			"primary_attraction_id": primary_attraction_id,
			"primary_attraction_name": primary_attraction_name,
			"venue_name": venue_name,
			"venue_id": venue_id,
			"venue_timezone": venue_tz_name,
			"venue_tz": venue_tz_name,
			"venue_city": venue_city,
			"venue_state": venue_state,
			"retrieval_time": retrieval_time.isoformat(),
		}
		rows.append(row)

	df = pd.DataFrame(rows)
	# Derived logs (use log1p for stability, but keep column names as 'log_*')
	with pd.option_context("mode.use_inf_as_na", True):
		if "price_midpoint" in df.columns:
			df["price_midpoint_log"] = df["price_midpoint"].apply(
				lambda v: np.nan if v is None or pd.isna(v) or v <= 0 else float(np.log1p(v))
			)
		if "artist_events_12mo" in df.columns:
			df["artist_events_12mo_log"] = df["artist_events_12mo"].apply(
				lambda v: np.nan if v is None or pd.isna(v) or v < 0 else float(np.log1p(v))
			)

	# Days bucket piecewise feature
	def make_days_bucket(x: Optional[float]) -> Optional[str]:
		if x is None or pd.isna(x):
			return None
		edges = [-1, 7, 14, 30, 60, 90, 120, 180, 365, 99999]
		labels = ["<=7", "8-14", "15-30", "31-60", "61-90", "91-120", "121-180", "181-365", ">365"]
		for i in range(len(labels)):
			if edges[i] < x <= edges[i + 1]:
				return labels[i]
		return labels[-1]

	if "days_until_event" in df.columns:
		df["days_bucket"] = df["days_until_event"].apply(make_days_bucket)

	# De-duplicate by event id, or by triplet if missing id
	if "event_id" in df.columns:
		df = df.drop_duplicates(subset=["event_id"], keep="first")
	else:
		df = df.drop_duplicates(subset=["venue_name", "title", "event_datetime_utc"], keep="first")

	return df


def fetch_and_build_dataset(
	settings: Settings,
	venue_name: Optional[str] = None,
	start_date: Optional[str] = None,
	end_date: Optional[str] = None,
	raw_out_path: Optional[Path] = None,
	dataset_out_path: Optional[Path] = None,
) -> Tuple[Path, Path]:
	"""Fetch events for a venue and build a feature dataset CSV."""
	venue_name = venue_name or settings.default_venue_name
	start_date = start_date or settings.default_start_date
	end_date = end_date or settings.default_end_date

	retrieval_time = datetime.now(timezone.utc)

	if settings.provider == "seatgeek":
		client = SeatGeekClient(
			client_id=settings.seatgeek_client_id or "",
			client_secret=settings.seatgeek_client_secret or None,
		)
		venues = client.find_venues(query=venue_name, per_page=10)
		best = _choose_best_venue_match(venues, venue_name)
		if not best:
			raise RuntimeError(f"No venues found matching '{venue_name}'.")
		venue_id = int(best["id"])
		events = client.fetch_events_for_venue(
			venue_id=venue_id,
			start_date=start_date,
			end_date=end_date,
			per_page=100,
			max_pages=20,
			event_type="concert",
		)
		# Write raw JSONL
		if raw_out_path is None:
			safe_slug = str(venue_name).lower().replace(" ", "_")
			raw_out_path = settings.data_raw_dir / f"events_{safe_slug}_{start_date}_{end_date}.jsonl"
		_ensure_parent_dir(raw_out_path)
		with raw_out_path.open("w", encoding="utf-8") as f:
			for ev in events:
				f.write(json.dumps(ev))
				f.write("\n")
		# Build dataset
		df = _events_to_dataframe_seatgeek(events, retrieval_time=retrieval_time)
	elif settings.provider == "ticketmaster":
		tm = TicketmasterClient(api_key=settings.ticketmaster_api_key or "")
		venues = tm.find_venues(query=venue_name, country_code=None, size=20, max_pages=5)
		best = _choose_best_venue_match(venues, venue_name)
		if not best:
			raise RuntimeError(f"No venues found matching '{venue_name}'.")
		venue_id = best.get("id")
		# Build ISO range (inclusive)
		start_iso = f"{start_date}T00:00:00Z"
		end_iso = f"{end_date}T23:59:59Z"
		events = tm.fetch_events_for_venue(
			venue_id=venue_id,
			start_datetime_iso=start_iso,
			end_datetime_iso=end_iso,
			size=200,
			max_pages=10,
			classification_name=None,
			source=None,
		)
		# Write raw JSONL
		if raw_out_path is None:
			safe_slug = str(venue_name).lower().replace(" ", "_")
			raw_out_path = settings.data_raw_dir / f"tm_events_{safe_slug}_{start_date}_{end_date}.jsonl"
		_ensure_parent_dir(raw_out_path)
		with raw_out_path.open("w", encoding="utf-8") as f:
			for ev in events:
				f.write(json.dumps(ev))
				f.write("\n")
		# Optional: compute artist 12mo counts for unique attractions (cap to 30 to limit API calls)
		unique_attractions = []
		for ev in events:
			_emb = ev.get("_embedded", {}) or {}
			attrs = _emb.get("attractions", []) or []
			if attrs:
				aid = (attrs[0] or {}).get("id")
				if aid and aid not in unique_attractions:
					unique_attractions.append(aid)
		artist_counts: Dict[str, int] = {}
		max_to_count = 30
		window_start = retrieval_time.isoformat()
		window_end = (retrieval_time + timedelta(days=365)).isoformat()
		for aid in unique_attractions[:max_to_count]:
			try:
				artist_counts[aid] = int(
					tm.count_events_for_attraction_in_window(
						attraction_id=aid,
						start_datetime_iso=window_start,
						end_datetime_iso=window_end,
						size=200,
						max_pages=5,
					)
				)
			except Exception:
				artist_counts[aid] = 0

		# Build dataset using computed counts
		df = _events_to_dataframe_ticketmaster(events, retrieval_time=retrieval_time, artist_12mo_counts=artist_counts)

		# Optional SeatGeek enrichment on top of Ticketmaster metadata
		if settings.enrich_with_seatgeek and settings.seatgeek_client_id:
			try:
				sg_client = SeatGeekClient(
					client_id=settings.seatgeek_client_id or "",
					client_secret=settings.seatgeek_client_secret or None,
				)
				sg_df = _seatgeek_events_for_enrichment(
					client=sg_client,
					venue_name=venue_name,
					start_date=start_date or settings.default_start_date,
					end_date=end_date or settings.default_end_date,
				)
				if not sg_df.empty:
					df = _enrich_with_seatgeek(df, sg_df, max_hours_diff=12.0)
			except Exception:
				# Gracefully skip enrichment on any error
				pass
	else:
		raise NotImplementedError(f"Provider '{settings.provider}' not implemented.")

	if df.empty:
		raise RuntimeError("No usable events returned (dataset empty). Try expanding the date range.")

	if dataset_out_path is None:
		dataset_out_path = settings.data_processed_dir / "events.csv"
	_ensure_parent_dir(dataset_out_path)
	df.to_csv(dataset_out_path, index=False)

	return raw_out_path, dataset_out_path

