import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


@dataclass
class Settings:
	provider: str
	ticketmaster_api_key: Optional[str]
	seatgeek_client_id: Optional[str]
	seatgeek_client_secret: Optional[str]
	enrich_with_seatgeek: bool
	default_venue_name: str
	default_start_date: str
	default_end_date: str
	project_root: Path
	data_raw_dir: Path
	data_processed_dir: Path
	models_dir: Path


def load_settings() -> Settings:
	# Load .env if present
	load_dotenv(override=False)

	project_root = Path(__file__).resolve().parents[1]
	data_raw_dir = project_root / "data" / "raw"
	data_processed_dir = project_root / "data" / "processed"
	models_dir = project_root / "models"

	# Ensure directories exist
	data_raw_dir.mkdir(parents=True, exist_ok=True)
	data_processed_dir.mkdir(parents=True, exist_ok=True)
	models_dir.mkdir(parents=True, exist_ok=True)

	def _to_bool(value: Optional[str], default: bool = False) -> bool:
		if value is None:
			return default
		return str(value).strip().lower() in ("1", "true", "yes", "y", "on")

	return Settings(
		provider=os.getenv("PROVIDER", "ticketmaster").strip().lower(),
		ticketmaster_api_key=os.getenv("TICKETMASTER_API_KEY"),
		seatgeek_client_id=os.getenv("SEATGEEK_CLIENT_ID"),
		seatgeek_client_secret=os.getenv("SEATGEEK_CLIENT_SECRET"),
		enrich_with_seatgeek=_to_bool(os.getenv("ENRICH_WITH_SEATGEEK"), default=False),
		default_venue_name=os.getenv("DEFAULT_VENUE_NAME", "Red Rocks Amphitheatre"),
		default_start_date=os.getenv("DEFAULT_START_DATE", "2024-01-01"),
		default_end_date=os.getenv("DEFAULT_END_DATE", "2025-12-31"),
		project_root=project_root,
		data_raw_dir=data_raw_dir,
		data_processed_dir=data_processed_dir,
		models_dir=models_dir,
	)

