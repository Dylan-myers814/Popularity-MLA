## Venue Popularity Linear Regression

Predict a venue's ticket “popularity” proxy using linear regression. This repo includes:
- A Ticketmaster Discovery API data fetcher (default provider) to collect music events for a venue
- A dataset builder that engineers features (including your requested log transforms)
- A training script using scikit-learn LinearRegression with cross-validation

### Prerequisites
- Python 3.10+ (3.11 recommended)
- A valid Ticketmaster Discovery API key (passed as `apikey` query parameter)

### Setup
1. Create and activate a virtual environment (Windows PowerShell):
   ```
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Configure environment:
   - Create a `.env` file in the project root with:
     ```
     PROVIDER=ticketmaster
     TICKETMASTER_API_KEY=your_ticketmaster_api_key_here
     # Optional: enrich Ticketmaster events with SeatGeek listing counts/prices
     ENRICH_WITH_SEATGEEK=false
     SEATGEEK_CLIENT_ID=
     SEATGEEK_CLIENT_SECRET=
     DEFAULT_VENUE_NAME=Red Rocks Amphitheatre
     DEFAULT_START_DATE=2024-01-01
     DEFAULT_END_DATE=2025-12-31
     ```
     (Alternatively, copy `ENV_EXAMPLE.txt` into a new `.env` and edit.)

### Quickstart
Fetch events for a venue and save a dataset, then train:
```
python -m src.cli fetch --venue "Red Rocks Amphitheatre" --start 2024-01-01 --end 2025-12-31
python -m src.cli train --dataset data/processed/events.csv --target price_midpoint_log
```

This will:
- Save raw events to `data/raw/`
- Build a feature dataset at `data/processed/events.csv`
- Train a Linear Regression model with cross-validation and print metrics (RMSE, R²)
- Persist the fitted pipeline to `models/linear_regression.joblib`

### Provider / API Notes
- Default provider is Ticketmaster Discovery API. Authentication is via `apikey` in the query string.
- Root URL: `https://app.ticketmaster.com/discovery/v2/`.
- Rate limits and deep paging apply (size*page < 1000). See the docs for details.
- Reference: [Ticketmaster Discovery API v2](https://developer.ticketmaster.com/products-and-docs/apis/discovery-api/v2/)

### Target and Features
- Default target: `price_midpoint_log` derived from the event `priceRanges` midpoint.
- Early useful features:
  - `days_until_event`, `is_weekend`, `month`
  - `artist_events_12mo` (log transform included when computed)
- Your requested log transforms included when available:
  - `price_midpoint_log` as `log(ticket_price_range_midpoint)`
  - `artist_events_12mo_log` as `log(number_of_events_by_artist_next_12mo)`
  - `days_until_sold_out` not exposed by Discovery API; we can add later if inventory status is available.

### Reproducibility & Paths
The CLI creates folders as needed:
- `data/raw/` for fetched JSONL
- `data/processed/` for CSV dataset
- `models/` for saved models

### Troubleshooting
- 401/403: ensure `TICKETMASTER_API_KEY` is present in `.env` and valid.
- Empty results: broaden dates or verify the venue name matches Ticketmaster.

### Optional enrichment (SeatGeek)
- Keep Ticketmaster Discovery API as the primary metadata source.
- Optionally enrich events with SeatGeek listing counts and prices by enabling `ENRICH_WITH_SEATGEEK=true` and providing `SEATGEEK_CLIENT_ID`.
- Enrichment matches SeatGeek events by venue and nearest UTC event time (≤ 12 hours) and adds `sg_*` columns (e.g., `sg_listing_count`, `sg_average_price`).

### Next Steps
- Enable optional artist popularity lookups (counts over next 12 months) by attraction with caching.
- Add regularization (Ridge/Lasso), hyperparameter search, and time-based CV.

