from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich import print as rprint
from rich.table import Table

from .config import load_settings
from .data_pipeline import fetch_and_build_dataset
from .train import train_linear_regression

app = typer.Typer(add_completion=False, help="Venue Popularity ML CLI")


@app.command()
def fetch(
	venue: Optional[str] = typer.Option(None, help="Venue name (default from env)"),
	start: Optional[str] = typer.Option(None, help="Start date (YYYY-MM-DD)"),
	end: Optional[str] = typer.Option(None, help="End date (YYYY-MM-DD)"),
	raw_out: Optional[Path] = typer.Option(None, help="Raw JSONL output path"),
	dataset_out: Optional[Path] = typer.Option(None, help="Processed CSV output path"),
):
	"""Fetch events and build feature dataset."""
	settings = load_settings()
	rprint(f"[bold]Provider:[/bold] {settings.provider}")
	rprint(f"[bold]Venue:[/bold] {venue or settings.default_venue_name}")
	raw_path, csv_path = fetch_and_build_dataset(
		settings=settings,
		venue_name=venue,
		start_date=start,
		end_date=end,
		raw_out_path=raw_out,
		dataset_out_path=dataset_out,
	)
	rprint(f"[green]Raw events saved to:[/green] {raw_path}")
	rprint(f"[green]Dataset saved to:[/green] {csv_path}")

	try:
		import pandas as pd
		df = pd.read_csv(csv_path)
		total = len(df)
		target_cols = [c for c in ["price_midpoint", "price_midpoint_log"] if c in df.columns]
		with_target = 0
		if target_cols:
			tc = target_cols[0]
			with_target = int(pd.notnull(df[tc]).sum())
		rprint(f"[bold]Rows:[/bold] {total}  |  [bold]With price target:[/bold] {with_target}")
		if "days_bucket" in df.columns:
			dist = df["days_bucket"].value_counts(dropna=False).to_dict()
			rprint(f"[bold]days_bucket distribution:[/bold] {dist}")
		if "artist_events_12mo" in df.columns:
			nonzero = int((df["artist_events_12mo"].fillna(0) > 0).sum())
			rprint(f"[bold]artists with events in next 12mo > 0:[/bold] {nonzero}")
		# SeatGeek enrichment summary
		sg_cols = [c for c in ["sg_listing_count","sg_average_price","sg_lowest_price","sg_highest_price"] if c in df.columns]
		if sg_cols:
			enriched = int(pd.notnull(df["sg_listing_count"]).sum()) if "sg_listing_count" in df.columns else 0
			rprint(f"[bold]SeatGeek enrichment[/bold]: rows with sg_listing_count = {enriched}")
	except Exception as e:
		rprint(f"[yellow]Note:[/yellow] Could not summarize dataset: {e}")


@app.command()
def train(
	dataset: Path = typer.Option(Path("data/processed/events.csv"), help="CSV dataset path"),
	model_out: Path = typer.Option(Path("models/linear_regression.joblib"), help="Output model path"),
	target: Optional[str] = typer.Option(None, help="Target column (default: artist_events_12mo_log; fallbacks: artist_events_12mo, price_midpoint_log, price_midpoint)"),
):
	"""Train linear regression model on dataset."""
	metrics = train_linear_regression(dataset, model_out, target_column=target)
	table = Table(title="Training Results", show_lines=False)
	table.add_column("Metric", style="bold")
	table.add_column("Value")
	if metrics.get("total_rows") is not None:
		table.add_row("Total rows (input)", str(metrics["total_rows"]))
	if metrics.get("rows_with_price_ranges") is not None:
		table.add_row("Rows with price ranges", str(metrics["rows_with_price_ranges"]))
	if metrics.get("retained_pct") is not None:
		table.add_row("% retained (after filter)", f"{metrics['retained_pct']:.1f}%")
	table.add_row("Training rows", str(metrics["rows"]))
	table.add_row("RMSE (CV)", f"{metrics['rmse_cv']:.3f}")
	table.add_row("R² (CV)", f"{metrics['r2_cv']:.3f}")
	table.add_row("Model Path", metrics["model_path"])
	rprint(table)
	rprint("[bold]Features[/bold]: " + ", ".join(metrics["features"]))


if __name__ == "__main__":
	app()

