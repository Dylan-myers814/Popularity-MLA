from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _get_feature_sets(df: pd.DataFrame, target_column: str) -> Tuple[List[str], List[str]]:
	# Numeric and categorical feature lists
	numeric_features = [
		"days_until_event",
		"artist_events_12mo",
	]
	categorical_features = [
		"is_weekend",  # 0/1
		"month",       # 1-12
		"days_bucket", # piecewise time buckets
	]
	# Keep only columns that exist
	numeric_features = [c for c in numeric_features if c in df.columns and c != target_column]
	categorical_features = [c for c in categorical_features if c in df.columns and c != target_column]
	return numeric_features, categorical_features


def build_regression_pipeline(numeric_features: List[str], categorical_features: List[str]) -> Pipeline:
	numeric_transformer = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="median")),
			("scaler", StandardScaler()),
		]
	)
	categorical_transformer = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="most_frequent")),
			("onehot", OneHotEncoder(handle_unknown="ignore")),
		]
	)
	preprocessor = ColumnTransformer(
		transformers=[
			("num", numeric_transformer, numeric_features),
			("cat", categorical_transformer, categorical_features),
		]
	)
	# Use Ridge for stability with bucketed one-hot features
	model = Ridge(alpha=1.0, random_state=None)
	pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
	return pipe


def train_linear_regression(dataset_csv: Path, model_out: Path, target_column: Optional[str] = None) -> dict:
	df = pd.read_csv(dataset_csv)
	# Auto-select a sensible default target
	if target_column is None:
		for candidate in ["artist_events_12mo_log", "artist_events_12mo", "price_midpoint_log", "price_midpoint"]:
			if candidate in df.columns:
				target_column = candidate
				break
		if target_column is None:
			raise ValueError("Dataset must contain a numeric target (e.g., 'artist_events_12mo_log', 'price_midpoint_log').")
	if target_column not in df.columns:
		raise ValueError(f"Target column '{target_column}' not found in dataset.")

	total_rows = len(df)
	rows_with_price_ranges = int((df["has_price_range"] == 1).sum()) if "has_price_range" in df.columns else None

	# Filter to viable rows if price ranges are the target source
	if "has_price_range" in df.columns and target_column in ("price_midpoint", "price_midpoint_log"):
		df = df[df["has_price_range"] == 1].copy()

	if len(df) < 5:
		raise ValueError(f"Dataset too small for training after filtering (rows={len(df)}). Fetch more data or adjust window.")

	# Drop rows with missing target
	df = df[pd.notnull(df[target_column])].copy()
	if len(df) < 5:
		raise ValueError(f"Too few rows after dropping missing targets (rows={len(df)}).")

	# Sort by time if present for time-aware CV
	if "event_datetime_utc" in df.columns:
		try:
			df["_event_dt"] = pd.to_datetime(df["event_datetime_utc"], utc=True, errors="coerce")
			df = df.sort_values("_event_dt").drop(columns=["_event_dt"])
		except Exception:
			pass

	y = df[target_column].astype(float).values
	numeric_features, categorical_features = _get_feature_sets(df, target_column)
	feature_cols = numeric_features + categorical_features
	if not feature_cols:
		raise ValueError("No feature columns found. Check dataset and feature engineering step.")
	X = df[feature_cols]

	pipeline = build_regression_pipeline(numeric_features, categorical_features)

	# Cross-validated predictions for metrics
	n_splits = max(2, min(5, len(df)))
	# Use time-aware CV if timestamp exists; otherwise standard KFold without shuffle
	if "event_datetime_utc" in df.columns:
		cv = TimeSeriesSplit(n_splits=n_splits)
	else:
		cv = KFold(n_splits=n_splits, shuffle=False)
	y_pred_cv = cross_val_predict(pipeline, X, y, cv=cv, n_jobs=None)
	rmse = float(np.sqrt(mean_squared_error(y, y_pred_cv)))
	r2 = float(r2_score(y, y_pred_cv))

	# Fit final model on all data
	pipeline.fit(X, y)
	model_out.parent.mkdir(parents=True, exist_ok=True)
	joblib.dump(pipeline, model_out)

	return {
		"rows": int(len(df)),
		"total_rows": int(total_rows),
		"rows_with_price_ranges": int(rows_with_price_ranges) if rows_with_price_ranges is not None else None,
		"retained_pct": (float(len(df)) / float(total_rows) * 100.0) if total_rows else None,
		"features": feature_cols,
		"rmse_cv": rmse,
		"r2_cv": r2,
		"model_path": str(model_out),
	}

