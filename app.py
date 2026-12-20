
"""
app.py
FastAPI server for the SmartBuild AI Engine.

Endpoints:
  GET  /health
  GET  /api/v1/materials
  GET  /api/v1/cities
  POST /api/v1/retrain                       (secret-protected)
  POST /api/v1/predict-cost
  POST /api/v1/score-supplier
  POST /api/v1/score-suppliers-batch
  GET  /api/v1/forecast-trend/{material}
  POST /api/v1/smart-recommendation
  POST /api/v1/smart-recommendation-raw      (Prisma-shaped input)
  POST /api/v1/smart-recommendation-cached   (precomputed trust_score input)
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Dict, List, Literal

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import adapter
import config
import pipeline_preprocessing as pp

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logging.getLogger("prophet.plot").setLevel(logging.CRITICAL)
logger = logging.getLogger(__name__)

RETRAIN_SECRET = os.environ.get("AI_ENGINE_RETRAIN_SECRET", "")
_retrain_lock = threading.Lock()

# ---------------------------------------------------------------------------
# 1. Load models & preprocessors ONCE at startup, not per-request
# ---------------------------------------------------------------------------
try:
    logger.info("Loading ML models and preprocessors...")
    model_cost = joblib.load(config.MODELS_DIR / "model_cost.joblib")
    cost_preprocessor = joblib.load(config.MODELS_DIR / "preprocessor_cost.joblib")

    model_supplier = joblib.load(config.MODELS_DIR / "model_supplier.joblib")
    supplier_preprocessor = joblib.load(config.MODELS_DIR / "preprocessor_supplier.joblib")

    model_trend_dict = joblib.load(config.MODELS_DIR / "model_trend.joblib")
    logger.info("All models loaded successfully.")
except Exception as e:
    logger.error(f"Failed to load models. Did you run pipeline_preprocessing.py and train_models.py? Error: {e}")
    raise

LIVE_BENCHMARKS_PATH = config.MODELS_DIR / "live_market_benchmarks.json"
_live_benchmarks_lock = threading.Lock()
_live_market_benchmarks: dict[str, dict] = {}
if LIVE_BENCHMARKS_PATH.exists():
    try:
        with open(LIVE_BENCHMARKS_PATH, "r", encoding="utf-8") as _f:
            _live_market_benchmarks = json.load(_f)
        logger.info("Loaded %d live market benchmarks from disk.", len(_live_market_benchmarks))
    except Exception as _exc:
        logger.warning("Failed to load live_market_benchmarks.json: %s", _exc)

# ---------------------------------------------------------------------------
# 2. FastAPI setup
# ---------------------------------------------------------------------------
app = FastAPI(title="SmartBuild AI Recommendation Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Basic request logging middleware: method, path, status, duration."""
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000
    logger.info("%s %s -> %d (%.1fms)", request.method, request.url.path, response.status_code, duration_ms)
    return response


TruckType = Literal["mini", "6-wheeler", "10-wheeler"]
Urgency = Literal["standard", "express"]

# ---------------------------------------------------------------------------
# 3. Request schemas
# ---------------------------------------------------------------------------
class CostRequest(BaseModel):
    supplier_id: str
    material: str
    quantity: float = Field(..., gt=0)
    base_material_price: float = Field(..., gt=0)
    destination_city: str
    distance_km: float = Field(..., gt=0)
    truck_type: TruckType
    urgency: Urgency


class CostBatchRequest(BaseModel):
    items: List[CostRequest] = Field(..., min_length=1)


class TrustRequest(BaseModel):
    supplier_id: str
    rating: float = Field(..., ge=0, le=5)
    dispute_count: int = Field(..., ge=0)
    review_count: int | None = Field(default=None, ge=0)
    delivered_orders: int | None = Field(default=None, ge=0)
    on_time_rate: float | None = Field(default=None, ge=0, le=1)
    is_verified: bool = True


class SupplierBatchItem(BaseModel):
    supplier_id: str
    rating: float = Field(..., ge=0, le=5)
    dispute_count: int = Field(..., ge=0)
    review_count: int | None = Field(default=None, ge=0)
    delivered_orders: int | None = Field(default=None, ge=0)
    on_time_rate: float | None = Field(default=None, ge=0, le=1)
    is_verified: bool = True


class SupplierBatchRequest(BaseModel):
    suppliers: List[SupplierBatchItem] = Field(..., min_length=1)


class BenchmarkSyncRequest(BaseModel):
    benchmarks: Dict[str, float] = Field(..., min_length=1)
    source: str = "zarea-live"


class Candidate(BaseModel):
    ref: str  # opaque caller-supplied id (e.g. the ad's id), echoed back
              # unchanged so the caller can match results to its own records
    supplier_id: str
    company_name: str
    material: str
    quantity: float = Field(..., gt=0)
    base_material_price: float = Field(..., gt=0)
    destination_city: str
    distance_km: float = Field(..., gt=0)
    truck_type: TruckType
    urgency: Urgency
    rating: float = Field(..., ge=0, le=5)
    dispute_count: int = Field(..., ge=0)
    review_count: int | None = Field(default=None, ge=0)
    delivered_orders: int | None = Field(default=None, ge=0)
    on_time_rate: float | None = Field(default=None, ge=0, le=1)
    is_verified: bool = True


class RecommendRequest(BaseModel):
    candidates: List[Candidate] = Field(..., min_length=1)
    market_benchmarks: Dict[str, float] | None = None


# --- "-raw" schemas: Prisma-shaped fields, pre-adapter ---
class RawCandidate(BaseModel):
    """One supplier quote as it exists in Prisma, before any AI-Engine mapping."""
    ref: str
    supplier_id: str
    company_name: str
    category_name: str          # Category.name -- fuzzy-matched to a material
    vehicle_type: str = ""      # RiderProfile.vehicleType -- keyword-matched to a truck_type
    quantity: float = Field(..., gt=0)
    base_material_price: float = Field(..., gt=0)
    delivery_city: str
    origin_city: str | None = None
    urgency: Urgency
    rating: float = Field(..., ge=0, le=5)
    dispute_count: int = Field(..., ge=0)
    review_count: int | None = Field(default=None, ge=0)
    delivered_orders: int | None = Field(default=None, ge=0)
    on_time_rate: float | None = Field(default=None, ge=0, le=1)
    is_verified: bool = True


class RawRecommendRequest(BaseModel):
    candidates: List[RawCandidate] = Field(..., min_length=1)
    market_benchmarks: Dict[str, float] | None = None


# --- "-cached" schemas: trust_score precomputed nightly, not scored live ---
class CachedCandidate(BaseModel):
    """Same as RawCandidate, but rating/dispute_count are replaced by the
    trust_score stored on SupplierProfile by the nightly refresh job."""
    ref: str
    supplier_id: str
    company_name: str
    category_name: str
    vehicle_type: str = ""
    quantity: float = Field(..., gt=0)
    base_material_price: float = Field(..., gt=0)
    delivery_city: str
    origin_city: str | None = None
    urgency: Urgency
    trust_score: float = Field(..., ge=0, le=1)
    is_cold_start: bool = False
    trust_drivers: List[str] = Field(default_factory=list)


class CachedRecommendRequest(BaseModel):
    candidates: List[CachedCandidate] = Field(..., min_length=1)
    market_benchmarks: Dict[str, float] | None = None


def _adapt_candidate(raw: RawCandidate) -> Candidate:
    material = adapter.map_category_to_material(raw.category_name)
    return Candidate(
        ref=raw.ref,
        supplier_id=raw.supplier_id,
        company_name=raw.company_name,
        material=material,
        quantity=raw.quantity,
        base_material_price=raw.base_material_price,
        destination_city=raw.delivery_city,
        distance_km=adapter.get_city_distance_km(raw.origin_city, raw.delivery_city),
        truck_type=adapter.map_vehicle_to_truck_type(
            raw.vehicle_type, material=material, quantity=raw.quantity
        ),
        urgency=raw.urgency,
        rating=raw.rating,
        dispute_count=raw.dispute_count,
        review_count=raw.review_count,
        delivered_orders=raw.delivered_orders,
        on_time_rate=raw.on_time_rate,
        is_verified=raw.is_verified,
    )


def _adapt_cached_candidate(raw: CachedCandidate) -> dict:
    material = adapter.map_category_to_material(raw.category_name)
    return {
        "ref": raw.ref,
        "supplier_id": raw.supplier_id,
        "company_name": raw.company_name,
        "material": material,
        "quantity": raw.quantity,
        "base_material_price": raw.base_material_price,
        "destination_city": raw.delivery_city,
        "distance_km": adapter.get_city_distance_km(raw.origin_city, raw.delivery_city),
        "truck_type": adapter.map_vehicle_to_truck_type(
            raw.vehicle_type, material=material, quantity=raw.quantity
        ),
        "urgency": raw.urgency,
        "trust_score": raw.trust_score,
        "is_cold_start": raw.is_cold_start,
        "trust_drivers": raw.trust_drivers,
    }


# ---------------------------------------------------------------------------
# 4. Response schemas
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str


class CostResponse(BaseModel):
    supplier_id: str
    material_subtotal: float
    estimated_freight: float = 0.0
    urgency_markup: float = 0.0
    predicted_landed_cost: float


class CostBatchResponse(BaseModel):
    results: List[CostResponse]


class TrustResponse(BaseModel):
    supplier_id: str
    trust_probability: float
    is_reliable: bool
    is_cold_start: bool = False
    trust_drivers: List[str] = Field(default_factory=list)


class SupplierBatchResult(BaseModel):
    supplier_id: str
    trust_score: float
    is_cold_start: bool = False
    trust_drivers: List[str] = Field(default_factory=list)


class SupplierBatchResponse(BaseModel):
    results: List[SupplierBatchResult]


class TrendResponse(BaseModel):
    material: str
    predicted_next_week_price: float
    yhat_lower: float | None = None
    yhat_upper: float | None = None
    current_baseline_price: float | None = None
    expected_change_pct: float = 0.0
    signal: Literal["BUY_NOW", "HOLD_ORDER", "STABLE"] = "STABLE"
    benchmark_source: str = "prophet_baseline"


class RecommendationItem(BaseModel):
    ref: str
    supplier_id: str
    company_name: str
    material: str = ""
    landed_cost: float
    material_subtotal: float = 0.0
    estimated_freight: float = 0.0
    market_benchmark: float = 0.0
    vs_market_pct: float = 0.0
    distance_km: float = 0.0
    trust_score: float
    trend_score: float
    cost_score: float
    composite_score: float
    smart_rank: int
    is_cold_start: bool = False
    trust_drivers: List[str] = Field(default_factory=list)
    score_breakdown: Dict[str, float] = Field(default_factory=dict)
    reason: str = ""
    warnings: List[str] = Field(default_factory=list)


class RecommendResponse(BaseModel):
    recommendations: List[RecommendationItem]


# ---------------------------------------------------------------------------
# 5. Health, static vocabularies, retrain
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/api/v1/model-health")
def model_health() -> dict:
    """Operational & evaluation summary for monitoring."""
    trend_summary = {}
    trend_csv = config.ARTIFACTS_DIR / "trend_mape_by_material.csv"
    if trend_csv.exists():
        tdf = pd.read_csv(trend_csv)
        trend_summary = {
            "materials_count": int(len(tdf)),
            "mean_mape_pct": round(float(tdf["mape_pct"].mean()), 3),
            "median_r2": round(float(tdf["r2_score"].median()), 4),
        }

    supplier_summary = {}
    cm_csv = config.ARTIFACTS_DIR / "supplier_confusion_matrix.csv"
    if cm_csv.exists():
        cm = pd.read_csv(cm_csv, index_col=0).to_numpy()
        total = int(cm.sum())
        acc = round(float(cm.trace() / total), 4) if total > 0 else 0.0
        supplier_summary = {"test_samples": total, "accuracy": acc}

    freight_summary = {}
    shap_csv = config.ARTIFACTS_DIR / "cost_shap_importance.csv"
    if shap_csv.exists():
        sdf = pd.read_csv(shap_csv)
        freight_summary = {
            "top_drivers": sdf.head(3)["feature"].tolist(),
        }

    with _live_benchmarks_lock:
        live_count = len(_live_market_benchmarks)
        live_materials = sorted(_live_market_benchmarks.keys())

    return {
        "status": "healthy",
        "models_loaded": ["model_cost_freight", "model_supplier_calibrated", "model_trend_prophet"],
        "live_benchmarks": {"count": live_count, "materials": live_materials},
        "evaluation": {
            "trend": trend_summary,
            "supplier_trust": supplier_summary,
            "freight": freight_summary,
        },
    }


@app.get("/api/v1/materials")
def get_materials() -> dict:
    return {"materials": config.MATERIALS}


@app.get("/api/v1/cities")
def get_cities() -> dict:
    return {"cities": list(config.CITY_DISTANCES_FROM_LAHORE_KM.keys())}


@app.post("/api/v1/retrain")
def retrain(request: Request, include_trend: bool = False):
    global model_cost, cost_preprocessor, model_supplier, supplier_preprocessor, model_trend_dict

    auth = request.headers.get("authorization")
    if not RETRAIN_SECRET or auth != f"Bearer {RETRAIN_SECRET}":
        raise HTTPException(status_code=401, detail="Unauthorized")

    # Two retrains at once would write the same model files simultaneously.
    if not _retrain_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A retrain is already running")

    try:
        logger.info("Retrain triggered (include_trend=%s)...", include_trend)
        scripts = ["pipeline_preprocessing.py", "train_cost_model.py", "train_supplier_model.py"]
        if include_trend or not (config.MODELS_DIR / "model_trend.joblib").exists():
            scripts.append("train_trend_model.py")

        for script in scripts:
            result = subprocess.run(
                [sys.executable, script],
                capture_output=True,
                text=True,
                cwd=config.BASE_DIR,
            )
            if result.returncode != 0:
                logger.error(f"{script} failed: {result.stderr}")
                raise HTTPException(status_code=500, detail=f"{script} failed: {result.stderr[-2000:]}")

        model_cost = joblib.load(config.MODELS_DIR / "model_cost.joblib")
        cost_preprocessor = joblib.load(config.MODELS_DIR / "preprocessor_cost.joblib")
        model_supplier = joblib.load(config.MODELS_DIR / "model_supplier.joblib")
        supplier_preprocessor = joblib.load(config.MODELS_DIR / "preprocessor_supplier.joblib")
        model_trend_dict = joblib.load(config.MODELS_DIR / "model_trend.joblib")

        _compute_raw_prophet_forecast.cache_clear()
        get_cached_market_benchmark.cache_clear()
        for m in config.MATERIALS:
            get_cached_market_benchmark(m)

        logger.info("Retrain complete: new models loaded into memory.")
        return {"status": "retrained", "include_trend": include_trend, "timestamp": datetime.now().isoformat()}
    finally:
        _retrain_lock.release()


# ---------------------------------------------------------------------------
# 6. Cost / Freight prediction
# ---------------------------------------------------------------------------
def _predict_freight_batch(cand_dicts: List[dict]) -> list[float]:
    """Predict logistics freight using the XGBoost freight model (no price*qty noise)."""
    cost_df = pd.DataFrame([
        {
            "supplier_id": c["supplier_id"],
            "material": c["material"],
            "truck_type": c["truck_type"],
            "destination_city": c["destination_city"],
            "quantity": float(c["quantity"]),
            "distance_km": float(c["distance_km"]),
        }
        for c in cand_dicts
    ])
    X = cost_preprocessor.transform(cost_df)
    preds = model_cost.predict(X)
    return [round(max(float(p), 1_500.0), 2) for p in preds]


@app.post("/api/v1/predict-cost", response_model=CostResponse)
def predict_cost(req: CostRequest) -> CostResponse:
    return predict_cost_batch(CostBatchRequest(items=[req])).results[0]


@app.post("/api/v1/predict-cost-batch", response_model=CostBatchResponse)
def predict_cost_batch(req: CostBatchRequest) -> CostBatchResponse:
    """Vectorized batch cost prediction across multiple materials/destinations."""
    items_dicts = [item.model_dump() for item in req.items]
    freights = _predict_freight_batch(items_dicts)
    results = []
    for item, estimated_freight in zip(req.items, freights):
        material_subtotal = item.base_material_price * item.quantity
        urgency_markup = material_subtotal * config.URGENCY_MARKUP_FRAC.get(item.urgency, 0.0)
        predicted_landed_cost = material_subtotal + urgency_markup + estimated_freight
        results.append(
            CostResponse(
                supplier_id=item.supplier_id,
                material_subtotal=round(material_subtotal, 2),
                estimated_freight=round(estimated_freight, 2),
                urgency_markup=round(urgency_markup, 2),
                predicted_landed_cost=round(predicted_landed_cost, 2),
            )
        )
    return CostBatchResponse(results=results)


# ---------------------------------------------------------------------------
# 7. Supplier trust scoring (single + batch, calibrated + cold-start safe)
# ---------------------------------------------------------------------------
def _score_suppliers_internal(items: list[dict]) -> list[dict]:
    rows = []
    for item in items:
        rating = float(item.get("rating", 0.0))
        dispute_count = int(item.get("dispute_count", 0))
        review_count = item.get("review_count")
        delivered_orders = item.get("delivered_orders")
        on_time_rate = item.get("on_time_rate")

        rows.append({
            "supplier_id": item["supplier_id"],
            "rating": rating,
            "dispute_count": dispute_count,
            "review_count": int(review_count) if review_count is not None else (5 if rating > 0 else 0),
            "delivered_orders": int(delivered_orders) if delivered_orders is not None else (5 if rating > 0 else 0),
        })

    df = pp.prepare_supplier_features(pd.DataFrame(rows))
    X = supplier_preprocessor.transform(df[pp.SUPPLIER_NUMERIC_FEATURES])
    raw_probs = model_supplier.predict_proba(X)[:, 1]

    scored = []
    for item, row, raw_prob in zip(items, rows, raw_probs):
        prob = float(raw_prob)
        on_time_rate = item.get("on_time_rate")
        if on_time_rate is not None:
            prob = (0.65 * prob) + (0.35 * float(on_time_rate))

        delivered = item.get("delivered_orders")
        reviews = item.get("review_count")
        is_cold_start = (
            delivered is not None and int(delivered) < 3
            and (reviews is None or int(reviews) < 3)
        )
        if is_cold_start:
            # Dampen cold-start suppliers toward a cautious neutral prior (0.55)
            prob = (0.65 * 0.55) + (0.35 * prob)

        if not item.get("is_verified", True):
            prob *= 0.85

        prob = round(min(max(prob, 0.0), 1.0), 4)

        drivers: list[str] = []
        if is_cold_start:
            drivers.append(f"New supplier ({int(delivered or 0)} deliveries) — building track record")
        else:
            if item.get("on_time_rate") is not None:
                drivers.append(f"{round(float(item['on_time_rate']) * 100)}% on-time dispatch")
            if delivered is not None:
                drivers.append(f"{int(delivered)} delivered orders")
            if int(row["dispute_count"]) == 0:
                drivers.append("0 disputes")
            else:
                drivers.append(f"{int(row['dispute_count'])} weighted disputes")

        if float(row["rating"]) > 0 and (reviews or 0) > 0:
            drivers.append(f"{float(row['rating']):.1f}★ across {int(reviews)} reviews")

        scored.append({
            "supplier_id": item["supplier_id"],
            "trust_score": prob,
            "is_reliable": prob >= 0.60,
            "is_cold_start": is_cold_start,
            "trust_drivers": drivers[:3],
        })
    return scored


@app.post("/api/v1/score-supplier", response_model=TrustResponse)
def score_supplier(req: TrustRequest) -> TrustResponse:
    res = _score_suppliers_internal([req.model_dump()])[0]
    return TrustResponse(
        supplier_id=res["supplier_id"],
        trust_probability=res["trust_score"],
        is_reliable=res["is_reliable"],
        is_cold_start=res["is_cold_start"],
        trust_drivers=res["trust_drivers"],
    )


@app.post("/api/v1/score-suppliers-batch", response_model=SupplierBatchResponse)
def score_suppliers_batch(req: SupplierBatchRequest) -> SupplierBatchResponse:
    """Vectorized scoring for the nightly refresh job."""
    scored = _score_suppliers_internal([s.model_dump() for s in req.suppliers])
    results = [
        SupplierBatchResult(
            supplier_id=r["supplier_id"],
            trust_score=r["trust_score"],
            is_cold_start=r["is_cold_start"],
            trust_drivers=r["trust_drivers"],
        )
        for r in scored
    ]
    return SupplierBatchResponse(results=results)


# ---------------------------------------------------------------------------
# 8. Live market benchmark sync + Trend forecasting with prediction intervals
# ---------------------------------------------------------------------------
_SCRAPER_CATEGORY_ALIAS: dict[str, str] = {
    "CEMENT": "Cement",
    "STEEL": "Steel",
    "CRUSH": "Aggregate",
    "SAND": "Sand",
    "BRICKS": "Bricks",
    "BLOCKS": "Concrete Blocks",
    "CABLES": "Wires",
}


def _resolve_benchmark_material(name: str) -> str | None:
    upper = name.strip().upper()
    if upper in _SCRAPER_CATEGORY_ALIAS:
        return _SCRAPER_CATEGORY_ALIAS[upper]
    try:
        return adapter.map_category_to_material(name)
    except ValueError:
        return None


@app.post("/api/v1/sync-market-benchmarks")
def sync_market_benchmarks(req: BenchmarkSyncRequest, request: Request) -> dict:
    """Persist live scraped MarketRate prices from Postgres/Next.js so forecasts
    and recommendations anchor to today's actual market instead of frozen Oct 2026."""
    if RETRAIN_SECRET:
        auth = request.headers.get("authorization")
        if auth != f"Bearer {RETRAIN_SECRET}":
            raise HTTPException(status_code=401, detail="Unauthorized")

    updated: dict[str, dict] = {}
    now_iso = datetime.now().isoformat()
    for raw_key, price in req.benchmarks.items():
        if price <= 0:
            continue
        material = _resolve_benchmark_material(raw_key)
        if not material:
            continue
        updated[material] = {
            "live_price": round(float(price), 2),
            "updated_at": now_iso,
            "source": req.source,
        }

    with _live_benchmarks_lock:
        _live_market_benchmarks.update(updated)
        with open(LIVE_BENCHMARKS_PATH, "w", encoding="utf-8") as f:
            json.dump(_live_market_benchmarks, f, indent=2)

    get_cached_market_benchmark.cache_clear()
    return {"status": "synced", "materials_updated": list(updated.keys()), "count": len(updated)}


@lru_cache(maxsize=32)
def _compute_raw_prophet_forecast(material: str) -> tuple[float, float | None, float | None, float]:
    """Return cached (next_week_yhat, yhat_lower, yhat_upper, anchor_price) from Prophet/SARIMAX."""
    model_type, model_obj = model_trend_dict[material]
    anchor_price = float(config.MATERIAL_OCT2026_ANCHOR_PRICE.get(material, 0.0))

    if model_type == "prophet":
        future = model_obj.make_future_dataframe(periods=1, freq="W-MON")
        extra_regressors = getattr(model_obj, "extra_regressors", {})
        if "diesel_price_pkr" in extra_regressors:
            future["diesel_price_pkr"] = getattr(model_obj, "_last_diesel_pkr", 396.20)
        if "usd_pkr" in extra_regressors:
            future["usd_pkr"] = getattr(model_obj, "_last_usd_pkr", 278.50)

        forecast = model_obj.predict(future)
        last_row = forecast.iloc[-1]
        next_price = float(last_row["yhat"])
        yhat_lower = float(last_row["yhat_lower"])
        yhat_upper = float(last_row["yhat_upper"])
        if len(forecast) >= 2:
            anchor_price = float(forecast["yhat"].iloc[-2])
        return next_price, yhat_lower, yhat_upper, anchor_price

    next_date = datetime.now() + timedelta(days=7)
    is_monsoon = 1.0 if next_date.month in config.MONSOON_MONTHS else 0.0
    forecast = model_obj.forecast(steps=1, exog=[[is_monsoon, 396.20 / 300.0, 278.50 / 250.0]])
    next_price = float(forecast.iloc[0]) if hasattr(forecast, "iloc") else float(forecast[0])
    return next_price, next_price * 0.98, next_price * 1.02, anchor_price


@app.get("/api/v1/forecast-trend/{material}", response_model=TrendResponse)
def forecast_trend(material: str) -> TrendResponse:
    if material not in model_trend_dict:
        raise HTTPException(status_code=404, detail=f"No trend model for material '{material}'")

    try:
        raw_next, raw_low, raw_high, model_anchor = _compute_raw_prophet_forecast(material)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    pct_delta = ((raw_next - model_anchor) / model_anchor) if model_anchor > 0 else 0.0

    with _live_benchmarks_lock:
        live_entry = _live_market_benchmarks.get(material)

    if live_entry and live_entry.get("live_price", 0) > 0:
        live_base = float(live_entry["live_price"])
        scale = live_base / model_anchor if model_anchor > 0 else 1.0
        next_price = live_base * (1.0 + pct_delta)
        yhat_lower = raw_low * scale if raw_low is not None else None
        yhat_upper = raw_high * scale if raw_high is not None else None
        current_baseline = live_base
        source = str(live_entry.get("source", "live_market_rate"))
    else:
        next_price = raw_next
        yhat_lower = raw_low
        yhat_upper = raw_high
        current_baseline = model_anchor if model_anchor > 0 else raw_next
        source = "prophet_baseline"

    expected_change_pct = round(pct_delta * 100.0, 2)
    signal: Literal["BUY_NOW", "HOLD_ORDER", "STABLE"] = (
        "BUY_NOW" if expected_change_pct >= 0.5 else "HOLD_ORDER" if expected_change_pct <= -0.5 else "STABLE"
    )

    return TrendResponse(
        material=material,
        predicted_next_week_price=round(next_price, 2),
        yhat_lower=round(yhat_lower, 2) if yhat_lower is not None else None,
        yhat_upper=round(yhat_upper, 2) if yhat_upper is not None else None,
        current_baseline_price=round(current_baseline, 2),
        expected_change_pct=expected_change_pct,
        signal=signal,
        benchmark_source=source,
    )


@lru_cache(maxsize=32)
def get_cached_market_benchmark(material: str) -> float:
    """Caches the anchored forecast so requests don't recompute Prophet."""
    try:
        res = forecast_trend(material)
        return res.predicted_next_week_price
    except Exception as e:
        logger.error(f"Trend forecast failed for {material}: {e}")
        return 0.0

# ---------------------------------------------------------------------------
# 9. Smart recommendation (live, raw, and cached variants)
# ---------------------------------------------------------------------------
def _resolve_override_benchmarks(raw_overrides: dict[str, float] | None) -> dict[str, float]:
    resolved: dict[str, float] = {}
    if not raw_overrides:
        return resolved
    for k, v in raw_overrides.items():
        if v is None or v <= 0:
            continue
        mat = _resolve_benchmark_material(k)
        if mat:
            resolved[mat] = float(v)
    return resolved


def _score_and_rank(
    cand_dicts: List[dict],
    trust_probs: List[float],
    benchmark_overrides: dict[str, float] | None = None,
    trust_meta: list[dict] | None = None,
) -> RecommendResponse:
    """Shared vectorized scoring/ranking logic across live, raw, and cached endpoints.

    Uses XGBoost freight + deterministic material subtotal, benchmarks each
    candidate against its own material's live/forecasted rate, and attaches
    structured score breakdowns and drivers.
    """
    if not cand_dicts:
        return RecommendResponse(recommendations=[])

    overrides = _resolve_override_benchmarks(benchmark_overrides)
    predicted_freights = _predict_freight_batch(cand_dicts)

    w_cost = config.RECOMMENDATION_WEIGHTS["w1_cost"]
    w_trust = config.RECOMMENDATION_WEIGHTS["w2_trust"]
    w_trend = config.RECOMMENDATION_WEIGHTS["w3_trend"]

    results = []
    for i, c in enumerate(cand_dicts):
        material = c["material"]
        if material in overrides:
            benchmark = overrides[material]
        else:
            market_benchmark = get_cached_market_benchmark(material)
            benchmark = market_benchmark if market_benchmark > 0 else float(c["base_material_price"])

        material_subtotal = float(c["base_material_price"]) * float(c["quantity"])
        distance_km = float(c.get("distance_km", 15.0))
        estimated_freight = predicted_freights[i]
        urgency_markup = material_subtotal * config.URGENCY_MARKUP_FRAC.get(c.get("urgency", "standard"), 0.0)
        landed_cost = material_subtotal + urgency_markup + estimated_freight

        trust_score = float(trust_probs[i])
        expected_market_cost = (benchmark * float(c["quantity"])) + urgency_markup + estimated_freight
        cost_ratio = (expected_market_cost / landed_cost) if landed_cost > 0 else 0.0
        cost_score = min(max(cost_ratio, 0.0), 1.15) / 1.15

        price_ratio = float(c["base_material_price"]) / benchmark
        vs_market_pct = ((float(c["base_material_price"]) - benchmark) / benchmark) * 100.0
        warnings: list[str] = []

        if price_ratio > 1.0:
            trend_score = 1.0 / price_ratio
            if price_ratio > 1.15:
                warnings.append(f"{vs_market_pct:.0f}% above market benchmark")
        elif price_ratio < 0.80:
            trend_score = max(0.1, price_ratio * 0.5)
            warnings.append(
                f"{abs(vs_market_pct):.0f}% below market benchmark ({benchmark:,.0f} PKR) — verify grade & unit"
            )
        else:
            trend_score = 1.0

        meta = trust_meta[i] if trust_meta and i < len(trust_meta) else {}
        is_cold_start = bool(meta.get("is_cold_start", c.get("is_cold_start", False)))
        trust_drivers = list(meta.get("trust_drivers", c.get("trust_drivers", [])))
        if is_cold_start and not any("new supplier" in w.lower() for w in warnings):
            warnings.append("New supplier — limited order history")

        composite_score = round(
            (w_cost * cost_score) + (w_trust * trust_score) + (w_trend * trend_score),
            4,
        )

        results.append({
            "ref": c["ref"],
            "supplier_id": c["supplier_id"],
            "company_name": c["company_name"],
            "material": material,
            "landed_cost": round(landed_cost, 2),
            "material_subtotal": round(material_subtotal, 2),
            "estimated_freight": round(estimated_freight, 2),
            "market_benchmark": round(benchmark, 2),
            "vs_market_pct": round(vs_market_pct, 1),
            "distance_km": round(distance_km, 1),
            "trust_score": round(trust_score, 4),
            "trend_score": round(trend_score, 4),
            "cost_score": round(cost_score, 4),
            "composite_score": composite_score,
            "is_cold_start": is_cold_start,
            "trust_drivers": trust_drivers,
            "score_breakdown": {
                "cost_score": round(cost_score, 4),
                "trust_score": round(trust_score, 4),
                "trend_score": round(trend_score, 4),
            },
            "warnings": warnings,
        })

    results.sort(key=lambda x: x["composite_score"], reverse=True)

    min_landed_by_mat: dict[str, float] = {}
    for r in results:
        m = r["material"]
        if m not in min_landed_by_mat or r["landed_cost"] < min_landed_by_mat[m]:
            min_landed_by_mat[m] = r["landed_cost"]
    max_trust = max((r["trust_score"] for r in results), default=0.0)

    for i, r in enumerate(results):
        r["smart_rank"] = i + 1
        if r["warnings"]:
            r["reason"] = r["warnings"][0]
        elif r["landed_cost"] == min_landed_by_mat[r["material"]] and r["vs_market_pct"] <= -1.0:
            r["reason"] = f"Lowest delivered cost ({abs(r['vs_market_pct']):.1f}% below market)"
        elif r["landed_cost"] == min_landed_by_mat[r["material"]]:
            r["reason"] = "Lowest delivered cost"
        elif r["trust_score"] == max_trust and r["trust_score"] >= 0.75:
            r["reason"] = "Highest reliability score"
        elif r["vs_market_pct"] <= -2.0:
            r["reason"] = f"{abs(r['vs_market_pct']):.1f}% below market forecast"
        else:
            r["reason"] = "Best overall cost & trust balance"

    return RecommendResponse(recommendations=[RecommendationItem(**r) for r in results])


def _rank_candidates(
    candidates: List[Candidate],
    benchmark_overrides: dict[str, float] | None = None,
) -> RecommendResponse:
    if not candidates:
        return RecommendResponse(recommendations=[])

    cand_dicts = [cand.model_dump() for cand in candidates]
    trust_scored = _score_suppliers_internal(cand_dicts)
    trust_probs = [float(r["trust_score"]) for r in trust_scored]
    return _score_and_rank(
        cand_dicts,
        trust_probs,
        benchmark_overrides=benchmark_overrides,
        trust_meta=trust_scored,
    )


@app.post("/api/v1/smart-recommendation", response_model=RecommendResponse)
def smart_recommendation(req: RecommendRequest) -> RecommendResponse:
    """Rank competing suppliers using a composite cost/trust/trend score."""
    return _rank_candidates(req.candidates, benchmark_overrides=req.market_benchmarks)


@app.post("/api/v1/smart-recommendation-raw", response_model=RecommendResponse)
def smart_recommendation_raw(req: RawRecommendRequest) -> RecommendResponse:
    """Same as /smart-recommendation, but accepts Prisma-shaped fields."""
    try:
        candidates = [_adapt_candidate(c) for c in req.candidates]
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return _rank_candidates(candidates, benchmark_overrides=req.market_benchmarks)


@app.post("/api/v1/smart-recommendation-cached", response_model=RecommendResponse)
def smart_recommendation_cached(req: CachedRecommendRequest) -> RecommendResponse:
    """Same composite ranking, but trust_score comes from the caller
    (SupplierProfile.trustScore, refreshed nightly) and freight runs vectorized."""
    try:
        candidates = [_adapt_cached_candidate(c) for c in req.candidates]
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    trust_probs = [float(c["trust_score"]) for c in candidates]
    return _score_and_rank(
        candidates,
        trust_probs,
        benchmark_overrides=req.market_benchmarks,
    )