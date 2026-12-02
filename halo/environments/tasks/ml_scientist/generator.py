"""Deterministic synthetic tabular ML competition generator and real-world manifest loader.

Strictly uses Python stdlib + NumPy/SciPy/Pandas (never imports scikit-learn, LightGBM, XGBoost, or CatBoost).
Real default 5-fold LightGBM baselines execute strictly inside an external sandbox subprocess.
"""

import hashlib
import io
import json
import math
import os
import secrets
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from halo.env import env_str
from halo.environments.tasks.ml_scientist.metrics import (
    HIGHER_IS_BETTER,
    evaluate_metric,
    get_metric_spec,
    validate_reward_anchors,
)

DEFAULT_BASELINE_PYTHON = "/home/keith/venvs/ml_sandbox/bin/python"

# Per-process secret grader salt unless pinned via HALO_ML_GRADER_SALT (keeps group siblings identical while
# preventing an agent from regenerating y_test from visible task metadata).
_PROCESS_GRADER_SALT: str = env_str("HALO_ML_GRADER_SALT") or secrets.token_hex(16)

_baseline_cache_lock = threading.Lock()
_baseline_cache: dict[tuple[Any, ...], tuple[float, str]] = {}

ALL_CHALLENGES: tuple[str, ...] = (
    "chronological_drift",
    "entity_group_leakage",
    "train_only_leakage_decoy",
    "mnar_missingness",
    "nonlinear_ratios_interactions",
    "high_cardinality_categoricals",
    "heavy_tailed_skewed_target",
    "severe_class_imbalance",
    "multi_table_temporal_joins",
    "adversarial_noise_decoys",
    "dirty_formatting",
    "hybrid_linear_nonlinear",
)

TIER1_CHALLENGES: tuple[str, ...] = (
    "mnar_missingness",
    "nonlinear_ratios_interactions",
    "high_cardinality_categoricals",
    "heavy_tailed_skewed_target",
    "adversarial_noise_decoys",
    "dirty_formatting",
)

HARD_STRUCTURAL_CHALLENGES: tuple[str, ...] = (
    "chronological_drift",
    "entity_group_leakage",
    "train_only_leakage_decoy",
    "severe_class_imbalance",
    "multi_table_temporal_joins",
    "hybrid_linear_nonlinear",
)

_NOISE_ADJECTIVES: tuple[str, ...] = (
    "rolling",
    "weighted",
    "adjusted",
    "normalized",
    "trailing",
    "median",
    "peak",
    "composite",
    "lagged",
    "smoothed",
    "empirical",
    "residual",
    "marginal",
    "effective",
    "calibrated",
    "regional",
    "quarterly",
    "historical",
    "net",
    "gross",
)

_NOISE_NOUNS: tuple[str, ...] = (
    "index",
    "factor",
    "ratio",
    "score",
    "spread",
    "rate",
    "delta",
    "intensity",
    "balance",
    "level",
    "metric",
    "drift",
    "variance",
    "density",
    "margin",
    "exposure",
    "band",
    "slope",
    "offset",
    "capacity",
)


@dataclass(frozen=True)
class DomainSkin:
    """Realistic business or scientific domain metadata for a tabular competition."""

    domain_id: str
    title: str
    scenario: str
    id_col: str
    entity_col: str
    date_col: str
    binary_target_col: str
    regression_target_col: str
    binary_target_desc: str
    regression_target_desc: str
    preferred_tasks: tuple[str, ...]
    numeric_names: tuple[str, ...]
    ratio_names: tuple[str, str, str]
    segment_col: str
    channel_col: str
    segment_values: tuple[str, ...]
    channel_values: tuple[str, ...]
    high_card_cols: tuple[str, str]
    decoy_col: str
    noise_domain_terms: tuple[str, ...]
    event_types: tuple[str, ...]
    event_amount_col: str
    event_flag_col: str


DOMAIN_SKINS: tuple[DomainSkin, ...] = (
    DomainSkin(
        domain_id="credit_risk",
        title="Consumer Credit Risk Modeling",
        scenario="A regional lending institution wants to predict borrower credit risk from underwriting applications.",
        id_col="application_id",
        entity_col="borrower_id",
        date_col="application_date",
        binary_target_col="default_90d",
        regression_target_col="loss_given_default_usd",
        binary_target_desc="whether the loan enters 90-day delinquency within 12 months (0 or 1)",
        regression_target_desc="realized credit loss amount in USD",
        preferred_tasks=("binary", "regression"),
        numeric_names=(
            "annual_income",
            "debt_to_income",
            "credit_utilization",
            "bureau_score",
            "tenure_months",
            "open_credit_lines",
            "inquiries_6m",
            "revolving_balance",
            "payment_history_idx",
            "collateral_ratio",
        ),
        ratio_names=("stated_monthly_income", "monthly_debt_payment", "credit_limit_amount"),
        segment_col="loan_purpose",
        channel_col="origination_channel",
        segment_values=("mortgage", "auto", "debt_consolidation", "small_business", "personal"),
        channel_values=("branch", "online_direct", "broker", "partner_api"),
        high_card_cols=("zip_prefix", "employer_code"),
        decoy_col="post_settlement_audit_idx",
        noise_domain_terms=("underwriting", "portfolio", "lien", "escrow", "bureau", "amortization"),
        event_types=("payment", "late_notice", "credit_pull", "limit_change"),
        event_amount_col="tx_amount",
        event_flag_col="is_past_due",
    ),
    DomainSkin(
        domain_id="customer_churn",
        title="Subscription Retention & Churn Forecasting",
        scenario="A SaaS platform aims to forecast account attrition and revenue retention across business accounts.",
        id_col="snapshot_id",
        entity_col="account_id",
        date_col="snapshot_date",
        binary_target_col="churned_60d",
        regression_target_col="net_revenue_at_risk",
        binary_target_desc="whether the account cancels within 60 days (0 or 1)",
        regression_target_desc="contracted revenue lost over the next quarter",
        preferred_tasks=("binary", "regression"),
        numeric_names=(
            "monthly_recurring_rev",
            "active_seat_ratio",
            "weekly_logins",
            "support_ticket_count",
            "nps_survey_score",
            "contract_months_left",
            "api_calls_thousands",
            "onboarding_completion",
            "feature_adoption_idx",
            "billing_disputes",
        ),
        ratio_names=("purchased_seats", "active_seats", "days_since_onboarding"),
        segment_col="plan_tier",
        channel_col="acquisition_source",
        segment_values=("starter", "growth", "business", "enterprise", "custom"),
        channel_values=("self_serve", "outbound_sales", "partner", "inbound_web"),
        high_card_cols=("industry_naics", "account_manager_tag"),
        decoy_col="offboarding_exit_code",
        noise_domain_terms=("workspace", "tenant", "cohort", "retention", "engagement", "quota"),
        event_types=("login_burst", "ticket_opened", "plan_downgrade", "invoice_paid"),
        event_amount_col="usage_units",
        event_flag_col="is_escalated",
    ),
    DomainSkin(
        domain_id="fraud_detection",
        title="Payment Transaction Fraud Detection",
        scenario="A payment processor needs to detect fraudulent authorizations in real time from transaction signals.",
        id_col="transaction_id",
        entity_col="cardholder_id",
        date_col="transaction_date",
        binary_target_col="is_fraud",
        regression_target_col="chargeback_exposure_usd",
        binary_target_desc="whether the transaction is confirmed fraudulent (0 or 1)",
        regression_target_desc="disputed transaction exposure in USD",
        preferred_tasks=("binary",),
        numeric_names=(
            "auth_amount",
            "distance_from_home_km",
            "velocity_1h",
            "device_trust_score",
            "ip_reputation_idx",
            "card_age_days",
            "merchant_risk_score",
            "avs_match_score",
            "night_hour_sin",
            "cross_border_intensity",
        ),
        ratio_names=("current_ticket_usd", "card_avg_ticket_usd", "seconds_since_prev_tx"),
        segment_col="merchant_category",
        channel_col="entry_mode",
        segment_values=("electronics", "travel", "grocery", "digital_goods", "hospitality"),
        channel_values=("chip", "contactless", "card_not_present", "mobile_wallet"),
        high_card_cols=("merchant_terminal_id", "bin_issuer_code"),
        decoy_col="chargeback_resolution_flag",
        noise_domain_terms=("issuer", "gateway", "terminal", "token", "network", "settlement"),
        event_types=("auth_ok", "auth_declined", "pin_retry", "address_change"),
        event_amount_col="event_usd",
        event_flag_col="is_declined",
    ),
    DomainSkin(
        domain_id="supply_chain",
        title="Global Logistics Delay & Cost Prediction",
        scenario="A freight network forecasts shipment delays and landed delivery costs across multi-leg lanes.",
        id_col="shipment_id",
        entity_col="supplier_id",
        date_col="dispatch_date",
        binary_target_col="delayed_sla",
        regression_target_col="freight_cost_usd",
        binary_target_desc="whether the shipment misses its delivery SLA (0 or 1)",
        regression_target_desc="total landed freight and demurrage cost in USD",
        preferred_tasks=("regression", "binary"),
        numeric_names=(
            "shipment_weight_kg",
            "route_distance_km",
            "port_congestion_idx",
            "customs_complexity",
            "carrier_reliability",
            "weather_severity_idx",
            "container_fill_pct",
            "warehouse_backlog",
            "fuel_index",
            "lead_time_promised_d",
        ),
        ratio_names=("cargo_volume_cbm", "allocated_capacity_cbm", "transit_stops"),
        segment_col="cargo_class",
        channel_col="transport_mode",
        segment_values=("perishable", "industrial", "pharma", "apparel", "electronics"),
        channel_values=("ocean", "air", "rail", "trucking"),
        high_card_cols=("origin_port_code", "dest_lane_code"),
        decoy_col="post_delivery_claim_score",
        noise_domain_terms=("corridor", "vessel", "manifest", "dock", "depot", "transit"),
        event_types=("departed_hub", "customs_hold", "rerouted", "inspected"),
        event_amount_col="handling_fee",
        event_flag_col="is_exception",
    ),
    DomainSkin(
        domain_id="clinical_triage",
        title="Emergency Department Clinical Triage",
        scenario="A hospital network predicts ICU escalation risk and hospital length of stay at intake.",
        id_col="encounter_id",
        entity_col="patient_id",
        date_col="admission_date",
        binary_target_col="icu_transfer_48h",
        regression_target_col="length_of_stay_hours",
        binary_target_desc="whether the patient requires ICU transfer within 48 hours (0 or 1)",
        regression_target_desc="total inpatient length of stay in hours",
        preferred_tasks=("binary", "regression"),
        numeric_names=(
            "heart_rate_bpm",
            "systolic_bp",
            "spo2_pct",
            "lactate_mmol",
            "wbc_count",
            "creatinine_mg_dl",
            "patient_age_years",
            "respiratory_rate",
            "comorbidity_index",
            "temperature_c",
        ),
        ratio_names=("bun_level", "creatinine_baseline", "triage_wait_minutes"),
        segment_col="chief_complaint",
        channel_col="arrival_mode",
        segment_values=("cardiac", "respiratory", "trauma", "neurologic", "sepsis_screen"),
        channel_values=("ambulance", "walk_in", "transfer", "air_evac"),
        high_card_cols=("icd_subcode", "attending_unit_code"),
        decoy_col="discharge_coding_severity",
        noise_domain_terms=("panel", "intake", "ward", "vital", "chart", "clinical"),
        event_types=("vital_check", "lab_draw", "med_admin", "consult_order"),
        event_amount_col="obs_magnitude",
        event_flag_col="is_critical_alert",
    ),
    DomainSkin(
        domain_id="predictive_maintenance",
        title="Industrial Equipment Failure Prediction",
        scenario="A manufacturing operator predicts imminent turbine faults and maintenance repair cost from telemetry.",
        id_col="inspection_id",
        entity_col="asset_id",
        date_col="inspection_date",
        binary_target_col="failure_14d",
        regression_target_col="repair_cost_usd",
        binary_target_desc="whether the asset suffers an unscheduled breakdown within 14 days (0 or 1)",
        regression_target_desc="total corrective maintenance cost in USD",
        preferred_tasks=("binary", "regression"),
        numeric_names=(
            "vibration_rms",
            "bearing_temp_c",
            "oil_pressure_bar",
            "rotor_rpm",
            "operating_hours_k",
            "ambient_humidity_pct",
            "acoustic_db",
            "voltage_ripple",
            "load_factor_pct",
            "days_since_overhaul",
        ),
        ratio_names=("peak_torque_nm", "rated_torque_nm", "thermal_cycles"),
        segment_col="equipment_family",
        channel_col="plant_zone",
        segment_values=("compressor", "turbine", "pump", "gearbox", "generator"),
        channel_values=("zone_north", "zone_south", "zone_offshore", "zone_east"),
        high_card_cols=("component_lot_id", "firmware_build_tag"),
        decoy_col="post_teardown_fault_idx",
        noise_domain_terms=("stator", "coolant", "harmonic", "bus", "spindle", "intake"),
        event_types=("temp_spike", "vibration_warn", "lubrication", "trip_reset"),
        event_amount_col="sensor_peak",
        event_flag_col="is_fault_code",
    ),
    DomainSkin(
        domain_id="ad_ctr",
        title="Digital Advertising Conversion & Revenue Modeling",
        scenario="An ad exchange predicts user click/conversion propensity and expected eCPM value per impression.",
        id_col="impression_id",
        entity_col="user_cohort_id",
        date_col="impression_date",
        binary_target_col="is_conversion",
        regression_target_col="attributed_value_usd",
        binary_target_desc="whether the ad impression converts within 24 hours (0 or 1)",
        regression_target_desc="attributed conversion revenue in USD",
        preferred_tasks=("binary",),
        numeric_names=(
            "bid_floor_cpm",
            "viewability_score",
            "page_scroll_depth",
            "creative_ctr_prior",
            "session_depth",
            "latency_ms",
            "user_recency_hours",
            "contextual_relevance",
            "ad_slot_height_px",
            "freq_cap_remaining",
        ),
        ratio_names=("historical_clicks", "historical_impressions", "campaign_age_days"),
        segment_col="vertical_group",
        channel_col="device_type",
        segment_values=("retail", "fintech", "gaming", "travel", "automotive"),
        channel_values=("mobile_app", "mobile_web", "desktop", "connected_tv"),
        high_card_cols=("publisher_domain_hash", "creative_sku_id"),
        decoy_col="post_click_attribution_tag",
        noise_domain_terms=("auction", "slot", "pacing", "audience", "placement", "render"),
        event_types=("impression", "click", "landing_view", "cart_add"),
        event_amount_col="bid_micros",
        event_flag_col="is_engaged",
    ),
    DomainSkin(
        domain_id="dynamic_pricing",
        title="Marketplace Listing Value & Demand Forecasting",
        scenario="An online marketplace estimates realized transaction price and fast-sale probability for listings.",
        id_col="listing_id",
        entity_col="seller_id",
        date_col="listing_date",
        binary_target_col="sold_within_7d",
        regression_target_col="final_sale_price_usd",
        binary_target_desc="whether the listing sells within 7 days (0 or 1)",
        regression_target_desc="final realized sale price in USD",
        preferred_tasks=("regression", "binary"),
        numeric_names=(
            "list_price_index",
            "item_condition_score",
            "photo_quality_idx",
            "seller_rating",
            "competitor_supply",
            "search_demand_idx",
            "shipping_cost_est",
            "title_specificity",
            "warranty_months",
            "age_months",
        ),
        ratio_names=("seller_ask_usd", "category_median_usd", "views_first_24h"),
        segment_col="product_category",
        channel_col="fulfillment_type",
        segment_values=("electronics", "collectibles", "home_goods", "sports", "watches"),
        channel_values=("marketplace_fulfilled", "seller_ship", "local_pickup", "express_hub"),
        high_card_cols=("brand_model_code", "metro_area_code"),
        decoy_col="post_sale_escrow_fee_idx",
        noise_domain_terms=("catalog", "storefront", "bidder", "merch", "listing", "market"),
        event_types=("price_drop", "buyer_offer", "watchlist_add", "relist"),
        event_amount_col="offer_delta",
        event_flag_col="is_hot_bid",
    ),
)


@dataclass
class CompetitionSpec:
    """Complete specification of one ML competition episode (``y_test`` stays host-only)."""

    task_id: str
    problem_md: str
    metric_name: str
    higher_is_better: bool
    id_col: str
    target_col: str
    challenges: list[str]
    files: dict[str, str]
    y_test: np.ndarray
    test_ids: np.ndarray
    s_dummy: float
    s_base: float
    s_ceiling: float
    domain: str = ""
    tier: int = 2
    task_type: str = "binary"
    class_labels: tuple[int, ...] | None = None
    submission_columns: tuple[str, ...] | None = None
    baseline_kind: str = "lgbm_5fold"
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def _derive_keyed_rng(salt: str, purpose: str, seed: int, tier: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{salt}|{purpose}|{seed}|{tier}".encode()).digest()
    seed_int = int.from_bytes(digest, "big")
    return np.random.default_rng(seed_int)


def _opaque_task_id(salt: str, seed: int, tier: int, domain_id: str, challenges: Sequence[str]) -> str:
    payload = f"{salt}|opaque_id|{seed}|{tier}|{domain_id}|{','.join(challenges)}"
    return f"mltask_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:12]}"


def _zscore_train(x: np.ndarray, n_train: int) -> np.ndarray:
    """Standardize array strictly using train-split mean and std (zero test leakage)."""
    arr = np.asarray(x, dtype=np.float64)
    tr = arr[:n_train]
    mu = float(np.mean(tr))
    std = float(np.std(tr))
    if std < 1e-12:
        return np.zeros_like(arr)
    return (arr - mu) / std


def _solve_logistic_intercept(logits_no_bias: np.ndarray, target_rate: float) -> float:
    def residual(bias: float) -> float:
        return float(np.mean(expit(logits_no_bias + bias))) - target_rate

    return float(brentq(residual, -25.0, 25.0, xtol=1e-6))


def _sample_challenges(rng: np.random.Generator, tier: int) -> list[str]:
    if tier not in (1, 2, 3):
        raise ValueError(f"tier must be 1, 2, or 3, got {tier}")

    if tier == 1:
        count = int(rng.integers(1, 3))
        chosen = list(rng.choice(list(TIER1_CHALLENGES), size=count, replace=False))
    elif tier == 2:
        count = int(rng.integers(2, 4))
        chosen = list(rng.choice(list(ALL_CHALLENGES), size=count, replace=False))
    else:
        count = int(rng.integers(3, 5))
        first = str(rng.choice(HARD_STRUCTURAL_CHALLENGES))
        remaining = [c for c in ALL_CHALLENGES if c != first]
        rest = list(rng.choice(remaining, size=count - 1, replace=False))
        chosen = [first, *rest]

    if "heavy_tailed_skewed_target" in chosen and "severe_class_imbalance" in chosen:
        drop = "severe_class_imbalance" if rng.random() < 0.5 else "heavy_tailed_skewed_target"
        chosen = [c for c in chosen if c != drop]
        candidates = [
            c
            for c in ALL_CHALLENGES
            if c not in chosen and c not in ("heavy_tailed_skewed_target", "severe_class_imbalance")
        ]
        chosen.append(str(rng.choice(candidates)))
    return [str(c) for c in chosen]


def _validate_challenges(challenges: Sequence[str]) -> list[str]:
    unique = list(dict.fromkeys(challenges))
    unknown = [c for c in unique if c not in ALL_CHALLENGES]
    if unknown:
        raise ValueError(f"Unknown challenges {unknown}; expected subset of {list(ALL_CHALLENGES)}")
    if "heavy_tailed_skewed_target" in unique and "severe_class_imbalance" in unique:
        raise ValueError("heavy_tailed_skewed_target and severe_class_imbalance cannot both be active")
    return unique


def _choose_task_and_metric(
    rng: np.random.Generator,
    skin: DomainSkin,
    challenges: list[str],
    metric_override: str | None = None,
) -> tuple[str, str]:
    if metric_override is not None:
        spec = get_metric_spec(metric_override)
        if "heavy_tailed_skewed_target" in challenges and spec.task_type != "regression":
            raise ValueError(
                f"Incompatible override: challenge 'heavy_tailed_skewed_target' requires a regression metric "
                f"(rmse or rmsle), got {metric_override!r}"
            )
        if "severe_class_imbalance" in challenges and spec.name not in ("pr_auc", "macro_f1"):
            raise ValueError(
                f"Incompatible override: challenge 'severe_class_imbalance' requires 'pr_auc' or 'macro_f1', "
                f"got {metric_override!r}"
            )
        return spec.task_type, spec.name

    if "heavy_tailed_skewed_target" in challenges:
        return "regression", "rmsle"
    if "severe_class_imbalance" in challenges:
        return "binary", str(rng.choice(["pr_auc", "macro_f1"]))

    task_type = str(rng.choice(list(skin.preferred_tasks)))
    if task_type == "binary":
        metric = str(rng.choice(["roc_auc", "roc_auc", "log_loss", "pr_auc", "macro_f1"]))
    else:
        metric = str(rng.choice(["rmse", "rmse", "rmsle"]))
    return task_type, metric


def _format_dirty_dates(dates: list[date], rng: np.random.Generator) -> list[str]:
    formats = ("%Y-%m-%d", "%m/%d/%Y", "%d-%b-%Y")
    choices = rng.integers(0, len(formats), size=len(dates))
    return [dt.strftime(formats[int(fmt_idx)]) for dt, fmt_idx in zip(dates, choices, strict=True)]


def _format_currency_column(values: np.ndarray, rng: np.random.Generator) -> list[str]:
    miss = rng.random(values.size) < 0.05
    out: list[str] = []
    for val, is_miss in zip(values, miss, strict=True):
        if is_miss or not np.isfinite(val):
            out.append("N/A" if rng.random() < 0.6 else "")
        else:
            prefix = " $" if rng.random() < 0.35 else "$"
            out.append(f"{prefix}{val:,.2f}")
    return out


def _format_percent_column(values: np.ndarray, rng: np.random.Generator) -> list[str]:
    miss = rng.random(values.size) < 0.05
    out: list[str] = []
    for val, is_miss in zip(values, miss, strict=True):
        if is_miss or not np.isfinite(val):
            out.append("--" if rng.random() < 0.5 else "N/A")
        else:
            out.append(f"{val:.2f}%")
    return out


def _sample_plausible_noise_names(
    rng: np.random.Generator,
    skin: DomainSkin,
    n_noise: int,
    existing: set[str],
) -> list[str]:
    """Generate randomized domain-plausible feature names (no predictable sequential noise prefixes)."""
    candidates: list[str] = []
    for adj in _NOISE_ADJECTIVES:
        for term in skin.noise_domain_terms:
            for noun in _NOISE_NOUNS:
                name = f"{adj}_{term}_{noun}"
                if name not in existing:
                    candidates.append(name)
    perm = rng.permutation(len(candidates))
    return [candidates[int(idx)] for idx in perm[:n_noise]]


def _fit_predict_numpy_proxy_gbdt(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    X_test_df: pd.DataFrame,
    task_type: str,
    n_trees: int = 20,
    max_depth: int = 2,
    learning_rate: float = 0.15,
    l2_reg: float = 5.0,
    n_bins: int = 16,
) -> np.ndarray:
    """Pure-NumPy naive histogram-GBDT proxy fallback used ONLY when no external ML sandbox is available."""
    num_cols = [c for c in X_train_df.columns if pd.api.types.is_numeric_dtype(X_train_df[c])]
    if not num_cols:
        return np.full(len(X_test_df), float(np.mean(y_train)), dtype=np.float64)

    X_tr = X_train_df[num_cols].to_numpy(dtype=np.float64, copy=True)
    X_te = X_test_df[num_cols].to_numpy(dtype=np.float64, copy=True)

    col_means = np.nanmean(np.where(np.isfinite(X_tr), X_tr, np.nan), axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    bad_tr = ~np.isfinite(X_tr)
    if np.any(bad_tr):
        X_tr[bad_tr] = np.take(col_means, np.where(bad_tr)[1])
    bad_te = ~np.isfinite(X_te)
    if np.any(bad_te):
        X_te[bad_te] = np.take(col_means, np.where(bad_te)[1])

    n_train, n_feats = X_tr.shape
    n_test = X_te.shape[0]
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    B_tr = np.empty((n_train, n_feats), dtype=np.int32)
    B_te = np.empty((n_test, n_feats), dtype=np.int32)
    for j in range(n_feats):
        edges = np.unique(np.quantile(X_tr[:, j], quantiles))
        if edges.size == 0:
            B_tr[:, j] = 0
            B_te[:, j] = 0
        else:
            B_tr[:, j] = np.searchsorted(edges, X_tr[:, j], side="right")
            B_te[:, j] = np.searchsorted(edges, X_te[:, j], side="right")

    y_tr = np.asarray(y_train, dtype=np.float64)
    if task_type == "binary":
        p0 = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
        init = math.log(p0 / (1.0 - p0))
    else:
        init = float(np.mean(y_tr))

    pred_tr = np.full(n_train, init, dtype=np.float64)
    pred_te = np.full(n_test, init, dtype=np.float64)
    max_bins = n_bins + 1

    def best_split(idx: np.ndarray, g: np.ndarray, h: np.ndarray) -> tuple[int, int, float]:
        g_sub = g[idx]
        h_sub = h[idx]
        total_g = float(np.sum(g_sub))
        total_h = float(np.sum(h_sub))
        parent_gain = (total_g * total_g) / (total_h + l2_reg)
        best_feat = -1
        best_thr = -1
        best_gain = 1e-7
        for j in range(n_feats):
            bins = B_tr[idx, j]
            g_hist = np.bincount(bins, weights=g_sub, minlength=max_bins)
            h_hist = np.bincount(bins, weights=h_sub, minlength=max_bins)
            g_left = np.cumsum(g_hist[:-1])
            h_left = np.cumsum(h_hist[:-1])
            g_right = total_g - g_left
            h_right = total_h - h_left
            valid = (h_left > 1e-4) & (h_right > 1e-4)
            if not np.any(valid):
                continue
            gains = (g_left * g_left) / (h_left + l2_reg) + (g_right * g_right) / (h_right + l2_reg) - parent_gain
            gains = np.where(valid, gains, -1.0)
            thr = int(np.argmax(gains))
            gain = float(gains[thr])
            if gain > best_gain:
                best_gain = gain
                best_feat = j
                best_thr = thr
        return best_feat, best_thr, best_gain

    def fit_node(idx_tr: np.ndarray, idx_te: np.ndarray, g: np.ndarray, h: np.ndarray, depth: int) -> None:
        if depth == 0 or idx_tr.size < 20:
            leaf = -float(np.sum(g[idx_tr])) / (float(np.sum(h[idx_tr])) + l2_reg)
            pred_tr[idx_tr] += learning_rate * leaf
            if idx_te.size:
                pred_te[idx_te] += learning_rate * leaf
            return
        feat, thr, _ = best_split(idx_tr, g, h)
        if feat < 0:
            leaf = -float(np.sum(g[idx_tr])) / (float(np.sum(h[idx_tr])) + l2_reg)
            pred_tr[idx_tr] += learning_rate * leaf
            if idx_te.size:
                pred_te[idx_te] += learning_rate * leaf
            return
        left_tr = idx_tr[B_tr[idx_tr, feat] <= thr]
        right_tr = idx_tr[B_tr[idx_tr, feat] > thr]
        left_te = idx_te[B_te[idx_te, feat] <= thr]
        right_te = idx_te[B_te[idx_te, feat] > thr]
        fit_node(left_tr, left_te, g, h, depth - 1)
        fit_node(right_tr, right_te, g, h, depth - 1)

    all_tr = np.arange(n_train, dtype=np.int32)
    all_te = np.arange(n_test, dtype=np.int32)
    ones = np.ones(n_train, dtype=np.float64)
    for _ in range(n_trees):
        if task_type == "binary":
            probs = expit(np.clip(pred_tr, -30.0, 30.0))
            grad = probs - y_tr
            hess = np.maximum(probs * (1.0 - probs), 1e-4)
        else:
            grad = pred_tr - y_tr
            hess = ones
        fit_node(all_tr, all_te, grad, hess, max_depth)

    if task_type == "binary":
        return expit(np.clip(pred_te, -30.0, 30.0))
    return pred_te


def _compute_dummy_value(metric_name: str, y_train: np.ndarray, task_type: str) -> float | int:
    if metric_name == "macro_f1":
        if task_type == "multiclass":
            vals, counts = np.unique(np.rint(y_train).astype(np.int64), return_counts=True)
            return int(vals[int(np.argmax(counts))])
        return 1 if float(np.mean(y_train)) >= 0.5 else 0
    if task_type == "binary":
        return float(np.clip(np.mean(y_train), 1e-6, 1.0 - 1e-6))
    if metric_name == "rmsle":
        # Consistent log-space dummy across both synthetic and real-world RMSLE tasks.
        return float(np.expm1(np.mean(np.log1p(np.maximum(y_train, 0.0)))))
    return float(np.mean(y_train))


def _compute_dummy_score(
    metric_name: str,
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    task_type: str,
    class_labels: Sequence[int] | None = None,
) -> float:
    if metric_name == "roc_auc":
        return 0.5
    fill = _compute_dummy_value(metric_name, y_train, task_type)
    preds = np.full(y_test.size, float(fill), dtype=np.float64)
    return evaluate_metric(metric_name, y_test, preds, task_type=task_type, class_labels=class_labels)


def _compute_bayes_ceiling(
    metric_name: str,
    y_test: np.ndarray,
    y_bayes_test: np.ndarray,
    outcome_rng: np.random.Generator,
) -> float:
    if metric_name == "macro_f1":
        # Tune oracle threshold on an independent calibration draw from p_true_test (zero y_test leakage).
        y_cal = outcome_rng.binomial(1, np.clip(y_bayes_test, 0.0, 1.0)).astype(np.float64)
        best_thr = 0.5
        best_cal = -1.0
        for thr in np.linspace(0.05, 0.95, 91):
            score_cal = evaluate_metric(
                "macro_f1", y_cal, (y_bayes_test >= thr).astype(np.float64), task_type="binary"
            )
            if score_cal > best_cal:
                best_cal = score_cal
                best_thr = float(thr)
        return float(
            evaluate_metric("macro_f1", y_test, (y_bayes_test >= best_thr).astype(np.float64), task_type="binary")
        )
    return float(evaluate_metric(metric_name, y_test, y_bayes_test))


def _anchor_base_score(
    raw_base: float,
    s_dummy: float,
    s_ceiling: float,
    higher_is_better: bool,
) -> tuple[float, bool]:
    """Keep ``s_base`` strictly inside ``(s_dummy, s_ceiling)`` and report explicitly whether anchoring occurred."""
    sign = 1.0 if higher_is_better else -1.0
    u_dummy = sign * s_dummy
    u_ceil = sign * s_ceiling
    if u_ceil <= u_dummy + 1e-6:
        raise ValueError(f"Degenerate synthetic task ceiling <= dummy ({s_ceiling} vs {s_dummy})")
    gap = u_ceil - u_dummy
    u_raw = sign * raw_base
    u_low = u_dummy + 0.15 * gap
    u_high = u_dummy + 0.85 * gap
    if u_low <= u_raw <= u_high:
        return float(raw_base), False
    u_clamped = min(u_high, max(u_low, u_raw))
    return float(sign * u_clamped), True


def _run_5fold_lgbm_baseline_subprocess(
    train_csv: str,
    test_csv: str,
    id_col: str,
    target_col: str,
    task_type: str,
    metric_name: str,
    y_test: np.ndarray,
    python_executable: str,
    timeout_s: float = 45.0,
) -> float:
    """Run a default 5-fold LightGBM baseline inside an external scrubbed ML sandbox subprocess."""
    script = (
        "import numpy as np, pandas as pd, lightgbm as lgb\n"
        "from sklearn.model_selection import KFold, StratifiedKFold\n"
        "tr = pd.read_csv('train.csv')\n"
        "te = pd.read_csv('test_features.csv')\n"
        f"id_col = {id_col!r}\n"
        f"target_col = {target_col!r}\n"
        f"task_type = {task_type!r}\n"
        f"metric_name = {metric_name!r}\n"
        "y = tr[target_col].to_numpy()\n"
        "num_cols = [c for c in te.columns if c != id_col and pd.api.types.is_numeric_dtype(tr[c])]\n"
        "if not num_cols:\n"
        "    preds = np.full(len(te), float(np.mean(y)), dtype=np.float64)\n"
        "else:\n"
        "    X_tr = tr[num_cols].copy()\n"
        "    X_te = te[num_cols].copy()\n"
        "    preds = np.zeros(len(te), dtype=np.float64)\n"
        "    if task_type == 'binary':\n"
        "        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n"
        "        y_int = y.astype(int)\n"
        "        for tr_i, _ in splitter.split(X_tr, y_int):\n"
        "            m = lgb.LGBMClassifier(n_estimators=100, random_state=42, n_jobs=2, verbose=-1)\n"
        "            m.fit(X_tr.iloc[tr_i], y_int[tr_i])\n"
        "            preds += m.predict_proba(X_te)[:, 1] / 5.0\n"
        "    else:\n"
        "        splitter = KFold(n_splits=5, shuffle=True, random_state=42)\n"
        "        y_flt = y.astype(float)\n"
        "        for tr_i, _ in splitter.split(X_tr):\n"
        "            m = lgb.LGBMRegressor(n_estimators=100, random_state=42, n_jobs=2, verbose=-1)\n"
        "            m.fit(X_tr.iloc[tr_i], y_flt[tr_i])\n"
        "            preds += m.predict(X_te) / 5.0\n"
        "        if metric_name == 'rmsle':\n"
        "            preds = np.maximum(preds, 0.0)\n"
        "np.save('baseline_preds.npy', preds)\n"
    )
    with tempfile.TemporaryDirectory(prefix="halo_ml_lgb5f_") as tmpdir:
        base_dir = Path(tmpdir)
        (base_dir / "train.csv").write_text(train_csv, encoding="utf-8")
        (base_dir / "test_features.csv").write_text(test_csv, encoding="utf-8")
        env = {
            "PATH": f"{Path(python_executable).parent}:/usr/bin:/bin",
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "LOKY_MAX_CPU_COUNT": "2",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONNOUSERSITE": "1",
        }
        proc = subprocess.run(
            [python_executable, "-c", script],
            cwd=tmpdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Sandbox 5-fold LightGBM baseline failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        preds = np.load(base_dir / "baseline_preds.npy")
    return float(evaluate_metric(metric_name, y_test, preds, task_type=task_type))


def _render_problem_md(
    *,
    task_id: str,
    skin: DomainSkin,
    metric_name: str,
    task_type: str,
    target_col: str,
    n_train: int,
    n_test: int,
    n_features: int,
    has_events: bool,
    join_key: str,
) -> str:
    orientation = "higher is better" if HIGHER_IS_BETTER[metric_name] else "lower is better"
    target_desc = skin.binary_target_desc if task_type == "binary" else skin.regression_target_desc
    if metric_name == "macro_f1":
        pred_note = "Submit predicted binary class labels (0 or 1) or probabilities in [0, 1] (thresholded at 0.5)."
    elif task_type == "binary":
        pred_note = "Submit predicted probabilities in [0, 1] for the positive class."
    elif metric_name == "rmsle":
        pred_note = "Submit non-negative (>= 0) continuous numeric predictions matching the target scale."
    else:
        pred_note = "Submit continuous numeric predictions matching the target scale."

    events_line = (
        f"- `data/events.csv`: Auxiliary historical event log linked via `{join_key}` "
        f"(with event timestamps, event types, `{skin.event_amount_col}`, and `{skin.event_flag_col}`).\n"
        if has_events
        else ""
    )

    return (
        f"# {skin.title} (`{task_id}`)\n\n"
        f"## Overview\n"
        f"{skin.scenario}\n\n"
        f"Your goal is to predict `{target_col}` â€” {target_desc}.\n\n"
        f"## Files in Workspace\n"
        f"- `data/train.csv`: Labeled training dataset ({n_train:,} rows, {n_features} feature columns + "
        f"`{skin.id_col}` and `{target_col}`).\n"
        f"- `data/test_features.csv`: Unlabeled test features ({n_test:,} rows, `{skin.id_col}` + feature columns).\n"
        f"{events_line}"
        f"- `data/sample_submission.csv`: Template showing exact required columns (`{skin.id_col}`, `{target_col}`) "
        f"and exact row order ({n_test:,} rows).\n\n"
        f"## Evaluation Metric\n"
        f"- Metric: **`{metric_name}`** ({orientation}).\n"
        f"- {pred_note}\n\n"
        f"## Submission Requirements\n"
        f"Write your final predictions to `submission.csv` in the workspace root with exact columns "
        f"`{skin.id_col},{target_col}` (no extra or missing columns), exact same row count and `{skin.id_col}` "
        f"order as `data/sample_submission.csv`, and no NaN or infinite values. Verify `submission.csv` with "
        f"`run_python` before calling `submit_final`.\n"
    )


def clear_baseline_cache() -> None:
    """Clear the in-memory baseline score cache (useful for isolated tests)."""
    with _baseline_cache_lock:
        _baseline_cache.clear()


def generate_competition(
    seed: int,
    tier: int = 2,
    challenges: Sequence[str] | None = None,
    domain_id: str | None = None,
    metric_name: str | None = None,
    *,
    grader_salt: str | None = None,
    use_sandbox_baseline: bool = True,
    baseline_python: str = DEFAULT_BASELINE_PYTHON,
) -> CompetitionSpec:
    """Deterministically generate a realistic tabular ML competition using a grader-keyed RNG and opaque task ID."""
    salt = grader_salt if grader_salt is not None else (env_str("HALO_ML_GRADER_SALT") or _PROCESS_GRADER_SALT)
    meta_rng = _derive_keyed_rng(salt, "meta", int(seed), int(tier))
    feature_rng = _derive_keyed_rng(salt, "features", int(seed), int(tier))
    outcome_rng = _derive_keyed_rng(salt, "outcome", int(seed), int(tier))

    if domain_id is not None:
        matches = [s for s in DOMAIN_SKINS if s.domain_id == domain_id]
        if not matches:
            raise ValueError(f"Unknown domain_id {domain_id!r}; expected one of {[s.domain_id for s in DOMAIN_SKINS]}")
        skin = matches[0]
    else:
        skin = DOMAIN_SKINS[int(meta_rng.integers(0, len(DOMAIN_SKINS)))]

    active = _validate_challenges(challenges) if challenges is not None else _sample_challenges(meta_rng, tier)
    active_set = set(active)
    task_type, resolved_metric = _choose_task_and_metric(meta_rng, skin, active, metric_override=metric_name)
    higher_is_better = HIGHER_IS_BETTER[resolved_metric]
    target_col = skin.binary_target_col if task_type == "binary" else skin.regression_target_col

    n_train = int(meta_rng.integers(2000, 4001))
    n_test = int(meta_rng.integers(1000, 1501))
    n_total = n_train + n_test

    start_date = date(2023, 1, 1)
    if "chronological_drift" in active_set:
        day_offsets = np.sort(feature_rng.integers(0, 540, size=n_total))
        t_norm = day_offsets / max(float(day_offsets[-1]), 1.0)
    else:
        day_offsets = feature_rng.integers(0, 365, size=n_total)
        t_norm = day_offsets / 365.0

    obs_dates = [start_date + timedelta(days=int(d)) for d in day_offsets]

    n_core = 10
    cov_factor = feature_rng.normal(0.0, 0.25, size=(n_core, 4))
    Z = (
        feature_rng.normal(0.0, 1.0, size=(n_total, n_core))
        + feature_rng.normal(0.0, 1.0, size=(n_total, 4)) @ cov_factor.T
    )
    for j in range(n_core):
        Z[:, j] = _zscore_train(Z[:, j], n_train)

    if "chronological_drift" in active_set:
        ar_factor = np.zeros(n_total, dtype=np.float64)
        eps_ar = feature_rng.normal(0.0, 0.35, size=n_total)
        for i in range(1, n_total):
            ar_factor[i] = 0.92 * ar_factor[i - 1] + eps_ar[i]
        ar_factor = _zscore_train(ar_factor, n_train)
        Z[:, 0] = Z[:, 0] + 0.55 * (t_norm - 0.5)
        Z[:, 1] = Z[:, 1] + 0.40 * np.sin(2.0 * math.pi * t_norm)
    else:
        ar_factor = np.zeros(n_total, dtype=np.float64)

    seg_probs = feature_rng.dirichlet(np.ones(len(skin.segment_values)) * 2.0)
    ch_probs = feature_rng.dirichlet(np.ones(len(skin.channel_values)) * 2.0)
    seg_idx = feature_rng.choice(len(skin.segment_values), size=n_total, p=seg_probs)
    ch_idx = feature_rng.choice(len(skin.channel_values), size=n_total, p=ch_probs)
    seg_effects = outcome_rng.normal(0.0, 0.45, size=len(skin.segment_values))
    ch_effects = outcome_rng.normal(0.0, 0.35, size=len(skin.channel_values))

    f_true = (
        0.70 * Z[:, 0]
        - 0.60 * Z[:, 1]
        + 0.50 * np.tanh(Z[:, 2])
        + 0.45 * (Z[:, 0] * Z[:, 1])
        + 0.35 * np.maximum(Z[:, 3], 0.0)
        - 0.30 * (Z[:, 4] ** 2 - 1.0)
        + 0.25 * Z[:, 5]
        + seg_effects[seg_idx]
        + ch_effects[ch_idx]
    )

    if "chronological_drift" in active_set:
        f_true = f_true + 0.45 * (t_norm - 0.5) * Z[:, 0] + 0.30 * ar_factor

    id_values = np.array([f"{skin.domain_id[:3].upper()}_{i:06d}" for i in range(n_total)], dtype=object)
    features: dict[str, Any] = {skin.date_col: [dt.isoformat() for dt in obs_dates]}

    numeric_scales = np.array([1000.0, 1.0, 100.0, 150.0, 24.0, 8.0, 5.0, 500.0, 10.0, 1.0])
    numeric_offsets = np.array([5000.0, 2.5, 50.0, 620.0, 36.0, 12.0, 6.0, 1200.0, 50.0, 3.0])
    observed_numeric = np.empty((n_total, n_core), dtype=np.float64)
    for j in range(n_core):
        observed_numeric[:, j] = numeric_offsets[j] + numeric_scales[j] * Z[:, j]

    entity_ids_arr: np.ndarray | None = None
    if "entity_group_leakage" in active_set:
        n_ent_tr = max(120, n_train // 8)
        n_ent_te = max(60, n_test // 8)
        ent_tr = feature_rng.integers(0, n_ent_tr, size=n_train)
        ent_te = feature_rng.integers(n_ent_tr, n_ent_tr + n_ent_te, size=n_test)
        ent_codes = np.concatenate([ent_tr, ent_te])
        entity_ids_arr = np.array([f"ENT_{c:05d}" for c in ent_codes], dtype=object)
        u_entity = outcome_rng.normal(0.0, 0.70, size=n_ent_tr + n_ent_te)
        ent_cov_1 = u_entity + feature_rng.normal(0.0, 0.65, size=n_ent_tr + n_ent_te)
        ent_cov_2 = -0.6 * u_entity + feature_rng.normal(0.0, 0.80, size=n_ent_tr + n_ent_te)
        f_true = f_true + 0.65 * u_entity[ent_codes] + 0.40 * ent_cov_1[ent_codes]
        features[skin.entity_col] = entity_ids_arr
        features[f"{skin.entity_col}_baseline_idx"] = np.round(50.0 + 15.0 * ent_cov_1[ent_codes], 4)
        features[f"{skin.entity_col}_history_score"] = np.round(100.0 + 20.0 * ent_cov_2[ent_codes], 4)

    pos_a = np.exp(0.65 * Z[:, 6]) * 100.0
    pos_b = np.exp(0.65 * Z[:, 7]) * 100.0
    scale_c = np.abs(Z[:, 8]) * 40.0 + 8.0
    ratio_col_a, ratio_col_b, ratio_col_c = skin.ratio_names
    features[ratio_col_a] = np.round(pos_a, 4)
    if "nonlinear_ratios_interactions" in active_set:
        features[ratio_col_b] = np.round(pos_b, 4)
        features[ratio_col_c] = np.round(scale_c, 4)
        ratio_1 = _zscore_train(np.log((pos_a + 1.0) / (pos_b + 1.0)), n_train)
        # Train-only segment means (zero test covariate leakage).
        z9_tr = Z[:n_train, 9]
        seg_tr = seg_idx[:n_train]
        global_z9_mean = float(np.mean(z9_tr))
        seg_means = np.array(
            [
                float(np.mean(z9_tr[seg_tr == k])) if np.any(seg_tr == k) else global_z9_mean
                for k in range(len(skin.segment_values))
            ]
        )
        group_delta = _zscore_train(Z[:, 9] - seg_means[seg_idx], n_train)
        ratio_2 = _zscore_train(pos_a / (scale_c + 5.0), n_train)
        f_true = f_true + 1.15 * ratio_1 + 0.90 * group_delta + 0.70 * ratio_2

    if "mnar_missingness" in active_set:
        mnar_cols = (2, 3, 5, 6)
        masks = np.zeros((n_total, len(mnar_cols)), dtype=np.float64)
        f_norm_pre = _zscore_train(f_true, n_train)
        for m_i, col_j in enumerate(mnar_cols):
            p_miss = expit(-1.15 + 0.85 * Z[:, col_j] + 0.55 * f_norm_pre)
            mask = (feature_rng.random(n_total) < p_miss).astype(np.float64)
            masks[:, m_i] = mask
            observed_numeric[mask == 1.0, col_j] = np.nan
        mnar_signal = (
            0.90 * masks[:, 0]
            - 0.80 * masks[:, 1]
            + 1.00 * (masks[:, 0] * masks[:, 1])
            + 0.55 * (np.sum(masks, axis=1) >= 2).astype(np.float64)
        )
        f_true = f_true + _zscore_train(mnar_signal, n_train) * 0.95

    for j, name in enumerate(skin.numeric_names):
        features[name] = np.round(observed_numeric[:, j], 4)

    seg_strings = np.array([skin.segment_values[i] for i in seg_idx], dtype=object)
    ch_strings = np.array([skin.channel_values[i] for i in ch_idx], dtype=object)
    features[skin.segment_col] = seg_strings
    features[skin.channel_col] = ch_strings

    if "high_cardinality_categoricals" in active_set:
        for idx_hc, (col_name, n_cats, weight) in enumerate(
            ((skin.high_card_cols[0], 220, 0.95), (skin.high_card_cols[1], 150, 0.65))
        ):
            ranks = np.arange(1, n_cats + 1, dtype=np.float64)
            zipf_p = 1.0 / (ranks**1.15)
            zipf_p /= np.sum(zipf_p)
            n_shared = int(n_cats * 0.88)
            shared_p = zipf_p[:n_shared] / np.sum(zipf_p[:n_shared])
            tr_cats = feature_rng.choice(n_shared, size=n_train, p=shared_p)
            te_cats = feature_rng.choice(n_cats, size=n_test, p=zipf_p)
            cat_codes = np.concatenate([tr_cats, te_cats])
            cat_effects = outcome_rng.normal(0.0, 0.85, size=n_cats)
            # Train-only category frequencies (unseen test categories get 0 count, no test leakage).
            tr_counts = np.bincount(tr_cats, minlength=n_cats).astype(np.float64)
            freq_sig = _zscore_train(np.log1p(tr_counts[cat_codes]), n_train)
            f_true = f_true + weight * (_zscore_train(cat_effects[cat_codes], n_train) + 0.30 * freq_sig)
            prefix = f"HC{idx_hc + 1}_"
            features[col_name] = np.array([f"{prefix}{c:04d}" for c in cat_codes], dtype=object)

    # Challenge #9: Multi-table temporal joins â€” strictly AS-OF each row's snapshot date!
    events_csv: str | None = None
    join_key = skin.entity_col if entity_ids_arr is not None else skin.id_col
    if "multi_table_temporal_joins" in active_set:
        join_values = entity_ids_arr if entity_ids_arr is not None else id_values
        unique_keys, inverse_idx = np.unique(join_values, return_inverse=True)
        n_keys = unique_keys.size

        key_min_day = np.full(n_keys, 10**9, dtype=np.int64)
        key_max_day = np.full(n_keys, -(10**9), dtype=np.int64)
        np.minimum.at(key_min_day, inverse_idx, day_offsets)
        np.maximum.at(key_max_day, inverse_idx, day_offsets)

        key_risk_latent = outcome_rng.normal(0.0, 1.0, size=n_keys)
        # Ensure at least 2 pre-history events strictly before each key's earliest snapshot plus ongoing events.
        pre_counts = feature_rng.poisson(3.0, size=n_keys) + 2
        span_counts = np.where(key_max_day > key_min_day, feature_rng.poisson(3.0, size=n_keys) + 1, 0)
        total_counts = pre_counts + span_counts

        ev_key_idx = np.repeat(np.arange(n_keys, dtype=np.int64), total_counts)
        n_events = int(ev_key_idx.size)
        ev_days = np.empty(n_events, dtype=np.int64)
        key_starts = np.zeros(n_keys + 1, dtype=np.int64)
        np.cumsum(total_counts, out=key_starts[1:])

        for k in range(n_keys):
            s0 = int(key_starts[k])
            pc = int(pre_counts[k])
            sc = int(span_counts[k])
            min_d = int(key_min_day[k])
            max_d = int(key_max_day[k])
            pre_d = min_d - feature_rng.integers(1, 181, size=pc)
            if sc > 0:
                span_d = feature_rng.integers(min_d, max_d + 1, size=sc)
                combined_d = np.sort(np.concatenate([pre_d, span_d]))
            else:
                combined_d = np.sort(pre_d)
            ev_days[s0 : s0 + pc + sc] = combined_d

        ev_dates = [(start_date + timedelta(days=int(d))).isoformat() for d in ev_days]
        ev_amount = np.round(
            np.exp(3.2 + 0.7 * key_risk_latent[ev_key_idx] + feature_rng.normal(0.0, 0.55, n_events)), 2
        )
        ev_flag_p = expit(-1.2 + 1.15 * key_risk_latent[ev_key_idx])
        ev_flag = (feature_rng.random(n_events) < ev_flag_p).astype(np.int64)
        ev_type_idx = feature_rng.integers(0, len(skin.event_types), size=n_events)
        ev_type = np.array([skin.event_types[i] for i in ev_type_idx], dtype=object)

        # Compute exact per-row AS-OF temporal aggregations strictly over events with ev_day <= row obs_day!
        recent_amt = np.zeros(n_total, dtype=np.float64)
        flag_rate = np.zeros(n_total, dtype=np.float64)
        recency = np.full(n_total, 181.0, dtype=np.float64)
        velocity = np.zeros(n_total, dtype=np.float64)

        for i in range(n_total):
            k = int(inverse_idx[i])
            obs_d = int(day_offsets[i])
            lo = int(key_starts[k])
            hi_all = int(key_starts[k + 1])
            # Binary search strictly <= obs_d (zero future events ever enter row i's signal!).
            rel_hi = int(np.searchsorted(ev_days[lo:hi_all], obs_d, side="right"))
            if rel_hi <= 0:
                continue
            hi = lo + rel_hi
            days_slice = ev_days[lo:hi]
            amt_slice = ev_amount[lo:hi]
            flag_slice = ev_flag[lo:hi]

            delta_days = obs_d - days_slice
            recent_m = delta_days <= 30
            recent_cnt_i = float(np.sum(recent_m))
            recent_amt[i] = float(np.sum(amt_slice[recent_m])) if recent_cnt_i > 0 else 0.0
            flag_rate[i] = float(np.mean(flag_slice))
            recency[i] = float(delta_days[-1])
            velocity[i] = recent_cnt_i / (float(rel_hi) + 1.0)

        ev_signal = (
            0.95 * _zscore_train(np.log1p(recent_amt), n_train)
            + 1.05 * _zscore_train(flag_rate, n_train)
            - 0.65 * _zscore_train(np.log1p(np.maximum(recency, 0.0)), n_train)
            + 0.75 * _zscore_train(velocity, n_train)
        )
        f_true = f_true + 1.10 * _zscore_train(ev_signal, n_train)

        events_df = pd.DataFrame(
            {
                join_key: unique_keys[ev_key_idx],
                "event_date": ev_dates,
                "event_type": ev_type,
                skin.event_amount_col: ev_amount,
                skin.event_flag_col: ev_flag,
            }
        )
        events_csv = events_df.to_csv(index=False)

    if "hybrid_linear_nonlinear" in active_set:
        w_lin = outcome_rng.normal(0.0, 1.0, size=n_core)
        w_lin /= float(np.linalg.norm(w_lin)) + 1e-8
        linear_part = _zscore_train(Z @ w_lin, n_train)
        nonlinear_part = _zscore_train(
            1.2 * ((Z[:, 0] > 0.25) & (Z[:, 2] < -0.15)).astype(np.float64)
            + 0.85 * np.sin(2.4 * Z[:, 1])
            - 0.75 * np.abs(Z[:, 3] - Z[:, 4]),
            n_train,
        )
        f_true = f_true + 1.15 * linear_part + 1.05 * nonlinear_part

    if "dirty_formatting" in active_set:
        f_true = f_true + 0.75 * Z[:, 0] - 0.65 * Z[:, 1] + 0.60 * Z[:, 4]
        features[skin.numeric_names[0]] = _format_currency_column(
            np.maximum(observed_numeric[:, 0], 10.0), feature_rng
        )
        pct_vals = np.clip(50.0 + 18.0 * Z[:, 1], 0.5, 99.5)
        features[skin.numeric_names[1]] = _format_percent_column(pct_vals, feature_rng)
        col4 = observed_numeric[:, 4].copy()
        sentinel_mask = feature_rng.random(n_total) < 0.12
        col4[sentinel_mask] = np.where(feature_rng.random(int(np.sum(sentinel_mask))) < 0.5, -999.0, 999999.0)
        features[skin.numeric_names[4]] = np.round(col4, 4)
        features[skin.date_col] = _format_dirty_dates(obs_dates, feature_rng)
        dirty_seg = []
        for s in seg_strings:
            r = feature_rng.random()
            if r < 0.25:
                dirty_seg.append(f"  {str(s).upper()} ")
            elif r < 0.50:
                dirty_seg.append(f"{str(s).title()}  ")
            else:
                dirty_seg.append(str(s))
        features[skin.segment_col] = np.array(dirty_seg, dtype=object)

    if "adversarial_noise_decoys" in active_set:
        n_existing = len(features) + (1 if "train_only_leakage_decoy" in active_set else 0)
        max_add = max(20, min(24, 40 - n_existing))
        n_noise = int(feature_rng.integers(20, max_add + 1)) if max_add > 20 else 20
        reserved_names = set(features.keys()) | {skin.id_col, target_col, skin.decoy_col}
        noise_names = _sample_plausible_noise_names(feature_rng, skin, n_noise, reserved_names)
        shared_noise = feature_rng.normal(0.0, 1.0, size=(n_total, 3))
        for k, col_name in enumerate(noise_names):
            if k % 4 == 0:
                vals = shared_noise[:, k % 3] * 0.7 + feature_rng.normal(0.0, 0.7, size=n_total)
            elif k % 4 == 1:
                vals = feature_rng.standard_t(df=3.5, size=n_total)
            elif k % 4 == 2:
                vals = feature_rng.uniform(-100.0, 100.0, size=n_total)
            else:
                vals = feature_rng.normal(0.0, 50.0, size=n_total)
            features[col_name] = np.round(vals, 4)

    f_std = _zscore_train(f_true, n_train)
    if task_type == "binary":
        if "severe_class_imbalance" in active_set:
            pos_rate = float(outcome_rng.uniform(0.018, 0.038))
            logit_scale = 2.05
        else:
            pos_rate = float(outcome_rng.uniform(0.22, 0.44))
            logit_scale = 1.65
        bias = _solve_logistic_intercept(logit_scale * f_std[:n_train], pos_rate)
        p_true = expit(logit_scale * f_std + bias)
        y_all = outcome_rng.binomial(1, p_true).astype(np.int64)
        for slice_idx in (slice(0, n_train), slice(n_train, n_total)):
            if int(np.sum(y_all[slice_idx])) < 5:
                top_local = np.argsort(-p_true[slice_idx])[:8]
                y_all[slice_idx][top_local] = 1
        y_bayes_all = p_true
        class_labels: tuple[int, ...] | None = (0, 1)
    else:
        if "heavy_tailed_skewed_target" in active_set:
            log_mu = np.clip(5.5 + 1.35 * f_std, 0.2, 13.0)
            y_all = np.expm1(np.clip(log_mu + outcome_rng.normal(0.0, 0.40, size=n_total), 0.0, 14.0))
            y_bayes_all = np.expm1(log_mu)
        elif resolved_metric == "rmsle":
            log_mu = np.clip(4.0 + 0.90 * f_std, 0.2, 11.5)
            y_all = np.expm1(np.clip(log_mu + outcome_rng.normal(0.0, 0.35, size=n_total), 0.0, 12.0))
            y_bayes_all = np.expm1(log_mu)
        else:
            y_scale = float(outcome_rng.choice([10.0, 50.0, 100.0, 500.0]))
            y_offset = y_scale * 2.5
            mu = y_offset + y_scale * f_std
            y_all = mu + outcome_rng.normal(0.0, 0.45 * y_scale, size=n_total)
            y_bayes_all = mu
        y_all = np.round(y_all, 4)
        class_labels = None

    if "train_only_leakage_decoy" in active_set:
        y_tr_std = _zscore_train(y_all[:n_train].astype(np.float64), n_train)
        decoy_tr = 0.92 * y_tr_std + outcome_rng.normal(0.0, 0.22, size=n_train)
        leak_mode = int(outcome_rng.integers(0, 3))
        if leak_mode == 0:
            decoy_te = np.full(n_test, np.nan, dtype=np.float64)
        elif leak_mode == 1:
            decoy_te = np.zeros(n_test, dtype=np.float64)
        else:
            decoy_te = outcome_rng.normal(0.0, 1.0, size=n_test)
        features[skin.decoy_col] = np.round(np.concatenate([decoy_tr, decoy_te]), 4)

    # Shuffle feature column order organically so noise/decoy columns are never clustered at the end.
    feat_names = list(features.keys())
    col_perm = feature_rng.permutation(len(feat_names))
    ordered_features = {feat_names[int(idx)]: features[feat_names[int(idx)]] for idx in col_perm}

    full_df = pd.DataFrame({skin.id_col: id_values, **ordered_features})
    train_features_df = full_df.iloc[:n_train].reset_index(drop=True)
    test_features_df = full_df.iloc[n_train:].reset_index(drop=True)

    y_train = y_all[:n_train]
    y_test = y_all[n_train:].astype(np.float64)
    y_bayes_test = y_bayes_all[n_train:].astype(np.float64)
    test_ids = test_features_df[skin.id_col].to_numpy(copy=True)

    train_df = train_features_df.copy()
    train_df[target_col] = y_train

    train_csv = train_df.to_csv(index=False)
    test_csv = test_features_df.to_csv(index=False)

    s_dummy = _compute_dummy_score(resolved_metric, y_train, y_test, task_type=task_type, class_labels=class_labels)
    s_ceiling = _compute_bayes_ceiling(resolved_metric, y_test, y_bayes_test, outcome_rng)

    # Real 5-fold default LightGBM baseline (cached across sibling rollouts), or explicit numpy_proxy fallback.
    sandbox_available = (
        use_sandbox_baseline
        and bool(baseline_python)
        and os.path.isfile(baseline_python)
        and os.access(baseline_python, os.X_OK)
    )
    cache_key = (
        salt,
        int(seed),
        int(tier),
        tuple(active),
        skin.domain_id,
        resolved_metric,
        bool(sandbox_available),
        baseline_python if sandbox_available else "",
    )
    with _baseline_cache_lock:
        cached = _baseline_cache.get(cache_key)

    if cached is not None:
        raw_base_score, base_kind_raw = cached
    elif sandbox_available:
        raw_base_score = _run_5fold_lgbm_baseline_subprocess(
            train_csv=train_csv,
            test_csv=test_csv,
            id_col=skin.id_col,
            target_col=target_col,
            task_type=task_type,
            metric_name=resolved_metric,
            y_test=y_test,
            python_executable=baseline_python,
        )
        base_kind_raw = "lgbm_5fold"
        with _baseline_cache_lock:
            _baseline_cache[cache_key] = (raw_base_score, base_kind_raw)
    else:
        raw_base_preds = _fit_predict_numpy_proxy_gbdt(
            train_features_df.drop(columns=[skin.id_col]),
            y_train,
            test_features_df.drop(columns=[skin.id_col]),
            task_type=task_type,
        )
        if resolved_metric == "rmsle":
            raw_base_preds = np.maximum(raw_base_preds, 0.0)
        raw_base_score = evaluate_metric(
            resolved_metric, y_test, raw_base_preds, task_type=task_type, class_labels=class_labels
        )
        base_kind_raw = "numpy_proxy"
        with _baseline_cache_lock:
            _baseline_cache[cache_key] = (raw_base_score, base_kind_raw)

    s_base, was_anchored = _anchor_base_score(raw_base_score, s_dummy, s_ceiling, higher_is_better)
    validate_reward_anchors(s_dummy, s_base, s_ceiling, higher_is_better)
    baseline_kind = f"{base_kind_raw}_anchored" if was_anchored else base_kind_raw

    sample_val = _compute_dummy_value(resolved_metric, y_train, task_type)
    if isinstance(sample_val, float):
        sample_val = round(sample_val, 6)
    sample_sub_df = pd.DataFrame({skin.id_col: test_ids, target_col: np.full(n_test, sample_val)})

    n_features = len(ordered_features)
    task_id = _opaque_task_id(salt, int(seed), int(tier), skin.domain_id, active)
    problem_md = _render_problem_md(
        task_id=task_id,
        skin=skin,
        metric_name=resolved_metric,
        task_type=task_type,
        target_col=target_col,
        n_train=n_train,
        n_test=n_test,
        n_features=n_features,
        has_events=events_csv is not None,
        join_key=join_key,
    )

    files: dict[str, str] = {
        "problem.md": problem_md,
        "data/train.csv": train_csv,
        "data/test_features.csv": test_csv,
        "data/sample_submission.csv": sample_sub_df.to_csv(index=False),
    }
    if events_csv is not None:
        files["data/events.csv"] = events_csv

    return CompetitionSpec(
        task_id=task_id,
        problem_md=problem_md,
        metric_name=resolved_metric,
        higher_is_better=higher_is_better,
        id_col=skin.id_col,
        target_col=target_col,
        challenges=active,
        files=files,
        y_test=y_test,
        test_ids=test_ids,
        s_dummy=float(s_dummy),
        s_base=float(s_base),
        s_ceiling=float(s_ceiling),
        domain=skin.domain_id,
        tier=tier,
        task_type=task_type,
        class_labels=class_labels,
        submission_columns=(skin.id_col, target_col),
        baseline_kind=baseline_kind,
        extra_metadata={
            "raw_baseline_score": float(raw_base_score),
            "baseline_anchored": was_anchored,
            "n_train": n_train,
            "n_test": n_test,
        },
    )


def compute_sandbox_lgbm_baseline(
    spec: CompetitionSpec,
    python_executable: str = DEFAULT_BASELINE_PYTHON,
    timeout_s: float = 45.0,
) -> float:
    """Compute a real 5-fold default LightGBM reference score in a scrubbed sandbox subprocess."""
    return _run_5fold_lgbm_baseline_subprocess(
        train_csv=spec.files["data/train.csv"],
        test_csv=spec.files["data/test_features.csv"],
        id_col=spec.id_col,
        target_col=spec.target_col,
        task_type=spec.task_type,
        metric_name=spec.metric_name,
        y_test=spec.y_test,
        python_executable=python_executable,
        timeout_s=timeout_s,
    )


def _load_manifest_entries(manifest_path: str | Path) -> tuple[Path, list[dict[str, Any]]]:
    path = Path(manifest_path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict) and isinstance(raw.get("tasks"), list):
        entries = raw["tasks"]
    else:
        raise ValueError(f"Manifest {path} must be a JSON list or an object with a 'tasks' list")
    return path.parent, entries


def list_manifest_task_ids(manifest_path: str | Path) -> list[str]:
    """Return ordered task IDs defined in a real-world competition manifest."""
    _, entries = _load_manifest_entries(manifest_path)
    return [str(entry["task_id"]) for entry in entries]


def _resolve_manifest_path(base_dir: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else (base_dir / candidate).resolve()


def _resolve_manifest_class_labels(
    entry: dict[str, Any],
    task_type: str,
    files: dict[str, str],
    target_col: str,
) -> tuple[int, ...] | None:
    if task_type == "regression":
        return None
    if entry.get("class_labels") is not None:
        return tuple(int(c) for c in entry["class_labels"])
    if task_type == "binary":
        return (0, 1)
    class_mapping = entry.get("class_mapping")
    if isinstance(class_mapping, dict) and class_mapping:
        return tuple(sorted({int(v) for v in class_mapping.values()}))
    num_classes = entry.get("num_classes")
    if num_classes is not None:
        return tuple(range(int(num_classes)))
    if "data/train.csv" in files:
        tr_df = pd.read_csv(io.StringIO(files["data/train.csv"]))
        uniq = sorted({int(v) for v in tr_df[target_col].dropna().unique()})
        return tuple(uniq)
    raise ValueError(
        f"Multiclass manifest task {entry.get('task_id')!r} must declare 'class_labels', 'class_mapping', "
        f"'num_classes', or provide data/train.csv"
    )


def load_competition_from_manifest(
    manifest_path: str | Path,
    *,
    task_id: str | None = None,
    index: int = 0,
) -> CompetitionSpec:
    """Load a pre-built real-world competition (e.g., TabArena/BeyondArena) from a JSON manifest."""
    base_dir, entries = _load_manifest_entries(manifest_path)
    if not entries:
        raise ValueError(f"Manifest {manifest_path} contains no tasks")

    if task_id is not None:
        matches = [entry for entry in entries if str(entry.get("task_id")) == task_id]
        if not matches:
            available = [str(e.get("task_id")) for e in entries]
            raise ValueError(f"task_id {task_id!r} not found in {manifest_path}; available={available}")
        entry = matches[0]
    else:
        entry = entries[index % len(entries)]

    resolved_task_id = str(entry["task_id"])
    metric_spec = get_metric_spec(str(entry["metric_name"]))
    id_col = str(entry["id_col"])
    target_col = str(entry["target_col"])

    raw_task_type = str(entry.get("task_type") or metric_spec.task_type).strip().lower()
    if raw_task_type not in ("binary", "multiclass", "regression"):
        raise ValueError(
            f"Manifest task {resolved_task_id!r} has invalid task_type {raw_task_type!r}; "
            f"expected 'binary', 'multiclass', or 'regression'"
        )

    files: dict[str, str] = {}
    for rel_path, content in (entry.get("files") or {}).items():
        files[str(rel_path)] = str(content)
    for rel_path, file_path in (entry.get("file_paths") or {}).items():
        files[str(rel_path)] = _resolve_manifest_path(base_dir, str(file_path)).read_text(encoding="utf-8")

    if "problem_md" in entry:
        problem_md = str(entry["problem_md"])
    elif "problem_md_path" in entry:
        problem_md = _resolve_manifest_path(base_dir, str(entry["problem_md_path"])).read_text(encoding="utf-8")
    elif "problem.md" in files:
        problem_md = files["problem.md"]
    else:
        raise ValueError(f"Manifest task {resolved_task_id!r} must provide problem_md, problem_md_path, or problem.md")
    files.setdefault("problem.md", problem_md)

    if "y_test_path" in entry:
        y_path = _resolve_manifest_path(base_dir, str(entry["y_test_path"]))
        if y_path.suffix.lower() == ".npy":
            y_test = np.load(y_path).astype(np.float64).ravel()
            if "test_ids" in entry:
                test_ids = np.asarray(entry["test_ids"], dtype=object)
            elif "data/sample_submission.csv" in files:
                sample_df = pd.read_csv(io.StringIO(files["data/sample_submission.csv"]))
                test_ids = sample_df[id_col].to_numpy(copy=True)
            else:
                test_ids = np.arange(y_test.size, dtype=object)
        else:
            gt_df = pd.read_csv(y_path)
            y_test = gt_df[target_col].to_numpy(dtype=np.float64, copy=True)
            test_ids = gt_df[id_col].to_numpy(copy=True)
    elif "y_test" in entry:
        y_test = np.asarray(entry["y_test"], dtype=np.float64).ravel()
        if "test_ids" in entry:
            test_ids = np.asarray(entry["test_ids"], dtype=object)
        elif "data/sample_submission.csv" in files:
            sample_df = pd.read_csv(io.StringIO(files["data/sample_submission.csv"]))
            test_ids = sample_df[id_col].to_numpy(copy=True)
        else:
            test_ids = np.arange(y_test.size, dtype=object)
    else:
        raise ValueError(f"Manifest task {resolved_task_id!r} must define host-only 'y_test' or 'y_test_path'")

    class_labels = _resolve_manifest_class_labels(entry, raw_task_type, files, target_col)

    if entry.get("submission_columns") is not None:
        submission_columns = tuple(str(c) for c in entry["submission_columns"])
    else:
        submission_columns = (id_col, target_col)

    if entry.get("s_dummy") is not None:
        s_dummy = float(entry["s_dummy"])
    elif "data/train.csv" in files:
        tr_df = pd.read_csv(io.StringIO(files["data/train.csv"]))
        s_dummy = _compute_dummy_score(
            metric_spec.name,
            tr_df[target_col].to_numpy(dtype=np.float64),
            y_test,
            task_type=raw_task_type,
            class_labels=class_labels,
        )
    else:
        raise ValueError(f"Manifest task {resolved_task_id!r} must provide s_dummy or data/train.csv")

    if entry.get("s_base") is None or entry.get("s_ceiling") is None:
        raise ValueError(f"Manifest task {resolved_task_id!r} must provide numeric s_base and s_ceiling")

    s_base = float(entry["s_base"])
    s_ceiling = float(entry["s_ceiling"])
    validate_reward_anchors(s_dummy, s_base, s_ceiling, metric_spec.higher_is_better)

    return CompetitionSpec(
        task_id=resolved_task_id,
        problem_md=problem_md,
        metric_name=metric_spec.name,
        higher_is_better=metric_spec.higher_is_better,
        id_col=id_col,
        target_col=target_col,
        challenges=[str(c) for c in entry.get("challenges", [])],
        files=files,
        y_test=y_test,
        test_ids=test_ids,
        s_dummy=s_dummy,
        s_base=s_base,
        s_ceiling=s_ceiling,
        domain=str(entry.get("domain", "real_world")),
        tier=int(entry.get("tier", 2)),
        task_type=raw_task_type,
        class_labels=class_labels,
        submission_columns=submission_columns,
        baseline_kind=str(entry.get("baseline_kind", "manifest")),
        extra_metadata={"source": "manifest", "manifest_path": str(manifest_path)},
    )
