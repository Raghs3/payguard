
"""FastAPI service for inference with a packaged PayGuard LightGBM model."""
from __future__ import annotations

import logging
import math
import os
import time
from numbers import Real
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import pandas as pd

from src.models.model_package import load_model_package
from src.features.store_service import FeatureStoreService
from src.features.transformations import enrich_transaction_vector

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path("models/payguard-lightgbm.joblib")
FEATURE_STORE_RETRY_SECONDS = 30


def _validate_transaction(transaction: dict[str, Any], preprocessor):
    if not transaction:
        raise HTTPException(
            status_code=422,
            detail="Transaction must contain feature values",
        )

    missing = [
        name for name in preprocessor.feature_names
        if name not in transaction
    ]

    if missing:
        raise HTTPException(
            status_code=422,
            detail={"missing_features": missing},
        )

    categorical = set(preprocessor.categorical_mappings)

    for name in preprocessor.feature_names:
        value = transaction[name]

        if isinstance(value, (dict, list)):
            raise HTTPException(
                status_code=422,
                detail=f"Feature '{name}' must be a scalar",
            )

        if name in categorical:
            if value is not None and not isinstance(
                value, (str, int, float, bool)
            ):
                raise HTTPException(
                    status_code=422,
                    detail=f"Feature '{name}' has an invalid category",
                )

        elif value is not None:
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not _is_finite(value)
            ):
                raise HTTPException(
                    status_code=422,
                    detail=f"Feature '{name}' must be a finite number or null",
                )

    return transaction


def _is_finite(value):
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _get_card_identifier(transaction: dict[str, Any]):
    """
    Resolve the provisional card-level entity identifier.

    card1 is used for IEEE-CIS transactions.
    user_id is supported for systems with an explicit customer identifier.
    """
    identifier = transaction.get("user_id")

    if identifier is None:
        identifier = transaction.get("card1")

    if identifier is None:
        return None

    identifier = str(identifier).strip()

    if not identifier:
        return None

    return identifier


def create_app(
    model_path=None,
    model_loader=load_model_package,
    feature_store_factory=FeatureStoreService,
):
    """
    Create the PayGuard API.

    Model and feature-store initialization are lazy.
    Behavioural enrichment is optional and never changes the
    existing LightGBM input schema.
    """

    app = FastAPI(
        title="PayGuard Fraud Prediction API",
        version="1.1.0",
    )

    configured_path = Path(
        model_path or os.getenv(
            "PAYGUARD_MODEL_PATH",
            DEFAULT_MODEL_PATH,
        )
    )

    app.state.model_package = None
    app.state.feature_store = None
    app.state.features_paused_until = 0.0

    def get_package():
        if app.state.model_package is None:
            try:
                app.state.model_package = model_loader(configured_path)

            except Exception as exc:
                logger.exception(
                    "Unable to load PayGuard model package"
                )

                raise HTTPException(
                    status_code=503,
                    detail="Model package is unavailable or could not be loaded",
                ) from exc

        return app.state.model_package

    def get_feature_store():
        if app.state.feature_store is None:
            app.state.feature_store = feature_store_factory()

        return app.state.feature_store

    def get_behavioral_features(transaction):
        """
        Retrieve historical state and calculate behavioural features.

        This function only reads Redis.
        Kafka remains responsible for updating transaction history.
        """

        card_identifier = _get_card_identifier(transaction)

        if time.monotonic() < app.state.features_paused_until:
            return None

        if card_identifier is None:
            logger.debug(
                "Skipping behavioural enrichment: no card/user identifier"
            )
            return None

        try:
            feature_store = get_feature_store()

            user_state = feature_store.get_user_state(card_identifier)

            # Do not let ProductCD become a merchant identifier.
            # Merchant-specific behavioural features are only calculated
            # when a genuine merchant_id is supplied.
            enrichment_input = dict(transaction)

            if not enrichment_input.get("merchant_id"):
                enrichment_input.pop("ProductCD", None)

            enriched = enrich_transaction_vector(
                enrichment_input,
                user_state,
            )

            if not transaction.get("merchant_id"):
                enriched.pop("distinct_merchants_24h", None)
                enriched.pop("is_new_merchant", None)

            logger.info(
                "Behavioural enrichment completed for card entity"
            )

            return enriched

        except Exception:
            # Feature-store failure must not silently approve or reject
            # a transaction. The existing model remains operational.
            # Skip the store for a while so an outage does not add its
            # connection timeout to every prediction.
            app.state.features_paused_until = (
                time.monotonic() + FEATURE_STORE_RETRY_SECONDS
            )
            logger.exception(
                "Behavioural enrichment failed; continuing with model scoring"
            )
            return None

    @app.get("/health")
    def health():
        try:
            get_package()

        except HTTPException:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unavailable",
                    "model_loaded": False,
                },
            )

        return {
            "status": "ok",
            "model_loaded": True,
        }

    @app.get("/health/features")
    def feature_store_health():
        try:
            feature_store = get_feature_store()

            backend_name = type(
                feature_store.backend
            ).__name__

            redis_connected = (
                backend_name == "RedisFeatureStoreBackend"
            )

            # Ask the server now: the backend object outlives an outage.
            client = getattr(feature_store.backend, "client", None)
            if client is not None:
                client.ping()

            return {
                "status": "ok" if redis_connected else "degraded",
                "backend": backend_name,
                "redis_connected": redis_connected,
            }

        except Exception:
            logger.exception(
                "Feature-store health check failed"
            )

            return JSONResponse(
                status_code=503,
                content={
                    "status": "unavailable",
                    "redis_connected": False,
                },
            )

    @app.post("/predict")
    def predict(transaction: dict[str, Any]):
        package = get_package()

        preprocessor = package["preprocessor"]

        validated = _validate_transaction(
            transaction,
            preprocessor,
        )

        # Retrieve historical features separately.
        # They are not added to the existing model input.
        behavioral_features = get_behavioral_features(validated)

        try:
            features = preprocessor.transform_transactions(
                pd.DataFrame([validated])
            )

            model = package["model"]

            if hasattr(model, "predict_proba"):
                probability = float(
                    model.predict_proba(features)[0][1]
                )

                prediction = (
                    probability
                    >= float(
                        os.getenv(
                            "PAYGUARD_FRAUD_THRESHOLD",
                            "0.5",
                        )
                    )
                )

            else:
                raw_prediction = model.predict(features)[0]
                prediction = bool(raw_prediction)
                probability = None

        except HTTPException:
            raise

        except Exception as exc:
            logger.exception(
                "PayGuard prediction failed"
            )

            raise HTTPException(
                status_code=422,
                detail="Transaction could not be scored",
            ) from exc

        if behavioral_features is not None:
            logger.debug(
                "Behavioural features available: %s",
                list(behavioral_features.keys()),
            )

        # Preserve the existing API response contract.
        return {
            "fraud_prediction": prediction,
            "fraud_probability": probability,
        }

    return app


app = create_app()