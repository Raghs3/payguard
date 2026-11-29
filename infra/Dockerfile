FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PAYGUARD_MODEL_PATH=/app/models/payguard-lightgbm-demo.joblib \
    PAYGUARD_FRAUD_THRESHOLD=0.5

WORKDIR /app

# LightGBM's Linux wheel needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY infra/requirements-serving.txt /app/requirements-serving.txt
RUN pip install --no-cache-dir -r /app/requirements-serving.txt

# Core package
COPY src/__init__.py /app/src/__init__.py

# Model loading
COPY src/models/ /app/src/models/

# API serving
COPY src/serving/ /app/src/serving/

# Feature store
COPY src/features/ /app/src/features/

EXPOSE 8000

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]