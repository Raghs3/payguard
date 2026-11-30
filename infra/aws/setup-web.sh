#!/bin/bash
# Run on the server. Creates the web password once and saves the monitoring
# report that "Reset demo" restores. Safe to run again.
set -euo pipefail
cd /opt/payguard

if ! grep -q '^PAYGUARD_UI_PASSWORD=' .env; then
    # Letters and digits without look-alikes: it gets typed on another computer.
    password=$(tr -dc 'abcdefghjkmnpqrstuvwxyz23456789' < /dev/urandom | head -c 14 || true)
    hash=$(docker run --rm caddy:2.10-alpine caddy hash-password --plaintext "$password")
    {
        echo "PAYGUARD_UI_PASSWORD=${password}"
        # Single quotes stop Compose from reading the $ signs in the hash.
        echo "PAYGUARD_UI_HASH='${hash}'"
    } >> .env
    echo "Web password created. Read it with: grep PAYGUARD_UI_PASSWORD /opt/payguard/.env"
fi

# The console and Airflow both write here as user 50000.
sudo mkdir -p reports/demo/airflow/reports/monitoring reports/demo/airflow/reports/retraining

reports=reports/demo/airflow/reports/monitoring
if sudo test -f "$reports/latest_monitoring_report.json" && ! sudo test -f "$reports/original_report.json"; then
    # Prefer the copy saved before the first drift demo, when there is one.
    source=/home/ubuntu/monitoring_report.original.json
    [ -f "$source" ] || source="$reports/latest_monitoring_report.json"
    sudo cp "$source" "$reports/original_report.json"
fi

sudo chown -R 50000:0 reports/demo/airflow
sudo chmod -R u+rwX,g+rwX,o+rX reports/demo/airflow
