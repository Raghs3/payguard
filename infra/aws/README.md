# PayGuard on AWS (one EC2 server)

The local Docker Compose stack, plus MLflow, Airflow and an HTTPS proxy, on one
EC2 server. It does not use MSK, ElastiCache, MWAA, ECS or RDS.

```text
Browser --HTTPS + password--> Caddy --> web console, MLflow, Airflow
Program --HTTPS + API key---> Caddy --> API --> model package
                                         |
         Kafka --> consumer -------------+--> Redis
Your machine --SSH tunnel--> API docs, MLflow, Airflow
S3 (private): release files the server downloads with its IAM role
```

## Web console

Everything for a demonstration, from any computer's browser:

| Address | What it is |
|---|---|
| `https://<ip with dashes>.sslip.io` | Console: models, payments, live stream, card history comparison, drift, retraining, promotion, reset |
| `https://mlflow.<ip with dashes>.sslip.io` | MLflow |
| `https://airflow.<ip with dashes>.sslip.io` | Airflow (then sign in again as `admin`) |

User name `payguard`, one password for all of them. Read it with:

```powershell
ssh -i $HOME\.ssh\payguard-aws.pem ubuntu@<server ip> "grep PAYGUARD_UI_PASSWORD /opt/payguard/.env"
```

Anyone with the password can send payments, retrain, and change or delete records
in MLflow and Airflow. Use a private browser window on a computer that is not yours.

The console code is in `src/console/`. To update the running server without
uploading the data again:

```powershell
powershell -ExecutionPolicy Bypass -File infra\aws\update-web.ps1 -Ip <server ip>
```

Add `-Service console` to leave Airflow running; rebuilding Airflow clears its run history.

| File | Purpose |
|---|---|
| `stack.yaml` | CloudFormation: server, fixed IP, firewall, S3 bucket, read-only role |
| `deploy.ps1` | Creates the stack, uploads the files, installs on the server |
| `setup-server.sh` | Runs on the server |
| `connect.ps1` | Prints sign-in details and opens the dashboard tunnel |
| `update-web.ps1` | Sends the code to the running server and restarts what changed |
| `setup-web.sh` | Runs on the server: web password and saved monitoring report |
| `docker-compose.aws.yml` | Server additions to the root Compose file |
| `Caddyfile` | HTTPS and the API key check |
| `rewrite_mlflow_paths.py` | Repoints the server's copy of `mlflow.db` |

## Deploy

Needs AWS CLI v2 and the local files `models/payguard-lightgbm.joblib`,
`mlflow.db`, `mlruns/`, the two training CSVs in `data/raw/`,
`data/processed/airflow_sample/` and `reports/demo/airflow/`.

```powershell
aws login
powershell -ExecutionPolicy Bypass -File infra\aws\deploy.ps1
```

Run it again to deploy changes. The server keeps its API key and MLflow records.
It prints the API address and the commands below with your server's address.

## Use

```powershell
$ip = "<server ip>"
$key = "$HOME\.ssh\payguard-aws.pem"
$url = "https://<server ip with dashes>.sslip.io"
$apiKey = (ssh -i $key ubuntu@$ip "grep PAYGUARD_API_KEY /opt/payguard/.env").Split("=")[1]

Invoke-RestMethod "$url/health" -Headers @{ "X-API-Key" = $apiKey }
Invoke-RestMethod "$url/predict" -Method Post -ContentType "application/json" `
    -Headers @{ "X-API-Key" = $apiKey } -Body (Get-Content <transaction.json> -Raw)
```

**Dashboards.** Leave this running in its own terminal:

```powershell
powershell -ExecutionPolicy Bypass -File infra\aws\connect.ps1 -Ip $ip
```

It prints the API key and the Airflow password, then opens an SSH tunnel to
`http://127.0.0.1:18000/docs` (API), `http://127.0.0.1:15000` (MLflow) and
`http://127.0.0.1:18080` (Airflow, user `admin`).

**Stream transactions** (on the server, after `ssh -i $key ubuntu@$ip`):

```bash
cd /opt/payguard
docker compose logs -f --tail 0 consumer &
docker compose run --rm producer --limit 300 --rate 15
```

## Cost and shutdown

The server, its disk, the fixed IP address and the S3 files are billed. Stopping
the server ends only the compute charge:

```powershell
$id = aws cloudformation describe-stacks --stack-name payguard --region ap-south-1 --query "Stacks[0].Outputs[?OutputKey=='InstanceId'].OutputValue" --output text
aws ec2 stop-instances --instance-ids $id --region ap-south-1
aws ec2 start-instances --instance-ids $id --region ap-south-1
```

To remove everything (this **permanently deletes** the server and uploaded files):

```powershell
$bucket = aws cloudformation describe-stacks --stack-name payguard --region ap-south-1 --query "Stacks[0].Outputs[?OutputKey=='BucketName'].OutputValue" --output text
aws s3 rm "s3://$bucket" --recursive --region ap-south-1
aws cloudformation delete-stack --stack-name payguard --region ap-south-1
aws ec2 delete-key-pair --key-name payguard-aws --region ap-south-1
```

## If SSH stops working

The firewall allows SSH from one address. After changing networks:

```powershell
powershell -ExecutionPolicy Bypass -File infra\aws\deploy.ps1 -StackOnly
```

## Limits

- One server: no redundancy, and Kafka has a single broker.
- Airflow retrains on a 100,000-transaction sample and a copy of the model. It
  does not update the API.
- Monitoring runs on data files, not on the Kafka stream.
- Redis card history is stored but is not a model input.
- The IEEE-CIS data stays in the private bucket and on the server. Do not make it public.
