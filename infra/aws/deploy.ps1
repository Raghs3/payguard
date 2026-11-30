# Creates or updates the PayGuard AWS stack and deploys this working copy to it.
# Run from anywhere, after signing in with `aws login`:
#   powershell -ExecutionPolicy Bypass -File infra\aws\deploy.ps1
# The server, S3 bucket and IP address it creates are billed until removed.
param(
    [string]$Region = "ap-south-1",
    [string]$StackName = "payguard",
    [string]$InstanceType = "m7i-flex.large",
    [string]$KeyName = "payguard-aws",
    [string]$KeyPath = "$HOME\.ssh\payguard-aws.pem",
    # Defaults to this machine's public address. Run again if your network changes.
    [string]$SshCidr = "",
    # Defaults to <ip>.sslip.io. Set it if you point your own domain at the server.
    [string]$HostName = "",
    # Update the stack (for example the SSH address) without uploading or restarting.
    [switch]$StackOnly
)
$ErrorActionPreference = "Stop"
$env:AWS_DEFAULT_REGION = $Region
$env:AWS_PAGER = ""
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $root

function Invoke-Checked([string]$What, [scriptblock]$Command) {
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}

Invoke-Checked "AWS sign-in check (run: aws login)" { aws sts get-caller-identity --query Account --output text | Out-Null }

$release = @(
    "models\payguard-lightgbm.joblib", "mlflow.db", "mlruns", "reports\demo\airflow",
    "data\raw\train_transaction.csv", "data\raw\train_identity.csv",
    "data\processed\airflow_sample"
)
if (-not $StackOnly) {
    $missing = $release | Where-Object { -not (Test-Path $_) }
    if ($missing) { throw "Missing files: $($missing -join ', ')" }
}

if (-not $SshCidr) {
    $SshCidr = (Invoke-RestMethod "https://checkip.amazonaws.com").Trim() + "/32"
}

# Key pair: the private half is saved outside the repository.
$existing = aws ec2 describe-key-pairs --filters "Name=key-name,Values=$KeyName" --query "length(KeyPairs)" --output text
if ($LASTEXITCODE -ne 0) { throw "Could not list key pairs" }
if ($existing -eq "0") {
    if (Test-Path $KeyPath) { throw "$KeyPath exists but AWS has no key named $KeyName. Use another -KeyPath." }
    New-Item -ItemType Directory -Force (Split-Path $KeyPath) | Out-Null
    $material = aws ec2 create-key-pair --key-name $KeyName --key-type ed25519 --query KeyMaterial --output text
    if ($LASTEXITCODE -ne 0) { throw "Could not create the key pair" }
    [IO.File]::WriteAllText($KeyPath, (($material -join "`n").TrimEnd() + "`n"))
    Invoke-Checked "Restricting the key file" { icacls $KeyPath /inheritance:r /grant:r "$($env:USERNAME):(R)" | Out-Null }
}
elseif (-not (Test-Path $KeyPath)) {
    throw "AWS has a key named $KeyName but $KeyPath is missing. Use another -KeyName."
}

$parameters = @("SshCidr=$SshCidr", "KeyName=$KeyName", "InstanceType=$InstanceType")
$stacks = aws cloudformation describe-stacks --query "length(Stacks[?StackName=='$StackName'])" --output text
if ($LASTEXITCODE -ne 0) { throw "Could not list stacks" }
if ($stacks -eq "0") {
    $image = aws ssm get-parameter --name "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id" --query Parameter.Value --output text
    if ($LASTEXITCODE -ne 0) { throw "Could not look up the Ubuntu image" }
    $parameters += "ImageId=$image"
}

Write-Host "== creating or updating stack $StackName in $Region (SSH allowed from $SshCidr)"
Invoke-Checked "Stack deployment" {
    aws cloudformation deploy --stack-name $StackName --template-file "infra\aws\stack.yaml" `
        --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset --parameter-overrides $parameters
}

function Get-Output([string]$Name) {
    $value = aws cloudformation describe-stacks --stack-name $StackName --query "Stacks[0].Outputs[?OutputKey=='$Name'].OutputValue" --output text
    if ($LASTEXITCODE -ne 0 -or -not $value) { throw "Stack output $Name not found" }
    return $value
}
$bucket = Get-Output "BucketName"
$ip = Get-Output "PublicIp"
if (-not $HostName) { $HostName = ($ip -replace "\.", "-") + ".sslip.io" }
Write-Host "server $ip, bucket $bucket, host $HostName"
if ($StackOnly) { return }

Write-Host "== packaging"
$stage = Join-Path $root "data\processed\aws_upload"
New-Item -ItemType Directory -Force $stage | Out-Null
$tar = "$env:SystemRoot\System32\tar.exe"

# Code: tracked files, plus code files that are not committed yet.
$files = @(git ls-files) + @(git ls-files --others --exclude-standard infra src pipelines configs) | Sort-Object -Unique
$list = Join-Path $stage "code-files.txt"
[IO.File]::WriteAllText($list, (($files -join "`n") + "`n"))
Invoke-Checked "Packaging code" { & $tar -czf "$stage\code.tar.gz" -T $list }
Invoke-Checked "Packaging artifacts" {
    & $tar -czf "$stage\artifacts.tar.gz" models/payguard-lightgbm.joblib mlflow.db mlruns reports/demo/airflow
}
Invoke-Checked "Packaging data" {
    & $tar -czf "$stage\data.tar.gz" data/raw/train_transaction.csv data/raw/train_identity.csv data/processed/airflow_sample
}

Write-Host "== uploading to S3"
foreach ($name in "code.tar.gz", "artifacts.tar.gz", "data.tar.gz") {
    Invoke-Checked "Uploading $name" { aws s3 cp "$stage\$name" "s3://$bucket/release/$name" --no-progress }
}

$ssh = @("-i", $KeyPath, "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=10",
         "-o", "ServerAliveInterval=30", "ubuntu@$ip")

Write-Host "== waiting for the server to finish starting"
$ready = $false
foreach ($attempt in 1..30) {
    & ssh @ssh "cloud-init status --wait"
    if ($LASTEXITCODE -eq 0) { $ready = $true; break }
    # 255 is a failed connection; anything else means the first-boot script failed.
    if ($LASTEXITCODE -ne 255) { throw "Server setup failed; see /var/log/cloud-init-output.log on the server" }
    Start-Sleep -Seconds 10
}
if (-not $ready) { throw "Could not reach the server over SSH from $SshCidr" }

Write-Host "== installing on the server (the first image build takes several minutes)"
$remote = "set -e; cd /opt/payguard; aws s3 cp s3://$bucket/release/code.tar.gz /tmp/code.tar.gz --only-show-errors; " +
          "tar -xzf /tmp/code.tar.gz; sed -i 's/\r`$//' infra/aws/*.sh infra/aws/Caddyfile; " +
          "bash infra/aws/setup-server.sh $bucket $HostName"
Invoke-Checked "Server setup" { & ssh @ssh $remote }

Write-Host ""
Write-Host "Console: https://$HostName  (user payguard; password: see infra\aws\README.md)"
Write-Host "API:     https://$HostName/predict  (send the X-API-Key header)"
Write-Host "API key: ssh -i `"$KeyPath`" ubuntu@$ip `"grep PAYGUARD_API_KEY /opt/payguard/.env`""
Write-Host "Tunnel:  ssh -i `"$KeyPath`" -N -L 18000:127.0.0.1:8000 -L 15000:127.0.0.1:5000 -L 18080:127.0.0.1:8080 ubuntu@$ip"
