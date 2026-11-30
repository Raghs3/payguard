# Updates the code on the running server and restarts what changed. Unlike
# deploy.ps1 it does not upload the model or the data again.
#   powershell -ExecutionPolicy Bypass -File infra\aws\update-web.ps1 -Ip <server ip>
param(
    [Parameter(Mandatory = $true)][string]$Ip,
    [string]$KeyPath = "$HOME\.ssh\payguard-aws.pem",
    # One service, for example console, to leave the others running untouched.
    [string]$Service = ""
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $root
$server = "ubuntu@$Ip"
$options = @("-i", $KeyPath, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30")

$stage = Join-Path $root "data\processed\aws_upload"
New-Item -ItemType Directory -Force $stage | Out-Null
$files = @(git ls-files) + @(git ls-files --others --exclude-standard infra src pipelines configs) | Sort-Object -Unique
$list = Join-Path $stage "code-files.txt"
[IO.File]::WriteAllText($list, (($files -join "`n") + "`n"))
& "$env:SystemRoot\System32\tar.exe" -czf "$stage\code.tar.gz" -T $list
if ($LASTEXITCODE -ne 0) { throw "Packaging failed" }

scp -q @options "$stage\code.tar.gz" "${server}:/tmp/code.tar.gz"
if ($LASTEXITCODE -ne 0) {
    throw "Cannot reach the server. If your network changed, run: infra\aws\deploy.ps1 -StackOnly"
}

# The previous code is kept in /home/ubuntu so it can be put back.
$remote = "set -e; cd /opt/payguard; " +
    "tar -czf /home/ubuntu/code-backup-`$(date +%Y%m%d%H%M%S).tar.gz docker-compose.yml infra src pipelines configs; " +
    "tar -xzf /tmp/code.tar.gz; sed -i 's/\r`$//' infra/aws/*.sh infra/aws/Caddyfile; " +
    "bash infra/aws/setup-web.sh; docker compose up -d --build $Service; " +
    $(if (-not $Service) { "docker compose up -d --force-recreate --no-deps caddy; " }) + "docker compose ps"
ssh @options $server $remote
if ($LASTEXITCODE -ne 0) { throw "The update failed on the server (exit code $LASTEXITCODE)" }
Write-Host "`nUpdated. Console: https://$(($Ip -replace '\.', '-')).sslip.io"
