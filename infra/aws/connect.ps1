# Opens the private dashboards of the AWS deployment and prints how to sign in.
#   powershell -ExecutionPolicy Bypass -File infra\aws\connect.ps1 -Ip <server ip>
# Leave the window open while you use the pages; Ctrl+C closes the connection.
param(
    [Parameter(Mandatory = $true)][string]$Ip,
    [string]$KeyPath = "$HOME\.ssh\payguard-aws.pem"
)
$ErrorActionPreference = "Stop"
$server = "ubuntu@$Ip"

$apiKey = ssh -i $KeyPath $server "grep PAYGUARD_API_KEY /opt/payguard/.env | cut -d= -f2"
if ($LASTEXITCODE -ne 0) {
    throw "Cannot reach the server. If your network changed, run: infra\aws\deploy.ps1 -StackOnly"
}
$password = ssh -i $KeyPath $server "grep PAYGUARD_UI_PASSWORD /opt/payguard/.env | cut -d= -f2"

$hostName = ($Ip -replace "\.", "-") + ".sslip.io"
Write-Host ""
Write-Host "Web console     https://$hostName   user payguard, password $password"
Write-Host "Public API      https://$hostName/predict"
Write-Host "  X-API-Key     $apiKey"
Write-Host "API test page   http://127.0.0.1:18000/docs"
Write-Host "MLflow          http://127.0.0.1:15000"
Write-Host "Airflow         http://127.0.0.1:18080   user admin, password $password"
Write-Host ""
Write-Host "Connected. Keep this window open; press Ctrl+C to disconnect."
ssh -i $KeyPath -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 `
    -L 18000:127.0.0.1:8000 -L 15000:127.0.0.1:5000 -L 18080:127.0.0.1:8080 $server
