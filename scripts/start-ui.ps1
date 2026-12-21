param(
    [int]$ApiPort = 8000,
    [int]$WebPort = 53257,
    [switch]$Lan,
    [string]$NodeExe = ""
)

$ErrorActionPreference = "Stop"
$Repository = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $env:USERPROFILE "AppData\Local\Programs\Python\Python310\python.exe"
$env:PYTHONPATH = "src"
$LanAddresses = @()
if ($Lan) {
    $LanAddresses = @(Get-NetIPAddress -AddressFamily IPv4 | Where-Object {
        $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and $_.IPAddress -ne "0.0.0.0"
    } | Select-Object -ExpandProperty IPAddress -Unique)
    $origins = @()
    if ($env:AUTH_TRUSTED_ORIGINS) { $origins += $env:AUTH_TRUSTED_ORIGINS }
    $origins += "http://127.0.0.1:$WebPort", "http://localhost:$WebPort"
    foreach ($address in $LanAddresses) { $origins += "http://${address}:$WebPort" }
    $env:AUTH_TRUSTED_ORIGINS = $origins -join ","
}

if ($NodeExe -and -not (Test-Path -LiteralPath $NodeExe -PathType Leaf)) {
    throw "Node executable not found: $NodeExe"
}

function Test-HttpEndpoint([string]$Url) {
    try {
        $response = Invoke-WebRequest -Uri $Url -TimeoutSec 3 -UseBasicParsing
        return $response.StatusCode -eq 200
    } catch {
        return $false
    }
}

function Test-Port([int]$Port) {
    return $null -ne (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
}

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python 3.10 not found: $Python"
}

$ApiArguments = @(
    "-m", "uvicorn",
    "yolo_factory.api.app:create_app",
    "--factory",
    "--host", "127.0.0.1",
    "--port", $ApiPort
)
$WebHost = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }
$WebArguments = @(
    "--host", $WebHost,
    "--port", $WebPort,
    "--strictPort"
)
$WebExecutable = "npm.cmd"
if ($NodeExe) {
    $ViteScript = Join-Path $Repository "frontend\node_modules\vite\bin\vite.js"
    if (-not (Test-Path -LiteralPath $ViteScript -PathType Leaf)) { throw "Vite not found: $ViteScript" }
    $WebExecutable = $NodeExe
    $WebArguments = @(('"' + $ViteScript + '"')) + $WebArguments
} else {
    $WebArguments = @("run", "dev", "--") + $WebArguments
}

$LogRoot = Join-Path $Repository "logs\ui"
New-Item -ItemType Directory -Force -Path $LogRoot | Out-Null

$ApiAlreadyRunning = Test-HttpEndpoint "http://127.0.0.1:$ApiPort/api/health"
if ($Lan -and $ApiAlreadyRunning) {
    Write-Warning "API is already running and cannot inherit these AUTH_TRUSTED_ORIGINS. Stop the old API and restart with -Lan; do not kill it while training is active."
}
if (-not $ApiAlreadyRunning) {
    if (Test-Port $ApiPort) {
        throw "Port $ApiPort is occupied by another service. Stop it or choose another ApiPort."
    }
    $apiOut = Join-Path $LogRoot "api.out.log"
    $apiErr = Join-Path $LogRoot "api.err.log"
    $apiStart = @{ FilePath = $Python; ArgumentList = $ApiArguments; WorkingDirectory = $Repository; WindowStyle = "Hidden"; RedirectStandardOutput = $apiOut; RedirectStandardError = $apiErr }
    Start-Process @apiStart
    $ready = $false
    for ($attempt = 0; $attempt -lt 20; $attempt++) {
        Start-Sleep -Milliseconds 500
        if (Test-HttpEndpoint "http://127.0.0.1:$ApiPort/api/health") { $ready = $true; break }
    }
    if (-not $ready) {
        $errorLog = Get-Content (Join-Path $LogRoot "api.err.log") -Raw -ErrorAction SilentlyContinue
        throw "API startup failed. Log: $errorLog"
    }
}

$env:YOLO_API_PROXY_TARGET = "http://127.0.0.1:$ApiPort"
$WebAlreadyRunning = Test-HttpEndpoint "http://127.0.0.1:$WebPort"
if ($Lan -and $WebAlreadyRunning) {
    Write-Warning "Web is already running and may not listen on the LAN. Stop the old web process and restart with -Lan."
}
if (-not $WebAlreadyRunning) {
    if (Test-Port $WebPort) {
        throw "Port $WebPort is occupied by another service. Stop it or choose another WebPort."
    }
    $webOut = Join-Path $LogRoot "web.out.log"
    $webErr = Join-Path $LogRoot "web.err.log"
    $webStart = @{ FilePath = $WebExecutable; ArgumentList = $WebArguments; WorkingDirectory = (Join-Path $Repository "frontend"); WindowStyle = "Hidden"; RedirectStandardOutput = $webOut; RedirectStandardError = $webErr }
    Start-Process @webStart
    $ready = $false
    for ($attempt = 0; $attempt -lt 20; $attempt++) {
        Start-Sleep -Milliseconds 500
        if (Test-HttpEndpoint "http://127.0.0.1:$WebPort") { $ready = $true; break }
    }
    if (-not $ready) {
        $errorLog = Get-Content (Join-Path $LogRoot "web.err.log") -Raw -ErrorAction SilentlyContinue
        throw "Web startup failed. Log: $errorLog"
    }
}

Write-Host "API: http://127.0.0.1:$ApiPort/api/health"
Write-Host "Web: http://127.0.0.1:$WebPort"
if ($Lan) {
    foreach ($address in $LanAddresses) { Write-Host "LAN: http://${address}:$WebPort" }
    Write-Host "Devices on the same LAN can connect. Default mode listens locally only; do not expose this service to the Internet."
}
