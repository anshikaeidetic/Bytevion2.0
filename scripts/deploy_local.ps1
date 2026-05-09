param(
  [int]$ApiPort = 8011,
  [int]$WebPort = 3001,
  [int]$GatewayPort = 8090,
  [string]$HostName = "127.0.0.1",
  [string]$DatabasePath = "byte_runtime.db",
  [string]$RuntimePath = ".runtime",
  [switch]$KeepExisting,
  [switch]$SkipChecks
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$runtimePath = if ([System.IO.Path]::IsPathRooted($RuntimePath)) { $RuntimePath } else { Join-Path $root $RuntimePath }
New-Item -ItemType Directory -Force -Path $runtimePath | Out-Null

$apiUrl = "http://${HostName}:${ApiPort}"
$wsUrl = "ws://${HostName}:${ApiPort}"
$webUrl = "http://${HostName}:${WebPort}"
$gatewayUrl = "http://${HostName}:${GatewayPort}"
$dbFullPath = if ([System.IO.Path]::IsPathRooted($DatabasePath)) { $DatabasePath } else { Join-Path $root $DatabasePath }
$dbUrl = "sqlite+aiosqlite:///$($dbFullPath.Replace('\', '/'))"

function Invoke-Step {
  param([string]$Label, [scriptblock]$Block)
  Write-Host "Byte - $Label"
  & $Block
}

function Assert-PortFree {
  param([int]$Port)
  $listener = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue | Where-Object { $_.State -eq "Listen" } | Select-Object -First 1
  if ($listener) {
    throw "BYTE_DEPLOY_PORT_BUSY:$Port"
  }
}

function Wait-HttpReady {
  param([string]$Url, [int]$Attempts = 30)
  for ($i = 0; $i -lt $Attempts; $i++) {
    try {
      $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3
      if ($response.StatusCode -ge 200 -and $response.StatusCode -lt 500) {
        return
      }
    } catch {
      Start-Sleep -Seconds 1
    }
  }
  throw "BYTE_DEPLOY_HEALTH_TIMEOUT:$Url"
}

if (-not $KeepExisting) {
  Invoke-Step "stop previous dev deploy" {
    & (Join-Path $PSScriptRoot "stop_local_deploy.ps1") | Out-Null
  }
}

Assert-PortFree -Port $ApiPort
Assert-PortFree -Port $WebPort
Assert-PortFree -Port $GatewayPort

if (-not $SkipChecks) {
  Invoke-Step "backend compile check" {
    Push-Location $root
    try {
      npm run check:api | Out-Host
    } finally {
      Pop-Location
    }
  }
  Invoke-Step "web typecheck" {
    Push-Location (Join-Path $root "apps/web")
    try {
      npm run check | Out-Host
    } finally {
      Pop-Location
    }
  }
  Invoke-Step "brand scan" {
    Push-Location $root
    try {
      python scripts/brand_scan.py | Out-Host
    } finally {
      Pop-Location
    }
  }
}

Invoke-Step "build web for production API" {
  Push-Location (Join-Path $root "apps/web")
  try {
    $env:NEXT_PUBLIC_API_URL = $apiUrl
    $env:NEXT_PUBLIC_BYTE_API_URL = $apiUrl
    $env:NEXT_PUBLIC_WS_URL = $wsUrl
    $env:NEXT_PUBLIC_BYTE_WS_URL = $wsUrl
    npm run build | Out-Host
  } finally {
    Pop-Location
  }
}

$apiLog = Join-Path $runtimePath "api.log"
$apiErr = Join-Path $runtimePath "api.err.log"
$webLog = Join-Path $runtimePath "web.log"
$webErr = Join-Path $runtimePath "web.err.log"

Invoke-Step "start API" {
  $command = @"
`$env:BYTE_DATABASE_URL='$dbUrl'
`$env:PYTHONDONTWRITEBYTECODE='1'
`$env:BYTE_API_URL='$apiUrl'
`$env:BYTE_WEB_ORIGIN='$webUrl'
`$env:BYTE_SUPERVISE_GATEWAY='1'
`$env:BYTE_GATEWAY_PORT='$GatewayPort'
`$env:BYTE_GATEWAY_URL='$gatewayUrl'
`$env:BYTE_MODEL_GATEWAY_URL='$apiUrl/api/v1/model-gateway'
python -m uvicorn main:app --app-dir apps/api --host $HostName --port $ApiPort
"@
  $process = Start-Process -WindowStyle Hidden -PassThru -FilePath "powershell" -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $command) -WorkingDirectory $root -RedirectStandardOutput $apiLog -RedirectStandardError $apiErr
  Set-Content -Path (Join-Path $runtimePath "api.pid") -Value $process.Id -Encoding ascii
}

Wait-HttpReady -Url "$apiUrl/api/v1/health"

Invoke-Step "start web" {
  $command = @"
`$env:NEXT_PUBLIC_API_URL='$apiUrl'
`$env:NEXT_PUBLIC_BYTE_API_URL='$apiUrl'
`$env:NEXT_PUBLIC_WS_URL='$wsUrl'
`$env:NEXT_PUBLIC_BYTE_WS_URL='$wsUrl'
npx next start -H $HostName -p $WebPort
"@
  $process = Start-Process -WindowStyle Hidden -PassThru -FilePath "powershell" -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $command) -WorkingDirectory (Join-Path $root "apps/web") -RedirectStandardOutput $webLog -RedirectStandardError $webErr
  Set-Content -Path (Join-Path $runtimePath "web.pid") -Value $process.Id -Encoding ascii
}

Wait-HttpReady -Url "$webUrl/"

Write-Host ""
Write-Host "Byte development deployment ready"
Write-Host "API: $apiUrl"
Write-Host "Web: $webUrl"
Write-Host "Gateway: $gatewayUrl"
Write-Host "Logs: $runtimePath"
