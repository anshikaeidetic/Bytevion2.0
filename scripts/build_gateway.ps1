$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$localGo = Join-Path $root ".tools\go\bin\go.exe"
if (Test-Path -LiteralPath $localGo) {
  $go = $localGo
  $env:GOROOT = Join-Path $root ".tools\go"
} else {
  $go = "go"
}

function Stop-RepoGatewayProcess {
  param([string[]]$Paths)
  $resolved = @($Paths | ForEach-Object { [System.IO.Path]::GetFullPath($_) })
  $matches = Get-Process | Where-Object {
    $_.Path -and ($resolved -contains [System.IO.Path]::GetFullPath($_.Path))
  }
  foreach ($process in $matches) {
    Stop-Process -Id $process.Id -Force
    try {
      Wait-Process -Id $process.Id -Timeout 10
    } catch {
    }
  }
}

Push-Location (Join-Path $root "engines\byte-gateway")
try {
  $target = Join-Path (Get-Location) "byte-gateway.exe"
  $backup = "$target~"
  Stop-RepoGatewayProcess @($target, $backup)
  if (Test-Path -LiteralPath $backup) {
    Remove-Item -LiteralPath $backup -Force
  }
  & $go build -o $target .
  if ($LASTEXITCODE -ne 0) {
    throw "BYTE_GATEWAY_BUILD_FAILED"
  }
  if (Test-Path -LiteralPath $backup) {
    Remove-Item -LiteralPath $backup -Force
  }
} finally {
  Pop-Location
}
