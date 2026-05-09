$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$localGo = Join-Path $root ".tools\go\bin\go.exe"
if (Test-Path -LiteralPath $localGo) {
  $go = $localGo
  $env:GOROOT = Join-Path $root ".tools\go"
} else {
  $go = "go"
}

Push-Location (Join-Path $root "engines\byte-gateway")
try {
  $target = Join-Path (Get-Location) "byte-gateway.exe"
  $backup = "$target~"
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
