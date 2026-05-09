param(
  [string]$RuntimeDir = ".runtime"
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$runtimePath = Join-Path $root $RuntimeDir

function Stop-ProcessTree {
  param([int]$ProcessId)
  $children = Get-CimInstance Win32_Process -Filter "ParentProcessId=$ProcessId" -ErrorAction SilentlyContinue
  foreach ($child in $children) {
    Stop-ProcessTree -ProcessId ([int]$child.ProcessId)
  }
  $process = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
  if ($process) {
    Stop-Process -Id $ProcessId -Force -ErrorAction SilentlyContinue
  }
}

function Stop-WorkspaceListener {
  param([int[]]$Ports)
  foreach ($port in $Ports) {
    $listeners = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    foreach ($listener in $listeners) {
      $processInfo = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)" -ErrorAction SilentlyContinue
      $commandLine = [string]$processInfo.CommandLine
      $workspaceMatch = $commandLine -like "*$root*" -or $commandLine -like "*--app-dir apps/api*" -or $commandLine -like "*engines\byte-gateway\byte-gateway.exe*"
      if ($processInfo -and $workspaceMatch) {
        Stop-ProcessTree -ProcessId ([int]$listener.OwningProcess)
      }
    }
  }
}

function Stop-AllWorkspaceListeners {
  $listeners = Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object {
    $_.LocalAddress -in @("127.0.0.1", "0.0.0.0", "::1", "::")
  }
  foreach ($listener in $listeners) {
    $processInfo = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)" -ErrorAction SilentlyContinue
    $commandLine = [string]$processInfo.CommandLine
    $workspaceMatch = $commandLine -like "*$root*" -or $commandLine -like "*--app-dir apps/api*" -or $commandLine -like "*engines\byte-gateway\byte-gateway.exe*"
    if ($processInfo -and $workspaceMatch) {
      Stop-ProcessTree -ProcessId ([int]$listener.OwningProcess)
    }
  }
}

foreach ($name in @("api.pid", "web.pid")) {
  $path = Join-Path $runtimePath $name
  if (Test-Path $path) {
    $pidText = (Get-Content -Path $path -Raw).Trim()
    if ($pidText -match "^\d+$") {
      Stop-ProcessTree -ProcessId ([int]$pidText)
    }
    Remove-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
  }
}

Stop-AllWorkspaceListeners
Stop-WorkspaceListener -Ports @(8011, 3001, 8090)

Write-Host "Byte development deployment stopped"
