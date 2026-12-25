param(
    [string]$BindHost = "",
    [int]$Port = 0
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$EnvFile = Join-Path $RepoRoot ".env"

if (Test-Path $EnvFile) {
    Get-Content $EnvFile | ForEach-Object {
        if ($_ -match '^\s*([^#=]+?)\s*=\s*(.*)\s*$') {
            $k = $Matches[1].Trim()
            $v = $Matches[2].Trim()
            if (-not [Environment]::GetEnvironmentVariable($k)) {
                [Environment]::SetEnvironmentVariable($k, $v, "Process")
            }
        }
    }
}

if (-not $BindHost) {
    $BindHost = if ($env:BIND_HOST) { $env:BIND_HOST } else { "127.0.0.1" }
}
if ($Port -le 0) {
    $Port = if ($env:PORT) { [int]$env:PORT } else { 8765 }
}

$DistIndex = Join-Path $RepoRoot "frontend\dist\index.html"
if (-not (Test-Path $DistIndex)) {
    Write-Host "[RAG-Notebook] Building frontend production bundle..."
    Push-Location (Join-Path $RepoRoot "frontend")
    pnpm build
    Pop-Location
}

$PythonExe = Join-Path $RepoRoot "backend\.venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "backend\.venv not found. Run setup first."
}

Write-Host "[RAG-Notebook] Starting server at http://${BindHost}:${Port} (Tailscale private access only)"
Push-Location (Join-Path $RepoRoot "backend")
& $PythonExe -m uvicorn app.main:app --host $BindHost --port $Port
Pop-Location
