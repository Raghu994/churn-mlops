# Run from PowerShell after Docker Desktop has started.
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    docker compose up --build -d --wait --wait-timeout 120
    if ($LASTEXITCODE -ne 0) { throw "Docker Compose failed. Check Docker Desktop and docker compose logs api." }
    & .\.venv\Scripts\python.exe -c "from local_ci import smoke; smoke(8001)"
    if ($LASTEXITCODE -ne 0) { throw "Model verification failed" }
    Write-Output "API ready at http://127.0.0.1:8001/docs"
} finally {
    Pop-Location
}
