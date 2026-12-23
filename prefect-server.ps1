$ErrorActionPreference = "Stop"
$env:PREFECT_HOME = Join-Path $PSScriptRoot ".prefect-local"
$env:PREFECT_SERVER_ANALYTICS_ENABLED = "false"
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
& "$PSScriptRoot\.prefect-env\Scripts\prefect.exe" server start --host 127.0.0.1 --port 4200
