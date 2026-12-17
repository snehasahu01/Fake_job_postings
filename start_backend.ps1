# Start the Perplexity-inspired FastAPI backend on port 8001
Set-Location $PSScriptRoot
$localVenv = Join-Path $PSScriptRoot "..\.venv\Scripts\uvicorn.exe"
$sharedVenv = "S:\gimini1\.venv\Scripts\uvicorn.exe"

if (Test-Path $localVenv) {
    & $localVenv app.main:app --reload --port 8001
} elseif (Test-Path $sharedVenv) {
    & $sharedVenv app.main:app --reload --port 8001
} else {
    uvicorn app.main:app --reload --port 8001
}
