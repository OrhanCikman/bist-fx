# BIST-FX — API + Flutter UI başlatma scripti
# Kullanım: powershell -ExecutionPolicy Bypass -File start.ps1

function Kill-Port($port) {
    $found = netstat -ano | Select-String ":$port\s.*LISTENING"
    foreach ($line in $found) {
        $portPid = ($line -split "\s+")[-1]
        if ($portPid -match '^\d+$') {
            Stop-Process -Id ([int]$portPid) -Force -ErrorAction SilentlyContinue
            Write-Host "  Port $port temizlendi (PID $portPid)"
        }
    }
}

Write-Host "`n=== BIST-FX Baslatiliyor ===" -ForegroundColor Cyan

Write-Host "`n[1/2] API (port 8000)..." -ForegroundColor Yellow
Kill-Port 8000
Start-Process powershell -ArgumentList "-NoExit", "-Command",
    "cd '$PSScriptRoot'; python -m uvicorn bist_fx.api.main:app --host 0.0.0.0 --port 8000" `
    -WorkingDirectory $PSScriptRoot

Start-Sleep -Seconds 3

Write-Host "[2/2] Flutter UI (port 3000)..." -ForegroundColor Yellow
Kill-Port 3000
Start-Process powershell -ArgumentList "-NoExit", "-Command",
    "cd '$PSScriptRoot\flutter_app'; flutter run -d web-server --web-port 3000 --web-hostname localhost" `
    -WorkingDirectory "$PSScriptRoot\flutter_app"

Write-Host "`nHer iki pencere de acildi." -ForegroundColor Green
Write-Host "  API  -> http://localhost:8000"
Write-Host "  UI   -> http://localhost:3000`n"
