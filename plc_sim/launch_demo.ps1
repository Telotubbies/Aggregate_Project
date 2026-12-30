<#
.SYNOPSIS
  1-Click Launcher for Aggregate Batching Virtual Commissioning Stack:
    1. Soft-PLC (Port 5020) OR External OpenPLC Docker (Port 502)
    2. Plant Process Physics (Headless OR CoppeliaSim Edu 3D)
    3. Emulate3D-style Live Tag Browser & Process HMI (http://127.0.0.1:8090)
    4. Optional YOLO26 Vision Replay Bridge (5d81688a Gravel / 0a48349e Sand / 32842c3f Mixed)
.EXAMPLE
  .\plc_sim\launch_demo.ps1
  .\plc_sim\launch_demo.ps1 -UseOpenPLC -PlantMode coppelia -Clip 5d81688a -ShowVideo
#>
param(
  [switch]$UseOpenPLC,
  [ValidateSet("headless", "coppelia")][string]$PlantMode = "headless",
  [ValidateSet("none", "5d81688a", "0a48349e", "32842c3f")][string]$Clip = "5d81688a",
  [switch]$ShowVideo
)

$Py = "E:\03_Thesis\webservice\.venv\Scripts\python.exe"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Port = if ($UseOpenPLC) { 502 } else { 5020 }

Write-Host "=== Aggregate Virtual Commissioning Launcher ===" -ForegroundColor Cyan
Write-Host "PLC Port: $Port | PlantMode: $PlantMode | Vision Clip: $Clip"

if (-not $UseOpenPLC) {
  Start-Process powershell -ArgumentList "-NoExit", "-Command", "& '$Py' '$Root\soft_plc_server.py' --port $Port"
  Start-Sleep -Seconds 1
}

Start-Process powershell -ArgumentList "-NoExit", "-Command", "& '$Py' '$Root\coppelia_plant_sim.py' --mode $PlantMode --port $Port"
Start-Sleep -Seconds 1

Start-Process powershell -ArgumentList "-NoExit", "-Command", "& '$Py' '$Root\hmi_server.py' --plc-port $Port --ui-port 8090"

if ($Clip -ne "none") {
  Start-Sleep -Seconds 1
  $showArg = if ($ShowVideo) { "--show" } else { "" }
  Start-Process powershell -ArgumentList "-NoExit", "-Command", "& '$Py' '$Root\vision_plc_bridge.py' --mode replay --clip $Clip --port $Port --duration 120 $showArg"
}

Start-Sleep -Seconds 2
Start-Process "http://127.0.0.1:8090"
Write-Host "Live Tag Browser HMI opened at http://127.0.0.1:8090" -ForegroundColor Green
