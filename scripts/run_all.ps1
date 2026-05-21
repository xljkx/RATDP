param(
    [string]$Device = "auto",
    [int]$Epochs = 200,
    [int]$BatchSize = 64
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)

Write-Host "RATDP pipeline root: $ProjectRoot"

python "$ProjectRoot\scripts\run_all.py" `
    --device $Device `
    --epochs $Epochs `
    --batch_size $BatchSize
