<#
  One-command runner for the whole pipeline (own code).

  Usage (from the project folder):
    .\run_all.ps1                 # everything: check, classical, DehazeFormer, evaluate, results
    .\run_all.ps1 demo            # only the Gradio demo
    .\run_all.ps1 <step>          # one step: check | classical | dehazeformer | evaluate | results | demo

  Options:
    -Venv <folder>                # virtual environment (default: $env:USERPROFILE\venvs\dehaze)
    -Models b,s,t                 # DehazeFormer variants to run (default: b, s and t)

  If Windows blocks the script ("running scripts is disabled"), run it as:
    powershell -ExecutionPolicy Bypass -File .\run_all.ps1
#>
param(
    [ValidateSet("all", "check", "classical", "dehazeformer", "evaluate", "results", "demo")]
    [string]$Step = "all",
    [string]$Venv = "$env:USERPROFILE\venvs\dehaze",
    [string[]]$Models = @("b", "s", "t")
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root

# Use the venv's python directly (no activation needed).
$Py = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Error "Python not found at $Py. Create the environment first (README, section 1) or pass -Venv <folder>."
}

# Run a python command; stop the whole script if it fails.
function Invoke-Py {
    param([string[]]$PyArgs)
    Write-Host "`n>> python $($PyArgs -join ' ')" -ForegroundColor Cyan
    & $Py @PyArgs
    if ($LASTEXITCODE -ne 0) { Write-Error "Failed (exit code $LASTEXITCODE): python $($PyArgs -join ' ')" }
}

function Step-Check {
    Invoke-Py @("src/check_setup.py")
}

function Step-Classical {
    Invoke-Py @("src/verify_classical.py")
    Invoke-Py @("src/run_classical.py", "--method", "all")
}

function Step-DehazeFormer {
    foreach ($m in $Models) {
        $name = "dehazeformer-$m"
        Write-Host "`n>> official test.py for $name (third-party, unmodified)" -ForegroundColor Cyan
        Push-Location "third_party/DehazeFormer"
        try {
            & $Py test.py --model $name --dataset RESIDE-IN --exp indoor --data_dir ../../data/ `
                --result_dir ../../results/dehazeformer_official/ --num_workers 4
        } finally { Pop-Location }
        # test.py always crashes on its last line on Windows (renames its CSV to a name with '|').
        # That happens after all outputs are written, so check the outputs instead of the exit code.
        $imgs = "results/dehazeformer_official/RESIDE-IN/$name/imgs"
        $n = @(Get-ChildItem $imgs -Filter *.png -ErrorAction SilentlyContinue).Count
        if ($n -lt 500) { Write-Error "$name wrote only $n of 500 images to $imgs" }
        Write-Host "   $n images written (the '|' filename error above is expected and harmless)" -ForegroundColor DarkGray
        Invoke-Py @("src/time_dehazeformer.py", "--model", $name)
    }
}

function Step-Evaluate {
    Invoke-Py @("src/evaluate.py", "--pred", "data/RESIDE-IN/test/hazy", "--method", "Hazy input")
    Invoke-Py @("src/evaluate.py", "--pred", "results/sots_indoor/he", "--method", "HE")
    Invoke-Py @("src/evaluate.py", "--pred", "results/sots_indoor/clahe", "--method", "CLAHE")
    Invoke-Py @("src/evaluate.py", "--pred", "results/sots_indoor/dcp", "--method", "DCP")
    Invoke-Py @("src/evaluate.py", "--pred", "results/sots_indoor/dcp-coarse", "--method", "DCP (no refinement)")
    Invoke-Py @("src/evaluate.py", "--pred", "results/sots_indoor/cap", "--method", "CAP")
    Invoke-Py @("src/evaluate.py", "--pred", "results/sots_indoor/cap-coarse", "--method", "CAP (no refinement)")
    foreach ($m in $Models) {
        Invoke-Py @("src/evaluate.py", "--pred", "results/dehazeformer_official/RESIDE-IN/dehazeformer-$m/imgs",
                    "--method", "DehazeFormer-$($m.ToUpper())")
    }
}

function Step-Results {
    Invoke-Py @("src/make_results.py")
}

function Step-Demo {
    Invoke-Py @("src/demo.py")
}

switch ($Step) {
    "check"        { Step-Check }
    "classical"    { Step-Classical }
    "dehazeformer" { Step-DehazeFormer }
    "evaluate"     { Step-Evaluate }
    "results"      { Step-Results }
    "demo"         { Step-Demo }
    "all" {
        Step-Check
        Step-Classical
        Step-DehazeFormer
        Step-Evaluate
        Step-Results
        Write-Host "`nDone. Table: results/results_table.md, figures: results/figures/. Demo: .\run_all.ps1 demo" -ForegroundColor Green
    }
}
