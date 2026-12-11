param(
    [switch]$Execute,
    [string]$OutputDirectory = 'runs/longrun-20261021/final-holdout-continuation-v1'
)

$ErrorActionPreference = 'Stop'
$workspace = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
Set-Location -LiteralPath $workspace
$planPath = Join-Path $workspace 'runs/longrun-20261021/final-holdout-remaining-plan-v1.json'
$plan = Get-Content -LiteralPath $planPath -Raw -Encoding utf8 | ConvertFrom-Json
$destination = [IO.Path]::GetFullPath((Join-Path $workspace $OutputDirectory))
$runsRoot = [IO.Path]::GetFullPath((Join-Path $workspace 'runs')) + [IO.Path]::DirectorySeparatorChar
if (-not $destination.StartsWith($runsRoot, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Continuation output must be inside this workspace runs directory.'
}
foreach ($inputFile in $plan.inputs) {
    $path = Join-Path $workspace $inputFile.path
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $inputFile.sha256) {
        throw "Frozen input changed: $($inputFile.path)"
    }
}
Write-Output "Verified $($plan.inputs.Count) fixed inputs and $($plan.jobs.Count) remaining stages."
if (-not $Execute) {
    Write-Output 'Verification only. Add -Execute after the configured provider is available.'
    return
}
if (Test-Path -LiteralPath $destination) {
    throw 'Choose a new output directory; previous receipts are preserved.'
}
New-Item -ItemType Directory -Path $destination | Out-Null
$python = Join-Path $workspace '.venv/Scripts/python.exe'
$env:PYTHONIOENCODING = 'utf-8'
& $python scripts/check_llm_provider.py --expected-model $plan.model --output "$OutputDirectory/provider-health.json"
if ($LASTEXITCODE -ne 0) {
    throw 'Provider preflight failed; no holdout generation was started.'
}
Copy-Item -LiteralPath $planPath -Destination (Join-Path $destination 'plan.json')
$completed = @()
foreach ($job in $plan.jobs) {
    $taskArguments = @($job.arguments | ForEach-Object { $_.Replace('{output}', $OutputDirectory) })
    $runtime = "$OutputDirectory/runtimes/$($job.name)"
    $started = (Get-Date).ToUniversalTime().ToString('o')
    & $python -u scripts/run_frozen.py --runtime $runtime --source-runtime $plan.source_runtime $job.script @taskArguments
    $exitCode = $LASTEXITCODE
    $completed += [pscustomobject]@{
        stage = $job.name
        started_utc = $started
        finished_utc = (Get-Date).ToUniversalTime().ToString('o')
        exit_code = $exitCode
    }
    $completed | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $destination 'progress.json') -Encoding utf8
    if ($exitCode -ne 0) {
        throw "Stage failed: $($job.name). Existing output and frozen source were retained."
    }
}
Write-Output "Completed fixed holdout stages in $OutputDirectory"
