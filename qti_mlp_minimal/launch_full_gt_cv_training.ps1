$ErrorActionPreference = "Stop"

$repo = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$python = Join-Path $repo ".venv\Scripts\python.exe"
$configs = @(
    "qti_mlp_minimal\configs\qtipm_pipe8_full_gt_sub_min_pp_cv18_b0.json",
    "qti_mlp_minimal\configs\qtipm_pipe8_full_gt_sub_min_mc_cv18_b0.json"
)

foreach ($configRel in $configs) {
    $configPath = Join-Path $repo $configRel
    $cfg = Get-Content $configPath -Raw | ConvertFrom-Json
    $outRoot = Join-Path $cfg.output.root $cfg.run_name
    New-Item -ItemType Directory -Force -Path $outRoot | Out-Null
    $stdout = Join-Path $outRoot "train_stdout.log"
    $stderr = Join-Path $outRoot "train_stderr.log"
    $arguments = @("-m", "qti_mlp_minimal.train_cv", "--config", $configRel)
    $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $repo -NoNewWindow -Wait -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    if ($process.ExitCode -ne 0) {
        throw "Training failed for $configRel with exit code $($process.ExitCode). See $stderr"
    }
}
