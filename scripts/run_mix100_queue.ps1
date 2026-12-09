$ErrorActionPreference = "Continue"

$LerobotTrain = "D:\envs\lerobot-py312-cu128\Scripts\lerobot-train.exe"
$PythonExe = "D:\envs\lerobot-py312-cu128\Scripts\python.exe"
$MergeScript = "D:\embodied_proj\aloha-lerobot-act-robustness\scripts\merge_lerobot_datasets.py"
$EvalScript = "D:\embodied_proj\aloha-lerobot-act-robustness\scripts\eval_perturbed.py"
$LogFile = "D:\embodied_proj\outputs\mix100_queue.log"

$env:HF_HUB_DISABLE_XET = "1"
$env:PYTHONUNBUFFERED = "1"

New-Item -ItemType Directory -Force -Path "D:\embodied_proj\outputs" | Out-Null

function Write-Log {
    param([string]$Message)
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] $Message"
    Write-Output $line
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

function Get-LatestCheckpointConfig {
    param([string]$OutputDir)
    $CkptRoot = Join-Path $OutputDir "checkpoints"
    if (-not (Test-Path $CkptRoot)) {
        return $null
    }
    $dirs = Get-ChildItem -Path $CkptRoot -Directory | Where-Object { $_.Name -match '^\d{6}$' } | Sort-Object Name -Descending
    foreach ($d in $dirs) {
        $cfg = Join-Path $d.FullName "pretrained_model\train_config.json"
        if (Test-Path $cfg) {
            return $cfg
        }
    }
    return $null
}

function Invoke-Train {
    param(
        [string]$Name,
        [string]$OutputDir,
        [int]$Steps,
        [string[]]$ExtraArgs,
        [int]$MaxAttempts = 6
    )

    $StepTag = "{0:D6}" -f $Steps
    $FinalModel = Join-Path $OutputDir "checkpoints\$StepTag\pretrained_model"
    if (Test-Path $FinalModel) {
        Write-Log "[$Name] SKIP: $StepTag checkpoint already exists at $FinalModel"
        return $true
    }

    for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
        $ResumeCfg = Get-LatestCheckpointConfig -OutputDir $OutputDir
        if ($null -ne $ResumeCfg) {
            Write-Log "[$Name] Attempt $attempt/$MaxAttempts : Resuming from $ResumeCfg"
            & $LerobotTrain "--config_path=$ResumeCfg" "--resume=true" 2>&1 | Tee-Object -FilePath $LogFile -Append
        }
        else {
            if (Test-Path $OutputDir) {
                Write-Log "[$Name] Attempt $attempt/$MaxAttempts : Cleaning incomplete output dir $OutputDir"
                Remove-Item -Recurse -Force $OutputDir
            }
            Write-Log "[$Name] Attempt $attempt/$MaxAttempts : Starting fresh training ($Steps steps) -> $OutputDir"
            $CommonArgs = @(
                "--env.type=aloha",
                "--env.task=AlohaTransferCube-v0",
                "--dataset.video_backend=pyav",
                "--output_dir=$OutputDir",
                "--batch_size=8",
                "--num_workers=0",
                "--steps=$Steps",
                "--log_freq=200",
                "--save_freq=5000",
                "--env_eval_freq=10000",
                "--eval.n_episodes=20",
                "--eval.batch_size=4",
                "--eval.use_async_envs=false",
                "--policy.device=cuda",
                "--policy.push_to_hub=false",
                "--trackio.enable=false"
            )
            $AllArgs = $CommonArgs + $ExtraArgs
            & $LerobotTrain @AllArgs 2>&1 | Tee-Object -FilePath $LogFile -Append
        }

        $exitCode = $LASTEXITCODE
        if ($exitCode -eq 0 -and (Test-Path $FinalModel)) {
            Write-Log "[$Name] SUCCESS: Completed $Steps-step training."
            return $true
        }
        Write-Log "[$Name] WARNING: Exit code $exitCode on attempt $attempt."
        Start-Sleep -Seconds 5
    }

    Write-Log "[$Name] FAILED after $MaxAttempts attempts."
    return $false
}

function Invoke-Eval {
    param(
        [string]$Name,
        [string]$PolicyPath,
        [string]$OutputDir,
        [string]$Conditions,
        [int]$NEpisodes = 20,
        [int]$SaveVideos = 3,
        [string[]]$ExtraArgs = @()
    )

    $SummaryFile = Join-Path $OutputDir "summary.csv"
    if (Test-Path $SummaryFile) {
        Write-Log "[$Name] SKIP eval: summary.csv already exists at $SummaryFile"
        return $true
    }
    if (-not (Test-Path $PolicyPath)) {
        Write-Log "[$Name] SKIP eval: policy not found at $PolicyPath"
        return $false
    }

    Write-Log "[$Name] Running eval ($Conditions, n=$NEpisodes) -> $OutputDir"
    $EvalArgs = @(
        $EvalScript,
        "--task", "gym_aloha/AlohaTransferCube-v0",
        "--policy_path", $PolicyPath,
        "--n_episodes", "$NEpisodes",
        "--save_videos", "$SaveVideos",
        "--conditions", $Conditions,
        "--output_dir", $OutputDir
    ) + $ExtraArgs

    & $PythonExe @EvalArgs 2>&1 | Tee-Object -FilePath $LogFile -Append
    $exitCode = $LASTEXITCODE
    if ($exitCode -eq 0 -and (Test-Path $SummaryFile)) {
        Write-Log "[$Name] Eval SUCCESS."
        return $true
    }
    Write-Log "[$Name] Eval FAILED (exit=$exitCode)."
    return $false
}

Write-Log "=== Starting Closing Experiment Queue (Mix-100: 50 Scripted + 50 DR, ACT Photo 20K) ==="

# ------------------------------------------------------------------------------
# Stage 0: Merge 50 Scripted + 50 DR into pure H.264 LeRobotDataset v3.0 (100 eps)
# ------------------------------------------------------------------------------
$MixDir = "D:\embodied_proj\datasets\aloha_sim_transfer_cube_mix100"
$MixStats = Join-Path $MixDir "meta\stats.json"
if (-not (Test-Path $MixStats)) {
    if (Test-Path $MixDir) {
        Write-Log "[Stage0_Merge] Cleaning partial mix100 dir $MixDir"
        Remove-Item -Recurse -Force $MixDir
    }
    Write-Log "[Stage0_Merge] Running merge_lerobot_datasets.py -> $MixDir"
    & $PythonExe $MergeScript "--output_dir" $MixDir 2>&1 | Tee-Object -FilePath $LogFile -Append
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $MixStats)) {
        Write-Log "[Stage0_Merge] FAILED (exit=$LASTEXITCODE). Aborting queue."
        exit 1
    }
    Write-Log "[Stage0_Merge] SUCCESS: Mix-100 dataset created."
}
else {
    Write-Log "[Stage0_Merge] SKIP: stats.json already exists at $MixStats"
}

# ------------------------------------------------------------------------------
# Stage 1: Train ACT Photo-Only on Mix-100 (20K steps)
# ------------------------------------------------------------------------------
$PhotoTfsJson = '{"brightness":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":[0.8,1.2]}},"contrast":{"weight":1.0,"type":"ColorJitter","kwargs":{"contrast":[0.8,1.2]}},"saturation":{"weight":1.0,"type":"ColorJitter","kwargs":{"saturation":[0.5,1.5]}},"hue":{"weight":1.0,"type":"ColorJitter","kwargs":{"hue":[-0.05,0.05]}},"sharpness":{"weight":1.0,"type":"SharpnessJitter","kwargs":{"sharpness":[0.5,1.5]}}}'
$OutDir = "D:\embodied_proj\outputs\act_mix100_photo_20k"
$okTrain = Invoke-Train -Name "Mix100_ACT_Photo_20K" -OutputDir $OutDir -Steps 20000 -ExtraArgs @(
    "--policy.type=act",
    "--dataset.repo_id=local/aloha_sim_transfer_cube_mix100",
    "--dataset.root=$MixDir",
    "--dataset.image_transforms.enable=true",
    "--dataset.image_transforms.tfs=$PhotoTfsJson"
)

# ------------------------------------------------------------------------------
# Stage 2: Full 4-condition OOD + Smoothness + Latency Eval (400 steps, n=20)
# ------------------------------------------------------------------------------
if ($okTrain) {
    $PolicyPath = Join-Path $OutDir "checkpoints\020000\pretrained_model"
    Invoke-Eval -Name "Mix100_Eval_OpenLoop" -PolicyPath $PolicyPath -OutputDir "D:\embodied_proj\outputs\day6_eval_mix100_openloop" -Conditions "id,ood_pos,visual_perturb,physics_perturb" -NEpisodes 20 -SaveVideos 3 | Out-Null
    Invoke-Eval -Name "Mix100_Eval_RHC20" -PolicyPath $PolicyPath -OutputDir "D:\embodied_proj\outputs\day6_eval_mix100_rhc20" -Conditions "id,ood_pos,visual_perturb,physics_perturb" -NEpisodes 20 -SaveVideos 3 -ExtraArgs @("--n_action_steps", "20") | Out-Null
    Invoke-Eval -Name "Mix100_Eval_TE" -PolicyPath $PolicyPath -OutputDir "D:\embodied_proj\outputs\day6_eval_mix100_te" -Conditions "id,physics_perturb" -NEpisodes 20 -SaveVideos 3 -ExtraArgs @("--temporal_ensemble_coeff", "0.01") | Out-Null
}

Write-Log "=== Closing Experiment Queue (Mix-100) Finished ==="
