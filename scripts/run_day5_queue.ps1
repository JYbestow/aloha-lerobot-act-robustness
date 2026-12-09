$ErrorActionPreference = "Continue"

$LerobotTrain = "D:\envs\lerobot-py312-cu128\Scripts\lerobot-train.exe"
$PythonExe = "D:\envs\lerobot-py312-cu128\Scripts\python.exe"
$EvalScript = "D:\embodied_proj\aloha-lerobot-act-robustness\scripts\eval_perturbed.py"
$LogFile = "D:\embodied_proj\outputs\day5_queue.log"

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
                Write-Log "[$Name] Attempt $attempt/$MaxAttempts : Cleaning incomplete output dir $OutputDir (no valid checkpoint)"
                Remove-Item -Recurse -Force $OutputDir
            }
            Write-Log "[$Name] Attempt $attempt/$MaxAttempts : Starting fresh training ($Steps steps) -> $OutputDir"
            $CommonArgs = @(
                "--env.type=aloha",
                "--env.task=AlohaInsertion-v0",
                "--dataset.video_backend=pyav",
                "--output_dir=$OutputDir",
                "--batch_size=8",
                "--num_workers=0",
                "--steps=$Steps",
                "--log_freq=200",
                "--save_freq=5000",
                "--env_eval_freq=$Steps",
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
        "--task", "gym_aloha/AlohaInsertion-v0",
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

Write-Log "=== Starting Day 5 Unattended Queue (AlohaInsertion-v0: ACT 10K + Diffusion 20K) ==="

# ------------------------------------------------------------------------------
# Exp A: ACT 10K on AlohaInsertion-v0 (Precision Peg-in-Hole)
# ------------------------------------------------------------------------------
$ExpADir = "D:\embodied_proj\outputs\act_insertion_10k"
$okA = Invoke-Train -Name "ExpA_Insertion_ACT_10K" -OutputDir $ExpADir -Steps 10000 -ExtraArgs @(
    "--policy.type=act",
    "--dataset.repo_id=lerobot/aloha_sim_insertion_scripted",
    "--dataset.root=D:\embodied_proj\datasets\aloha_sim_insertion_scripted"
)
if ($okA) {
    $PolicyA = Join-Path $ExpADir "checkpoints\010000\pretrained_model"
    Invoke-Eval -Name "ExpA_Eval_OpenLoop" -PolicyPath $PolicyA -OutputDir "D:\embodied_proj\outputs\day5_eval_insertion_act_openloop" -Conditions "id,ood_pos,visual_perturb,physics_perturb" -NEpisodes 20 -SaveVideos 3 | Out-Null
    Invoke-Eval -Name "ExpA_Eval_RHC20" -PolicyPath $PolicyA -OutputDir "D:\embodied_proj\outputs\day5_eval_insertion_act_rhc20" -Conditions "id,ood_pos,visual_perturb,physics_perturb" -NEpisodes 20 -SaveVideos 3 -ExtraArgs @("--n_action_steps", "20") | Out-Null
    Invoke-Eval -Name "ExpA_Eval_TE" -PolicyPath $PolicyA -OutputDir "D:\embodied_proj\outputs\day5_eval_insertion_act_te" -Conditions "id" -NEpisodes 20 -SaveVideos 3 -ExtraArgs @("--temporal_ensemble_coeff", "0.01") | Out-Null
}

# ------------------------------------------------------------------------------
# Exp B: Diffusion Policy 20K on AlohaInsertion-v0 (76.4M params, 4.91 GB VRAM)
# ------------------------------------------------------------------------------
$ExpBDir = "D:\embodied_proj\outputs\diffusion_insertion_20k"
$okB = Invoke-Train -Name "ExpB_Insertion_Diffusion_20K" -OutputDir $ExpBDir -Steps 20000 -ExtraArgs @(
    "--policy.type=diffusion",
    "--policy.resize_shape=[240,320]",
    "--policy.down_dims=[256,512,1024]",
    "--dataset.repo_id=lerobot/aloha_sim_insertion_scripted",
    "--dataset.root=D:\embodied_proj\datasets\aloha_sim_insertion_scripted"
)
if ($okB) {
    $PolicyB = Join-Path $ExpBDir "checkpoints\020000\pretrained_model"
    Invoke-Eval -Name "ExpB_Eval_20K_DDIM16" -PolicyPath $PolicyB -OutputDir "D:\embodied_proj\outputs\day5_eval_insertion_diff_ddim16" -Conditions "id,ood_pos,visual_perturb,physics_perturb" -NEpisodes 20 -SaveVideos 3 -ExtraArgs @("--noise_scheduler_type", "DDIM", "--num_inference_steps", "16") | Out-Null
    Invoke-Eval -Name "ExpB_Eval_20K_DDPM100" -PolicyPath $PolicyB -OutputDir "D:\embodied_proj\outputs\day5_eval_insertion_diff_ddpm100" -Conditions "id" -NEpisodes 20 -SaveVideos 3 -ExtraArgs @("--noise_scheduler_type", "DDPM", "--num_inference_steps", "100") | Out-Null
}

Write-Log "=== Day 5 Unattended Queue Finished ==="
