$ErrorActionPreference = "Continue"

$LerobotTrain = "D:\envs\lerobot-py312-cu128\Scripts\lerobot-train.exe"
$PythonExe = "D:\envs\lerobot-py312-cu128\Scripts\python.exe"
$EvalScript = "D:\embodied_proj\aloha-lerobot-act-robustness\scripts\eval_perturbed.py"
$LogFile = "D:\embodied_proj\outputs\day4_queue.log"

$env:HF_HUB_DISABLE_XET = "1"
$env:PYTHONUNBUFFERED = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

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
                "--env.task=AlohaTransferCube-v0",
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

Write-Log "=== Starting Day 4 Unattended Queue (ACT Photo + Diffusion Policy 20K) ==="

# ------------------------------------------------------------------------------
# Stage 0: Fast 5-ep Baseline ACT Hz & Chunk-Latency Benchmark (apples-to-apples for Table 3)
# ------------------------------------------------------------------------------
$BaseActPolicy = "D:\embodied_proj\outputs\baseline_act_scripted\checkpoints\010000\pretrained_model"
Invoke-Eval -Name "Bench_ACT_OpenLoop_Hz" -PolicyPath $BaseActPolicy -OutputDir "D:\embodied_proj\outputs\day4_bench_act_openloop_hz" -Conditions "id" -NEpisodes 5 -SaveVideos 0 | Out-Null
Invoke-Eval -Name "Bench_ACT_RHC20_Hz" -PolicyPath $BaseActPolicy -OutputDir "D:\embodied_proj\outputs\day4_bench_act_rhc20_hz" -Conditions "id" -NEpisodes 5 -SaveVideos 0 -ExtraArgs @("--n_action_steps", "20") | Out-Null
Invoke-Eval -Name "Bench_ACT_TE_Hz" -PolicyPath $BaseActPolicy -OutputDir "D:\embodied_proj\outputs\day4_bench_act_te_hz" -Conditions "id" -NEpisodes 5 -SaveVideos 0 -ExtraArgs @("--temporal_ensemble_coeff", "0.01") | Out-Null

# ------------------------------------------------------------------------------
# Stage 1 (Exp 1): ACT on dense 50-ep Scripted + Photometric-Only Augmentation (10K steps)
# ------------------------------------------------------------------------------
$PhotoTfsJson = '{"brightness":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":[0.8,1.2]}},"contrast":{"weight":1.0,"type":"ColorJitter","kwargs":{"contrast":[0.8,1.2]}},"saturation":{"weight":1.0,"type":"ColorJitter","kwargs":{"saturation":[0.5,1.5]}},"hue":{"weight":1.0,"type":"ColorJitter","kwargs":{"hue":[-0.05,0.05]}},"sharpness":{"weight":1.0,"type":"SharpnessJitter","kwargs":{"sharpness":[0.5,1.5]}}}'
$Exp1Dir = "D:\embodied_proj\outputs\act_scripted_photo_10k"
$ok1 = Invoke-Train -Name "Exp1_ACT_Scripted_Photo" -OutputDir $Exp1Dir -Steps 10000 -ExtraArgs @(
    "--policy.type=act",
    "--dataset.repo_id=lerobot/aloha_sim_transfer_cube_scripted",
    "--dataset.root=D:\embodied_proj\datasets\aloha_sim_transfer_cube_scripted",
    "--dataset.image_transforms.enable=true",
    "--dataset.image_transforms.tfs=$PhotoTfsJson"
)
if ($ok1) {
    $Policy1 = Join-Path $Exp1Dir "checkpoints\010000\pretrained_model"
    Invoke-Eval -Name "Exp1_Eval_OpenLoop" -PolicyPath $Policy1 -OutputDir "D:\embodied_proj\outputs\day4_eval_act_photo_openloop" -Conditions "id,ood_pos,visual_perturb,physics_perturb" -NEpisodes 20 -SaveVideos 3 | Out-Null
    Invoke-Eval -Name "Exp1_Eval_RHC20" -PolicyPath $Policy1 -OutputDir "D:\embodied_proj\outputs\day4_eval_act_photo_rhc20" -Conditions "id,ood_pos,visual_perturb,physics_perturb" -NEpisodes 20 -SaveVideos 3 -ExtraArgs @("--n_action_steps", "20") | Out-Null
}

# ------------------------------------------------------------------------------
# Stage 2 (Exp 2): Diffusion Policy on Scripted 50 eps (20K steps, 76.4M params, 4.9 GB VRAM)
# ------------------------------------------------------------------------------
$Exp2Dir = "D:\embodied_proj\outputs\diffusion_scripted_20k"
$ok2 = Invoke-Train -Name "Exp2_Diffusion_Scripted_20K" -OutputDir $Exp2Dir -Steps 20000 -ExtraArgs @(
    "--policy.type=diffusion",
    "--policy.resize_shape=[240,320]",
    "--policy.down_dims=[256,512,1024]",
    "--dataset.repo_id=lerobot/aloha_sim_transfer_cube_scripted",
    "--dataset.root=D:\embodied_proj\datasets\aloha_sim_transfer_cube_scripted"
)

# Evaluate 10K checkpoint (exact apples-to-apples 10K step comparison vs ACT) if available
$DiffPolicy10K = Join-Path $Exp2Dir "checkpoints\010000\pretrained_model"
if (Test-Path $DiffPolicy10K) {
    Invoke-Eval -Name "Exp2_Eval_10K_DDIM16" -PolicyPath $DiffPolicy10K -OutputDir "D:\embodied_proj\outputs\day4_eval_diffusion_10k_ddim16" -Conditions "id,ood_pos,visual_perturb,physics_perturb" -NEpisodes 20 -SaveVideos 3 -ExtraArgs @("--noise_scheduler_type", "DDIM", "--num_inference_steps", "16") | Out-Null
}

# Evaluate 20K checkpoint (DDIM-16 4-cond + DDPM-100 ID latency/accuracy comparison)
if ($ok2) {
    $DiffPolicy20K = Join-Path $Exp2Dir "checkpoints\020000\pretrained_model"
    Invoke-Eval -Name "Exp2_Eval_20K_DDIM16" -PolicyPath $DiffPolicy20K -OutputDir "D:\embodied_proj\outputs\day4_eval_diffusion_20k_ddim16" -Conditions "id,ood_pos,visual_perturb,physics_perturb" -NEpisodes 20 -SaveVideos 3 -ExtraArgs @("--noise_scheduler_type", "DDIM", "--num_inference_steps", "16") | Out-Null
    Invoke-Eval -Name "Exp2_Eval_20K_DDPM100" -PolicyPath $DiffPolicy20K -OutputDir "D:\embodied_proj\outputs\day4_eval_diffusion_20k_ddpm100" -Conditions "id" -NEpisodes 20 -SaveVideos 3 -ExtraArgs @("--noise_scheduler_type", "DDPM", "--num_inference_steps", "100") | Out-Null
}

Write-Log "=== Day 4 Unattended Queue Finished ==="
