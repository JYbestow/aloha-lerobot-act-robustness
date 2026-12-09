$ErrorActionPreference = "Continue"

$LerobotTrain = "D:\envs\lerobot-py312-cu128\Scripts\lerobot-train.exe"
$PythonExe = "D:\envs\lerobot-py312-cu128\Scripts\python.exe"
$EvalScript = "D:\embodied_proj\aloha-lerobot-act-robustness\scripts\eval_perturbed.py"
$LogFile = "D:\embodied_proj\outputs\ablation_queue.log"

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

function Invoke-Train10K {
    param(
        [string]$Name,
        [string]$OutputDir,
        [string[]]$ExtraArgs
    )

    $FinalModel = Join-Path $OutputDir "checkpoints\010000\pretrained_model"
    if (Test-Path $FinalModel) {
        Write-Log "[$Name] SKIP: 010000 checkpoint already exists at $FinalModel"
        return $true
    }

    $MaxAttempts = 3
    for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
        $ResumeCfg = Join-Path $OutputDir "checkpoints\005000\pretrained_model\train_config.json"
        if (Test-Path $ResumeCfg) {
            Write-Log "[$Name] Attempt $attempt/$MaxAttempts : Resuming from $ResumeCfg"
            & $LerobotTrain "--config_path=$ResumeCfg" "--resume=true" 2>&1 | Tee-Object -FilePath $LogFile -Append
        }
        else {
            if (Test-Path $OutputDir) {
                Write-Log "[$Name] Attempt $attempt/$MaxAttempts : Cleaning incomplete output dir $OutputDir (no 005000 checkpoint)"
                Remove-Item -Recurse -Force $OutputDir
            }
            Write-Log "[$Name] Attempt $attempt/$MaxAttempts : Starting fresh training -> $OutputDir"
            $CommonArgs = @(
                "--policy.type=act",
                "--env.type=aloha",
                "--env.task=AlohaTransferCube-v0",
                "--dataset.video_backend=pyav",
                "--output_dir=$OutputDir",
                "--batch_size=8",
                "--num_workers=0",
                "--steps=10000",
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
            Write-Log "[$Name] SUCCESS: Completed 10K training."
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
        [string]$ExtraFlag = "",
        [string]$ExtraVal = ""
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
    )
    if ($ExtraFlag -ne "") {
        $EvalArgs += @($ExtraFlag, $ExtraVal)
    }

    & $PythonExe @EvalArgs 2>&1 | Tee-Object -FilePath $LogFile -Append
    $exitCode = $LASTEXITCODE
    if ($exitCode -eq 0 -and (Test-Path $SummaryFile)) {
        Write-Log "[$Name] Eval SUCCESS."
        return $true
    }
    Write-Log "[$Name] Eval FAILED (exit=$exitCode)."
    return $false
}

Write-Log "=== Starting Unattended Ablation Queue ==="

# Exp A: Enhanced v2 (DR 50 eps + Photometric-only image_transforms, NO RandomAffine)
$PhotoTfsJson = '{"brightness":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":[0.8,1.2]}},"contrast":{"weight":1.0,"type":"ColorJitter","kwargs":{"contrast":[0.8,1.2]}},"saturation":{"weight":1.0,"type":"ColorJitter","kwargs":{"saturation":[0.5,1.5]}},"hue":{"weight":1.0,"type":"ColorJitter","kwargs":{"hue":[-0.05,0.05]}},"sharpness":{"weight":1.0,"type":"SharpnessJitter","kwargs":{"sharpness":[0.5,1.5]}}}'
$ExpADir = "D:\embodied_proj\outputs\enhanced_act_dr_v2_photo_10k"
$okA = Invoke-Train10K -Name "ExpA_DR_PhotoOnly" -OutputDir $ExpADir -ExtraArgs @(
    "--dataset.repo_id=local/aloha_sim_transfer_cube_dr",
    "--dataset.root=D:\embodied_proj\datasets\aloha_sim_transfer_cube_dr",
    "--dataset.image_transforms.enable=true",
    "--dataset.image_transforms.tfs=$PhotoTfsJson"
)
if ($okA) {
    $PolicyA = Join-Path $ExpADir "checkpoints\010000\pretrained_model"
    Invoke-Eval -Name "ExpA_Eval_4Cond" -PolicyPath $PolicyA -OutputDir "D:\embodied_proj\outputs\day2_eval_enhanced_v2_photo_10k" -Conditions "id,ood_pos,visual_perturb,physics_perturb" | Out-Null
    Invoke-Eval -Name "ExpA_Eval_TE" -PolicyPath $PolicyA -OutputDir "D:\embodied_proj\outputs\day2_eval_enhanced_v2_photo_10k_te" -Conditions "id,ood_pos" -ExtraFlag "--temporal_ensemble_coeff" -ExtraVal "0.01" | Out-Null
}

# Exp B: Chunk size 50, n_action_steps 50 (scripted 50 eps)
$ExpBDir = "D:\embodied_proj\outputs\ablation_chunk50_10k"
$okB = Invoke-Train10K -Name "ExpB_Chunk50" -OutputDir $ExpBDir -ExtraArgs @(
    "--dataset.repo_id=lerobot/aloha_sim_transfer_cube_scripted",
    "--dataset.root=D:\embodied_proj\datasets\aloha_sim_transfer_cube_scripted",
    "--policy.chunk_size=50",
    "--policy.n_action_steps=50"
)
if ($okB) {
    $PolicyB = Join-Path $ExpBDir "checkpoints\010000\pretrained_model"
    Invoke-Eval -Name "ExpB_Eval" -PolicyPath $PolicyB -OutputDir "D:\embodied_proj\outputs\day3_eval_chunk50_10k" -Conditions "id,ood_pos" | Out-Null
}

# Exp C: Chunk size 10, n_action_steps 10 (scripted 50 eps)
$ExpCDir = "D:\embodied_proj\outputs\ablation_chunk10_10k"
$okC = Invoke-Train10K -Name "ExpC_Chunk10" -OutputDir $ExpCDir -ExtraArgs @(
    "--dataset.repo_id=lerobot/aloha_sim_transfer_cube_scripted",
    "--dataset.root=D:\embodied_proj\datasets\aloha_sim_transfer_cube_scripted",
    "--policy.chunk_size=10",
    "--policy.n_action_steps=10"
)
if ($okC) {
    $PolicyC = Join-Path $ExpCDir "checkpoints\010000\pretrained_model"
    Invoke-Eval -Name "ExpC_Eval" -PolicyPath $PolicyC -OutputDir "D:\embodied_proj\outputs\day3_eval_chunk10_10k" -Conditions "id,ood_pos" | Out-Null
}

# Exp D1: Data scale 25 episodes
$Eps25 = "[" + ((0..24) -join ",") + "]"
$ExpD1Dir = "D:\embodied_proj\outputs\ablation_data25_10k"
$okD1 = Invoke-Train10K -Name "ExpD1_Data25" -OutputDir $ExpD1Dir -ExtraArgs @(
    "--dataset.repo_id=lerobot/aloha_sim_transfer_cube_scripted",
    "--dataset.root=D:\embodied_proj\datasets\aloha_sim_transfer_cube_scripted",
    "--dataset.episodes=$Eps25"
)
if ($okD1) {
    $PolicyD1 = Join-Path $ExpD1Dir "checkpoints\010000\pretrained_model"
    Invoke-Eval -Name "ExpD1_Eval" -PolicyPath $PolicyD1 -OutputDir "D:\embodied_proj\outputs\day3_eval_data25_10k" -Conditions "id" | Out-Null
}

# Exp D2: Data scale 10 episodes
$Eps10 = "[" + ((0..9) -join ",") + "]"
$ExpD2Dir = "D:\embodied_proj\outputs\ablation_data10_10k"
$okD2 = Invoke-Train10K -Name "ExpD2_Data10" -OutputDir $ExpD2Dir -ExtraArgs @(
    "--dataset.repo_id=lerobot/aloha_sim_transfer_cube_scripted",
    "--dataset.root=D:\embodied_proj\datasets\aloha_sim_transfer_cube_scripted",
    "--dataset.episodes=$Eps10"
)
if ($okD2) {
    $PolicyD2 = Join-Path $ExpD2Dir "checkpoints\010000\pretrained_model"
    Invoke-Eval -Name "ExpD2_Eval" -PolicyPath $PolicyD2 -OutputDir "D:\embodied_proj\outputs\day3_eval_data10_10k" -Conditions "id" | Out-Null
}

Write-Log "=== Ablation Queue Finished ==="
