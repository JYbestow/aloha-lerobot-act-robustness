$ErrorActionPreference = "Stop"
$EvalExe = "D:\envs\lerobot-py312-cu128\Scripts\lerobot-eval.exe"
$TrainedModel = "D:\embodied_proj\outputs\smolvla_transfer_1k\checkpoints\001000\pretrained_model"
$BaselineModel = "D:\embodied_proj\outputs\smolvla_transfer_baseline_adapter"

# Both policies use the same ALOHA feature mapping, tokenizer and dataset statistics.
if (-not (Test-Path -LiteralPath $BaselineModel)) {
    New-Item -ItemType Directory -Path $BaselineModel | Out-Null
    Get-ChildItem -LiteralPath $TrainedModel | Where-Object {
        $_.Name -notin @("model.safetensors", "train_config.json")
    } | Copy-Item -Destination $BaselineModel -Recurse
    New-Item -ItemType HardLink -Path "$BaselineModel\model.safetensors" -Target "D:\embodied_proj\checkpoints\smolvla_base\model.safetensors" | Out-Null
    @{
        weights = "D:\embodied_proj\checkpoints\smolvla_base\model.safetensors"
        processors_and_feature_config = $TrainedModel
        adaptation = "ALOHA single top camera, 14D state/action, ALOHA dataset mean/std, two masked empty cameras"
        task_finetuning_steps = 0
    } | ConvertTo-Json | Set-Content -LiteralPath "$BaselineModel\comparison_provenance.json" -Encoding utf8
}

$Runs = @(
    @{ Name = "smolvla_transfer_baseline_eval20"; Model = $BaselineModel; Seed = 1000 },
    @{ Name = "smolvla_transfer_1k_eval20"; Model = $TrainedModel; Seed = 1000 },
    @{ Name = "smolvla_transfer_5k_eval20"; Model = "D:\embodied_proj\outputs\smolvla_transfer_5k\checkpoints\005000\pretrained_model"; Seed = 1000 },
    @{ Name = "smolvla_transfer_baseline_eval20_seed2000"; Model = $BaselineModel; Seed = 2000 },
    @{ Name = "smolvla_transfer_5k_eval20_seed2000"; Model = "D:\embodied_proj\outputs\smolvla_transfer_5k\checkpoints\005000\pretrained_model"; Seed = 2000 }
)
foreach ($Run in $Runs) {
    $OutputDir = "D:\embodied_proj\outputs\$($Run.Name)"
    if (Test-Path -LiteralPath "$OutputDir\eval_info.json") {
        Write-Output "Completed evaluation exists at $OutputDir"
        continue
    }
    $EvalArgs = @(
        "--policy.path=$($Run.Model)",
        "--env.type=aloha",
        "--env.task=AlohaTransferCube-v0",
        "--eval.n_episodes=20",
        "--eval.batch_size=4",
        "--eval.use_async_envs=false",
        "--output_dir=$OutputDir",
        "--policy.device=cuda",
        '--rename_map={"observation.images.top":"observation.images.camera1"}',
        "--seed=$($Run.Seed)"
    )
    Write-Output "Running $($Run.Name)"
    & $EvalExe @EvalArgs 2>&1 | Out-File -LiteralPath "$OutputDir.log" -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        throw "Evaluation failed. See $OutputDir.log"
    }
    $Result = Get-Content -LiteralPath "$OutputDir\eval_info.json" -Raw | ConvertFrom-Json
    $Result.overall | Select-Object pc_success, n_success, n_episodes, avg_sum_reward, avg_max_reward, eval_s | Format-List
}
