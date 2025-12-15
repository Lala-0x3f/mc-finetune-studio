[Console]::InputEncoding  = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
chcp 65001 > $null

$ErrorActionPreference = "Stop"

Write-Host "== MC Finetune Studio: CUDA 安装脚本 ==" -ForegroundColor Cyan

if (-not (Test-Path ".\\.venv\\Scripts\\python.exe")) {
  throw "未找到 .\\.venv\\Scripts\\python.exe，请先在仓库根目录创建 venv：python -m venv .venv"
}

Write-Host "[1/3] 检测 NVIDIA-SMI..." -ForegroundColor Cyan
$nvsmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($null -eq $nvsmi) {
  Write-Warning "未找到 nvidia-smi。请确认已安装 NVIDIA 驱动，或在无独显环境下使用 CPU。"
} else {
  nvidia-smi
}

Write-Host "[2/3] 安装 CUDA 版 PyTorch（cu124）..." -ForegroundColor Cyan
& .\\.venv\\Scripts\\pip.exe uninstall -y torch | Out-Host
& .\\.venv\\Scripts\\pip.exe install --index-url https://download.pytorch.org/whl/cu124 torch | Out-Host

Write-Host "[3/4] 安装本项目依赖（包含 GUI/训练/格式支持）..." -ForegroundColor Cyan
& .\\.venv\\Scripts\\pip.exe install -e ".[all]" | Out-Host

Write-Host "[4/4] 验证 torch.cuda.is_available..." -ForegroundColor Cyan
& .\\.venv\\Scripts\\python.exe -c "import torch; print('torch', torch.__version__); print('cuda_available', torch.cuda.is_available()); print('torch_cuda', torch.version.cuda); print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a')" | Out-Host

Write-Host "完成。可运行：mcfs system-info 或启动 GUI 查看设备状态。" -ForegroundColor Green
