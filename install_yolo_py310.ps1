$ErrorActionPreference = "Stop"

$py = "py"
$version = & $py -3.10 -c "import sys; print(sys.version.split()[0]); print(sys.executable)"
Write-Host "Usando Python 3.10:" -ForegroundColor Cyan
Write-Host $version

Write-Host "`nActualizando pip..." -ForegroundColor Cyan
& $py -3.10 -m pip install --upgrade pip

Write-Host "`nReinstalando PyTorch CUDA 11.8 para Python 3.10..." -ForegroundColor Cyan
& $py -3.10 -m pip uninstall -y torch torchvision torchaudio
& $py -3.10 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

Write-Host "`nInstalando/actualizando Ultralytics..." -ForegroundColor Cyan
& $py -3.10 -m pip install --upgrade ultralytics

Write-Host "`nVerificando ambiente YOLO..." -ForegroundColor Cyan
& $py -3.10 .\check_yolo_env.py
