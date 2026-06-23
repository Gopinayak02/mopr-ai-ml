@echo off
:: ============================================================
::  SVAM-AiMapper Environment Setup
::  Run in: Anaconda Prompt (as Administrator)
::  Command: cd D:\SVAM && setup_svam_conda.bat
:: ============================================================

title SVAM-AiMapper Conda Setup
color 0A

echo.
echo  =====================================================
echo   SVAM-AiMapper -- Conda Environment Setup
echo   Target  : D:\SVAM\
echo   Env     : svam_env
echo   GPU     : NVIDIA RTX A4000 (16GB VRAM)
echo  =====================================================
echo.

:: ── Step 0: Verify conda is available ────────────────────────
echo [STEP 0] Checking conda...
conda --version >nul 2>&1
if errorlevel 1 (
    echo   ERROR: conda not found.
    echo   Open Anaconda Prompt, not regular CMD.
    pause
    exit /b 1
)
conda --version
echo   Conda OK.
echo.

:: ── Step 1: Create D:\SVAM folders ───────────────────────────
echo [STEP 1] Creating D:\SVAM project root...
if not exist D:\SVAM         mkdir D:\SVAM
if not exist D:\SVAM\scripts mkdir D:\SVAM\scripts
echo   Done.
echo.

:: ── Step 2: Create conda environment (Python 3.10) ───────────
echo [STEP 2] Creating conda environment 'svam_env' with Python 3.10...
conda env list | findstr "svam_env" >nul 2>&1
if not errorlevel 1 (
    echo   'svam_env' already exists. Skipping creation.
    echo   To rebuild from scratch run: conda env remove -n svam_env
) else (
    conda create -n svam_env python=3.10 -y
    echo   Environment created.
)
echo.

:: ── Step 3: Activate svam_env ────────────────────────────────
echo [STEP 3] Activating svam_env...
call conda activate svam_env
echo   Activated: svam_env
echo.

:: ── Step 4: Install GDAL / Rasterio via conda-forge ─────────
echo [STEP 4] Installing geospatial stack via conda-forge...
echo   (GDAL on Windows must use conda-forge -- not pip)
conda install -c conda-forge ^
    gdal ^
    rasterio ^
    geopandas ^
    shapely ^
    pyproj ^
    fiona ^
    rtree ^
    libspatialindex ^
    -y
echo.

:: ── Step 5: PyTorch with CUDA 12.1 ───────────────────────────
echo [STEP 5] Installing PyTorch 2.3 + CUDA 12.1...
echo   Downloading ~2.5GB, please wait...
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121
echo.

:: ── Step 6: Computer vision ───────────────────────────────────
echo [STEP 6] Installing computer vision libraries...
pip install ^
    opencv-python==4.9.0.80 ^
    Pillow==10.3.0 ^
    scikit-image==0.22.0 ^
    imageio==2.34.0
echo.

:: ── Step 7: Deep learning models ─────────────────────────────
echo [STEP 7] Installing deep learning model libraries...
pip install ^
    ultralytics==8.2.0 ^
    timm==1.0.3 ^
    segmentation-models-pytorch==0.3.3 ^
    einops==0.8.0 ^
    transformers==4.41.0 ^
    accelerate==0.30.0
echo.

:: ── Step 8: Data / augmentation ──────────────────────────────
echo [STEP 8] Installing data and augmentation libraries...
pip install ^
    albumentations==1.4.6 ^
    numpy==1.26.4 ^
    pandas==2.2.2 ^
    matplotlib==3.9.0 ^
    seaborn==0.13.2 ^
    tqdm==4.66.4 ^
    pyyaml==6.0.1 ^
    scipy==1.13.0
echo.

:: ── Step 9: Training / logging ───────────────────────────────
echo [STEP 9] Installing training utilities...
pip install ^
    tensorboard==2.17.0 ^
    wandb==0.17.0 ^
    pytest==8.2.0
echo.

:: ── Step 10: SAM 2 ───────────────────────────────────────────
echo [STEP 10] Installing SAM 2 from GitHub...
pip install git+https://github.com/facebookresearch/sam2.git
echo.

:: ── Step 11: Export / API ─────────────────────────────────────
echo [STEP 11] Installing export and API libraries...
pip install ^
    fastapi==0.111.0 ^
    uvicorn==0.29.0 ^
    python-multipart==0.0.9 ^
    pycocotools==2.0.7 ^
    geojson==3.1.0
echo.

:: ── Step 12: Jupyter ─────────────────────────────────────────
echo [STEP 12] Installing JupyterLab and registering kernel...
pip install jupyterlab==4.2.0 ipywidgets==8.1.3 ipykernel==6.29.4
python -m ipykernel install --user --name=svam_env --display-name "SVAM (Python 3.10)"
echo.

:: ── Step 13: Create folder structure ─────────────────────────
echo [STEP 13] Creating village folder structure...
python D:\SVAM\scripts\setup_folders.py
echo.

:: ── Step 14: Save environment snapshot ───────────────────────
echo [STEP 14] Saving environment snapshots...
conda env export > D:\SVAM\environment.yml
pip freeze        > D:\SVAM\requirements.txt
echo   Saved: D:\SVAM\environment.yml
echo   Saved: D:\SVAM\requirements.txt
echo.

:: ── Step 15: Verify ──────────────────────────────────────────
echo [STEP 15] Running environment verification...
python D:\SVAM\scripts\verify_env.py
echo.

echo  =====================================================
echo   Setup complete!
echo.
echo   To activate this environment anytime:
echo     conda activate svam_env
echo     cd D:\SVAM
echo.
echo   To start Jupyter Lab:
echo     jupyter lab --notebook-dir=D:\SVAM
echo  =====================================================
pause
