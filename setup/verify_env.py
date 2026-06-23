# D:\SVAM\scripts\verify_env.py
# Verifies that every required package is installed correctly
# and that CUDA / GPU is accessible for training

import sys
import importlib

print("\n" + "=" * 60)
print("  SVAM-AiMapper — Environment Verification")
print("=" * 60)

# ── Python version ─────────────────────────────────────────────
print(f"\n  Python : {sys.version.split()[0]}")
if sys.version_info < (3, 9):
    print("  WARNING: Python 3.9+ recommended. You have an older version.")

# ── Package checks ─────────────────────────────────────────────
packages = {
    # name to import        : display label
    "torch"                 : "PyTorch",
    "torchvision"           : "TorchVision",
    "rasterio"              : "Rasterio",
    "geopandas"             : "GeoPandas",
    "shapely"               : "Shapely",
    "pyproj"                : "PyProj",
    "cv2"                   : "OpenCV",
    "PIL"                   : "Pillow",
    "skimage"               : "scikit-image",
    "ultralytics"           : "Ultralytics (YOLO)",
    "timm"                  : "TIMM",
    "segmentation_models_pytorch": "SMP",
    "albumentations"        : "Albumentations",
    "numpy"                 : "NumPy",
    "pandas"                : "Pandas",
    "matplotlib"            : "Matplotlib",
    "tqdm"                  : "TQDM",
    "yaml"                  : "PyYAML",
    "scipy"                 : "SciPy",
    "tensorboard"           : "TensorBoard",
    "fastapi"               : "FastAPI",
    "geojson"               : "GeoJSON",
    "einops"                : "Einops",
    "transformers"          : "Transformers (HuggingFace)",
    "accelerate"            : "Accelerate",
}

print("\n  Package Status:")
print("  " + "-" * 50)

all_ok    = True
failed    = []
succeeded = []

for pkg, label in packages.items():
    try:
        mod = importlib.import_module(pkg)
        ver = getattr(mod, "__version__", "installed")
        print(f"  {'OK':<6} {label:<35} {ver}")
        succeeded.append(label)
    except ImportError:
        print(f"  {'FAIL':<6} {label:<35} NOT FOUND")
        failed.append(label)
        all_ok = False

# ── SAM 2 check ────────────────────────────────────────────────
print()
try:
    from sam2.build_sam import build_sam2
    print(f"  {'OK':<6} {'SAM 2':<35} installed")
    succeeded.append("SAM 2")
except ImportError:
    print(f"  {'WARN':<6} {'SAM 2':<35} not installed (install after env setup)")

# ── GPU / CUDA check ───────────────────────────────────────────
print("\n  " + "-" * 50)
print("  GPU / CUDA Status:")
print("  " + "-" * 50)

try:
    import torch

    cuda_available = torch.cuda.is_available()
    print(f"\n  CUDA available    : {cuda_available}")

    if cuda_available:
        n_gpus = torch.cuda.device_count()
        print(f"  GPU count         : {n_gpus}")
        for i in range(n_gpus):
            name   = torch.cuda.get_device_name(i)
            total  = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"  GPU {i}             : {name}")
            print(f"  VRAM              : {total:.1f} GB")

        print(f"\n  CUDA version      : {torch.version.cuda}")
        print(f"  cuDNN version     : {torch.backends.cudnn.version()}")
        print(f"  cuDNN enabled     : {torch.backends.cudnn.enabled}")

        # quick tensor test on GPU
        x = torch.randn(1000, 1000).cuda()
        y = torch.matmul(x, x)
        torch.cuda.synchronize()
        print(f"\n  GPU tensor test   : PASSED (1000x1000 matmul OK)")

        # VRAM for A4000 check
        props   = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / 1e9
        if vram_gb >= 15:
            print(f"  VRAM check        : GOOD ({vram_gb:.1f}GB >= 15GB, A4000 confirmed)")
        else:
            print(f"  VRAM check        : WARNING ({vram_gb:.1f}GB — less than expected for A4000)")
    else:
        print("\n  WARNING: CUDA not available.")
        print("  Check: NVIDIA driver installed? CUDA 12.1 toolkit installed?")
        print("  Driver download : https://www.nvidia.com/Download/index.aspx")

except Exception as e:
    print(f"  ERROR during GPU check: {e}")

# ── Geospatial quick test ──────────────────────────────────────
print("\n  " + "-" * 50)
print("  Geospatial Stack Test:")
print("  " + "-" * 50)

try:
    import rasterio
    from rasterio.crs import CRS
    crs_utm43 = CRS.from_epsg(32643)
    crs_utm44 = CRS.from_epsg(32644)
    print(f"\n  EPSG:32643 (PB)   : {crs_utm43.name}")
    print(f"  EPSG:32644 (CG)   : {crs_utm44.name}")
    print(f"  Rasterio CRS test : PASSED")
except Exception as e:
    print(f"  Rasterio CRS test : FAILED — {e}")

try:
    import geopandas as gpd
    from shapely.geometry import box
    gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
    gdf_proj = gdf.to_crs("EPSG:32643")
    print(f"  GeoPandas reproject test : PASSED")
except Exception as e:
    print(f"  GeoPandas reproject test : FAILED — {e}")

# ── Summary ────────────────────────────────────────────────────
print("\n  " + "=" * 50)
print("  Summary")
print("  " + "=" * 50)
print(f"\n  Packages OK   : {len(succeeded)}")
print(f"  Packages FAIL : {len(failed)}")

if failed:
    print(f"\n  Failed packages:")
    for pkg in failed:
        print(f"    - {pkg}")
    print("\n  Re-run: pip install <package_name>")
else:
    print("\n  All packages installed correctly.")

if all_ok:
    print("\n  Environment is READY for SVAM-AiMapper training.")
    print("  Next step: Copy village data, then run 01_crs_audit.py")
else:
    print("\n  Fix failed packages before proceeding.")

print("\n" + "=" * 60 + "\n")
