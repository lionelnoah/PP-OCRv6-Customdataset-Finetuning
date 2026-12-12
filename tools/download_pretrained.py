"""
Official Pretrained Weights Downloader for PP-OCRv6 (and ModelScope / Ecology mirrors).
Supports:
  - PP-OCRv6 Small Rec & Det (Default recommended for Keyboard Fine-Tuning)
  - PP-OCRv6 Medium Rec & Det
  - PP-OCRv6 Tiny Rec & Det
  - ModelScope Official Inference Models (ONNX, OpenVINO, Safetensors)
"""

import os
import sys
import shutil
import urllib.request
import urllib.error

# Official direct training checkpoints (.pdparams) from PaddlePaddle Ecology Repository
PRETRAINED_MODELS = {
    "rec_ppocrv6_small": {
        "url": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_small_rec_pretrained.pdparams",
        "target_file": "weights/PP-OCRv6_small_rec_pretrained.pdparams",
        "description": "PP-OCRv6 Recognition Pretrained Weights (Small / PPLCNetV4 + LightSVTR)",
        "expected_mb": 119.1
    },
    "det_ppocrv6_small": {
        "url": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_small_det_pretrained.pdparams",
        "target_file": "weights/PP-OCRv6_small_det_pretrained.pdparams",
        "description": "PP-OCRv6 Detection Pretrained Weights (Small / PPLCNetV4 + RepLKFPN)",
        "expected_mb": 10.3
    },
    "rec_ppocrv6_medium": {
        "url": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_medium_rec_pretrained.pdparams",
        "target_file": "weights/PP-OCRv6_medium_rec_pretrained.pdparams",
        "description": "PP-OCRv6 Recognition Pretrained Weights (Medium)",
        "expected_mb": 221.9
    },
    "det_ppocrv6_medium": {
        "url": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_medium_det_pretrained.pdparams",
        "target_file": "weights/PP-OCRv6_medium_det_pretrained.pdparams",
        "description": "PP-OCRv6 Detection Pretrained Weights (Medium)",
        "expected_mb": 64.3
    },
    "rec_ppocrv6_tiny": {
        "url": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_tiny_rec_pretrained.pdparams",
        "target_file": "weights/PP-OCRv6_tiny_rec_pretrained.pdparams",
        "description": "PP-OCRv6 Recognition Pretrained Weights (Tiny)",
        "expected_mb": 68.2
    },
    "det_ppocrv6_tiny": {
        "url": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_tiny_det_pretrained.pdparams",
        "target_file": "weights/PP-OCRv6_tiny_det_pretrained.pdparams",
        "description": "PP-OCRv6 Detection Pretrained Weights (Tiny)",
        "expected_mb": 2.0
    }
}

MODELSCOPE_MODELS = {
    "ms_rec_small": "PaddlePaddle/PP-OCRv6_small_rec",
    "ms_det_small": "PaddlePaddle/PP-OCRv6_small_det",
    "ms_rec_small_safetensors": "PaddlePaddle/PP-OCRv6_small_rec_safetensors",
}

def download_file_with_progress(url, dest_path):
    print(f"Downloading from: {url}")
    print(f"Saving to: {dest_path}")
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    temp_path = dest_path + ".tmp"
    try:
        req = urllib.request.Request(
            url, 
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        )
        with urllib.request.urlopen(req) as response, open(temp_path, "wb") as out_file:
            total_size = int(response.info().get("Content-Length", -1))
            downloaded = 0
            block_size = 65536
            while True:
                buffer = response.read(block_size)
                if not buffer:
                    break
                downloaded += len(buffer)
                out_file.write(buffer)
                if total_size > 0:
                    percent = min(100.0, downloaded * 100.0 / total_size)
                    mb_down = downloaded / (1024 * 1024)
                    mb_total = total_size / (1024 * 1024)
                    sys.stdout.write(f"\r  Progress: {percent:.1f}% ({mb_down:.1f}MB / {mb_total:.1f}MB)")
                    sys.stdout.flush()
        print("\n[OK] Download complete.")
        if os.path.exists(dest_path):
            os.remove(dest_path)
        os.rename(temp_path, dest_path)
        return True
    except Exception as e:
        print(f"\n[ERROR] Failed to download {url}: {e}")
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass
        return False

def download_from_modelscope(model_id, target_dir):
    try:
        from modelscope import snapshot_download
        print(f"Downloading {model_id} from ModelScope...")
        cache_path = snapshot_download(model_id)
        print(f"[OK] Downloaded to cache: {cache_path}")
        os.makedirs(target_dir, exist_ok=True)
        for item in os.listdir(cache_path):
            s = os.path.join(cache_path, item)
            d = os.path.join(target_dir, item)
            if os.path.isdir(s):
                shutil.copytree(s, d, dirs_exist_ok=True)
            else:
                shutil.copy2(s, d)
        print(f"[OK] Copied model files to: {target_dir}")
        return True
    except Exception as e:
        print(f"[ERROR] ModelScope download failed: {e}")
        return False

def download_pretrained(model_key=None):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    weights_dir = os.path.join(project_root, "weights")
    os.makedirs(weights_dir, exist_ok=True)

    if model_key and model_key in MODELSCOPE_MODELS:
        ms_id = MODELSCOPE_MODELS[model_key]
        dest = os.path.join(weights_dir, model_key)
        download_from_modelscope(ms_id, dest)
        return

    targets = [model_key] if model_key else ["rec_ppocrv6_small", "det_ppocrv6_small"]

    for key in targets:
        if key not in PRETRAINED_MODELS:
            print(f"[WARN] Unknown model key: '{key}'. Available options: {list(PRETRAINED_MODELS.keys()) + list(MODELSCOPE_MODELS.keys())}")
            continue

        info = PRETRAINED_MODELS[key]
        print("=" * 60)
        print(f"Fetching {info['description']}...")
        dest_file = os.path.join(project_root, info["target_file"])
        
        # Check if already downloaded and valid size
        if os.path.exists(dest_file):
            size_mb = os.path.getsize(dest_file) / (1024 * 1024)
            if size_mb >= info["expected_mb"] * 0.9:
                print(f"[INFO] Weights already exist and verified: {dest_file} ({size_mb:.1f}MB)")
                continue

        success = download_file_with_progress(info["url"], dest_file)
        if success:
            print(f"[SUCCESS] {key} is ready at: {dest_file}")
        else:
            print(f"[TIP] Download failed. You can manually download from:")
            print(f"      {info['url']}")
            print(f"      and place it at: {dest_file}")

if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else None
    download_pretrained(key)
