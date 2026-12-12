#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Isolated Tiny-Level Model Orchestrator:
1. Waits for remote PP-OCRv6 Tiny Recognition training (rec_tiny -> output/rec_finetune_tiny/)
2. Launches & waits for remote PP-OCRv6 Tiny Detection training (det_tiny -> output/det_finetune_tiny/)
3. Pulls ONLY tiny checkpoints and logs to local output/rec_finetune_tiny/ and output/det_finetune_tiny/
4. Exports Tiny models to isolated output/inference_tiny/
5. Runs isolated GT crop diagnosis, full E2E evaluation (Tiny Det + Tiny Rec, and Hybrid Small Det + Tiny Rec),
   and pure prediction visualizations into output/evaluation_results_tiny/
"""

import os
import sys
import time
import shutil
import subprocess

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def run_cmd(cmd_list, check=True):
    print(f"\n[EXEC] {' '.join(cmd_list)}", flush=True)
    res = subprocess.run(cmd_list, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.stdout:
        print(res.stdout, flush=True)
    if res.stderr:
        print(res.stderr, file=sys.stderr, flush=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed with code {res.returncode}: {' '.join(cmd_list)}")
    return res


def get_remote_training_status():
    cmd = ["powershell", "-ExecutionPolicy", "Bypass", "-File", "scripts\\remote_4060.ps1", "-Action", "status"]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = res.stdout
    is_running = ("Status    : RUNNING" in out)
    latest_logs = []
    for line in out.splitlines():
        if "epoch:" in line or "cur metric" in line or "best metric" in line:
            latest_logs.append(line.strip())
    return is_running, out, latest_logs


def wait_for_training(task_label, poll_interval_sec=15):
    print(f"\n[MONITOR] Monitoring remote {task_label} training...", flush=True)
    time.sleep(3)
    last_reported_line = ""
    while True:
        is_running, raw_out, log_snippets = get_remote_training_status()
        current_progress = ""
        for line in reversed(log_snippets):
            if "epoch:" in line or "best metric" in line or "cur metric" in line:
                current_progress = line
                break
        if current_progress and current_progress != last_reported_line:
            print(f"  [{task_label}] {current_progress}", flush=True)
            last_reported_line = current_progress
        if not is_running:
            print(f"\n[OK] Remote {task_label} training completed!", flush=True)
            break
        time.sleep(poll_interval_sec)


def pull_tiny_outputs():
    remote_out = os.environ.get("PADDLEOCR_REMOTE_OUTPUT", "")
    if not remote_out:
        remote_host = os.environ.get("PADDLEOCR_REMOTE_IP") or os.environ.get("PADDLEOCR_REMOTE_HOST")
        remote_path = os.environ.get("PADDLEOCR_REMOTE_PATH", r"D:\projects\PADDLEOCRTRAIN")
        if remote_host:
            share_path = remote_path.replace(":", "$", 1) if len(remote_path) > 1 and remote_path[1] == ":" else remote_path
            remote_out = f"\\\\{remote_host}\\{share_path}\\output"
    if not remote_out:
        run_cmd(["powershell", "-ExecutionPolicy", "Bypass", "-File", "scripts\\remote_4060.ps1", "-Action", "sync-pull"])
        return
    local_out = os.path.abspath("output")
    for sub in ["rec_finetune_tiny", "det_finetune_tiny", "logs"]:
        src = os.path.join(remote_out, sub)
        dst = os.path.join(local_out, sub)
        if os.path.exists(src):
            os.makedirs(dst, exist_ok=True)
            cmd = ["robocopy", src, dst, "/E", "/XO", "/FFT", "/R:2", "/W:1", "/MT:8", "/NFL", "/NDL", "/NJH", "/NJS"]
            subprocess.run(cmd)
            print(f"  [Pulled] {src} -> {dst}", flush=True)


def main():
    print("=" * 70, flush=True)
    print("   ISOLATED TINY-LEVEL MODEL TRAINING & EVALUATION PIPELINE", flush=True)
    print("=" * 70, flush=True)

    # 1. Wait for Recognition (Tiny) training (already started)
    is_running, _, _ = get_remote_training_status()
    if not is_running and not os.path.exists(os.path.join("output", "rec_finetune_tiny", "best_accuracy.pdparams")):
        print("\n>>> STEP 1: Launching Remote Tiny Recognition Training...", flush=True)
        run_cmd(["powershell", "-ExecutionPolicy", "Bypass", "-File", "scripts\\remote_4060.ps1", "-Action", "start-train-rec", "-Profile", "tiny"])
    wait_for_training("Tiny Recognition (PP-OCRv6_tiny_rec)", poll_interval_sec=15)

    # 2. Launch & Wait for Detection (Tiny) training
    print("\n>>> STEP 2: Launching Remote Tiny Detection Training...", flush=True)
    run_cmd(["powershell", "-ExecutionPolicy", "Bypass", "-File", "scripts\\remote_4060.ps1", "-Action", "start-train-det", "-ExtraArgs", "tiny"])
    wait_for_training("Tiny Detection (PP-OCRv6_tiny_det)", poll_interval_sec=15)

    # 3. Pull ONLY tiny outputs
    print("\n>>> STEP 3: Pulling Tiny Checkpoints and Logs to Isolated Local Folders...", flush=True)
    pull_tiny_outputs()

    # 4. Export Tiny Models to output/inference_tiny
    print("\n>>> STEP 4: Exporting Tiny Models to output/inference_tiny...", flush=True)
    py_exe = r".venv\Scripts\python.exe"
    run_cmd([
        py_exe, "-X", "utf8", "-u", "tools\\export_model.py",
        "--type", "rec",
        "--config", "configs\\rec\\PP-OCRv6_keyboard_finetune_tiny.yml",
        "--checkpoint", "output\\rec_finetune_tiny\\best_accuracy",
        "--output_dir", "output\\inference_tiny"
    ])
    run_cmd([
        py_exe, "-X", "utf8", "-u", "tools\\export_model.py",
        "--type", "det",
        "--config", "configs\\det\\PP-OCRv6_det_keyboard_finetune_tiny.yml",
        "--checkpoint", "output\\det_finetune_tiny\\best_accuracy",
        "--output_dir", "output\\inference_tiny"
    ])

    # 5. Evaluate Isolated GT Crop Accuracy for Tiny Rec
    print("\n>>> STEP 5: Diagnosing Isolated GT Crop Accuracy (Tiny Rec)...", flush=True)
    run_cmd([
        py_exe, "-X", "utf8", "-u", "scripts\\diagnose_recognition_errors.py",
        "--det-xml", "output\\inference_tiny\\det\\det_openvino.xml",
        "--rec-xml", "output\\inference_tiny\\rec\\rec_openvino.xml",
        "--out-file", "output\\evaluation_results_tiny\\diagnostic_gt_crops.txt"
    ])

    # 6. Evaluate End-to-End (Tiny Det + Tiny Rec) -> output/evaluation_results_tiny
    print("\n>>> STEP 6: Evaluating End-to-End (Tiny Det + Tiny Rec)...", flush=True)
    run_cmd([
        py_exe, "-X", "utf8", "-u", "scripts\\evaluate_and_visualize.py",
        "--det-xml", "output\\inference_tiny\\det\\det_openvino.xml",
        "--rec-xml", "output\\inference_tiny\\rec\\rec_openvino.xml",
        "--out-dir", "output\\evaluation_results_tiny"
    ])

    # 7. Generate Pure Prediction Visualizations -> output/evaluation_results_tiny/vis_preds_only
    print("\n>>> STEP 7: Generating Pure Prediction Visualizations (Tiny Det + Tiny Rec)...", flush=True)
    run_cmd([
        py_exe, "-X", "utf8", "-u", "scripts\\visualize_predictions_only.py",
        "--det-xml", "output\\inference_tiny\\det\\det_openvino.xml",
        "--rec-xml", "output\\inference_tiny\\rec\\rec_openvino.xml",
        "--out-dir", "output\\evaluation_results_tiny\\vis_preds_only"
    ])

    # 8. Evaluate Hybrid (Small Det + Tiny Rec) -> output/evaluation_results_tiny/hybrid_small_det_tiny_rec
    print("\n>>> STEP 8: Evaluating Hybrid (Small Det + Tiny Rec) for Ablation Comparison...", flush=True)
    run_cmd([
        py_exe, "-X", "utf8", "-u", "scripts\\evaluate_and_visualize.py",
        "--det-xml", "output\\inference\\det\\det_openvino.xml",
        "--rec-xml", "output\\inference_tiny\\rec\\rec_openvino.xml",
        "--out-dir", "output\\evaluation_results_tiny\\hybrid_small_det_tiny_rec"
    ])

    print("\n" + "=" * 70, flush=True)
    print("[SUCCESS] Tiny-level training, export, and isolated evaluations complete!", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
