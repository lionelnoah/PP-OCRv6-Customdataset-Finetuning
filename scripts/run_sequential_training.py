#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sequential Remote V2 Training & Evaluation Orchestrator (Target: Remote GPU Workstation):
1. PP-OCRv6 V2 Recognition Training (226-char dictionary, [3, 48, 160], warm-started head)
2. DBNet V2 Detection Training (multi-source dataset)
3. Pull V2 checkpoints & logs from remote workstation via SMB/WinRM
4. Export Paddle static inference & OpenVINO IR models + co-located 226-char dict to output/inference_v2/
5. Run end-to-end evaluation & visual predictions on benchmark images
"""

import os
import sys
import time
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
        if "Status    :" in line or "Task Type :" in line or "epoch:" in line or "cur metric" in line or "best metric" in line:
            latest_logs.append(line.strip())

    return is_running, out, latest_logs


def wait_for_training(task_label, poll_interval_sec=20):
    print(f"\n[MONITOR] Monitoring remote {task_label} training...", flush=True)
    time.sleep(5)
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


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-and-pull-only", action="store_true", help="Stop after remote Rec+Det training and sync-pull")
    args = parser.parse_args()

    print("=" * 72, flush=True)
    print("   SEQUENTIAL REMOTE V2 MODEL TRAINING ORCHESTRATION", flush=True)
    print("=" * 72, flush=True)
    print("Task 1: PP-OCRv6 V2 Recognition Training (226-char dict, [3, 48, 160])", flush=True)
    print("Task 2: DBNet V2 Detection Training (3,000 upright multi-source images)", flush=True)
    print("=" * 72, flush=True)

    # 1. Start or Attach to V2 Recognition Training
    is_running, raw_status, _ = get_remote_training_status()
    if is_running and "rec_v2" in raw_status:
        print("\n>>> STEP 1: Attaching to active Remote V2 Recognition Training (rec_v2)...", flush=True)
    else:
        print("\n>>> STEP 1: Launching Remote V2 Recognition Training (PP-OCRv6)...", flush=True)
        run_cmd([
            "powershell", "-ExecutionPolicy", "Bypass", "-File", "scripts\\remote_4060.ps1",
            "-Action", "start-train-rec", "-Profile", "v2",
        ])
    wait_for_training("V2 Recognition (PP-OCRv6)", poll_interval_sec=25)

    # 2. Start V2 Detection Training
    print("\n>>> STEP 2: Launching Remote V2 Detection Training (DBNet)...", flush=True)
    run_cmd([
        "powershell", "-ExecutionPolicy", "Bypass", "-File", "scripts\\remote_4060.ps1",
        "-Action", "start-train-det", "-Profile", "v2",
    ])
    wait_for_training("V2 Detection (DBNet)", poll_interval_sec=25)

    # 3. Pull Checkpoints & Logs
    print("\n>>> STEP 3: Pulling V2 Checkpoints and Logs from remote workstation...", flush=True)
    run_cmd(["powershell", "-ExecutionPolicy", "Bypass", "-File", "scripts\\remote_4060.ps1", "-Action", "sync-pull"])

    if args.train_and_pull_only:
        print("\n[OK] Remote V2 Rec+Det training and checkpoint pull completed!", flush=True)
        return

    # 4. Export V2 Models to output/inference_v2
    print("\n>>> STEP 4: Exporting V2 Models + 226-Char Dict to OpenVINO IR...", flush=True)
    run_cmd([
        ".venv\\Scripts\\python.exe", "tools\\export_model.py",
        "--type", "rec",
        "--config", "configs\\rec\\PP-OCRv6_keyboard_finetune_v2.yml",
        "--checkpoint", "output\\rec_finetune_v2\\best_accuracy",
        "--output_dir", "output\\inference_v2",
    ])
    run_cmd([
        ".venv\\Scripts\\python.exe", "tools\\export_model.py",
        "--type", "det",
        "--config", "configs\\det\\PP-OCRv6_det_keyboard_finetune_v2.yml",
        "--checkpoint", "output\\det_finetune_v2\\best_accuracy",
        "--output_dir", "output\\inference_v2",
    ])

    # 5. Run Evaluation & Visualizations
    print("\n>>> STEP 5: Evaluating V2 on 30 Golden Benchmark Images...", flush=True)
    run_cmd([
        ".venv\\Scripts\\python.exe", "scripts\\evaluate_and_visualize.py",
        "--out-dir", "output\\evaluation_results_v2",
    ])

    print("\n>>> STEP 6: Generating Pure Prediction Visualizations...", flush=True)
    run_cmd([".venv\\Scripts\\python.exe", "scripts\\visualize_predictions_only.py"])

    print("\n" + "=" * 72, flush=True)
    print("[SUCCESS] All V2 sequential remote training, exporting, and evaluations finished!", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
