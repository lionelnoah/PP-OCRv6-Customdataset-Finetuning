"""
Model Export Tool:
1. Exports trained dynamic checkpoints to Paddle static inference models (inference.pdmodel / pdiparams)
2. Compiles Paddle static models into OpenVINO Intermediate Representation (IR: .xml and .bin)
3. Co-locates the exact matching keyboard_dict.txt and dynamically generated special_symbol_mapping.json
   inside the exported recognition directory for strict training-to-inference compatibility.
"""

import os
import sys
import json
import shutil
import argparse
import subprocess

__dir__ = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(__dir__, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

PUNCT_PEAK_ORDER = [".", ",", "。", "，", "、", ":", ";", "'", '"', "‘", "’", "“", "”", "-", "—", "_", "…", "·", "(", ")"]


def _to_cpp_utf8_literal(token):
    raw = token.encode("utf-8")
    return "".join(f"\\x{b:02x}" for b in raw)


def generate_special_symbol_mapping(dict_path, out_json_path, model_version="Final_V2_226Dict"):
    """
    Dynamically generates machine-readable special_symbol_mapping.json from dict_path,
    ensuring CTC class IDs and punctuation peak-recovery whitelist indices never drift.
    """
    chars = []
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            c = line.strip("\r\n")
            if c:
                chars.append(c)
    num_dict_lines = len(chars)
    chars_with_space = list(chars) + [" "]
    num_chars_with_space = len(chars_with_space)
    num_ctc_classes = num_chars_with_space + 1  # index 0 is blank

    char_to_list_idx = {ch: idx for idx, ch in enumerate(chars_with_space)}

    whitelist_items = []
    for p_tok in PUNCT_PEAK_ORDER:
        if p_tok in char_to_list_idx:
            c_idx = char_to_list_idx[p_tok]
            whitelist_items.append({
                "token": p_tok,
                "unicode": f"U+{ord(p_tok):04X}",
                "utf8_hex": p_tok.encode("utf-8").hex(),
                "cpp_utf8_literal": _to_cpp_utf8_literal(p_tok),
                "char_list_index": c_idx,
                "ctc_class_id": c_idx + 1,
            })

    whitelist_ctc_ids = sorted(it["ctc_class_id"] for it in whitelist_items)
    whitelist_list_ids = sorted(it["char_list_index"] for it in whitelist_items)

    ctc_index_to_char = [
        {
            "ctc_class_id": 0,
            "char_list_index": -1,
            "token": "<blank>",
            "unicode": "N/A",
            "utf8_hex": "",
            "description": "CTC Blank Token",
        }
    ]
    for list_idx, ch in enumerate(chars_with_space):
        ctc_index_to_char.append({
            "ctc_class_id": list_idx + 1,
            "char_list_index": list_idx,
            "token": ch,
            "unicode": f"U+{ord(ch):04X}",
            "utf8_hex": ch.encode("utf-8").hex(),
            "cpp_utf8_literal": _to_cpp_utf8_literal(ch),
        })

    icon_defs = [
        ("⌫", ["<del>", "<backspace>"], "退格/删除键 (Backspace / Delete)"),
        ("↵", ["<enter>", "<return>"], "回车/换行键 (Enter / Return)"),
        ("⇧", ["<shift>", "<caps>"], "Shift/大小写切换键 (Shift / Caps)"),
        ("␣", ["<space>"], "空格键托盘符号 (Space bar)"),
        ("∨", ["<down>", "<hide>"], "收起/折叠键盘键 (Hide / Dismiss)"),
        ("✕", ["<close>", "<clear>"], "清空/关闭叉号 (Clear / Close)"),
        ("🎤", ["<mic>"], "语音/麦克风图标 (Microphone)"),
    ]
    functional_icon_mappings = [
        {
            "token": tok,
            "unicode": f"U+{ord(tok):04X}",
            "utf8_hex": tok.encode("utf-8").hex(),
            "cpp_utf8_literal": _to_cpp_utf8_literal(tok),
            "aliases": aliases,
            "meaning": meaning,
        }
        for tok, aliases, meaning in icon_defs
    ]

    payload = {
        "model_version": model_version,
        "num_dict_lines": num_dict_lines,
        "num_chars_with_space": num_chars_with_space,
        "num_ctc_classes": num_ctc_classes,
        "functional_icon_mappings": functional_icon_mappings,
        "punct_peak_recovery_whitelist": {
            "min_peak_prob": 0.35,
            "description": (
                "When greedy CTC argmax returns empty string, find max probability in preds[0, :, 1:]. "
                "Recover ONLY if peak_prob >= 0.35 and ctc_class_id is in whitelist_ctc_class_ids."
            ),
            "whitelist_ctc_class_ids": whitelist_ctc_ids,
            "whitelist_char_list_indices": whitelist_list_ids,
            "whitelist_items": whitelist_items,
        },
        "postprocess_token_sets": {
            "zhongying_merge_set": [
                {"token": "中", "unicode": "U+4E2D", "cpp_utf8_literal": _to_cpp_utf8_literal("中")},
                {"token": "英", "unicode": "U+82F1", "cpp_utf8_literal": _to_cpp_utf8_literal("英")},
                {"token": "中英", "unicode": "U+4E2D U+82F1", "cpp_utf8_literal": _to_cpp_utf8_literal("中英")},
            ],
            "t9_sublabels": ["ABC", "DEF", "GHI", "JKL", "MNO", "PQRS", "TUV", "WXYZ", "2。O"],
            "digits": ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"],
            "spacebar_mic_false_chars": ["O", "0", "©", "C", "U"],
            "spacebar_fragment_chars": ["␣", "L", "J", "，", ","],
        },
        "ctc_index_to_char": ctc_index_to_char,
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_json_path)), exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def convert_paddle_to_openvino(pdmodel_path, output_xml_path, input_shape=None):
    """Converts .pdmodel/.json static Paddle graph to OpenVINO IR (.xml and .bin)"""
    print(f"\n[OpenVINO Conversion] Converting {pdmodel_path} -> {output_xml_path}...")
    try:
        import openvino as ov
        print(f"  Using OpenVINO version: {ov.__version__}")

        if input_shape:
            print(f"  Applying input shape constraint: {input_shape}")
            ov_model = ov.convert_model(pdmodel_path, input=input_shape)
        else:
            ov_model = ov.convert_model(pdmodel_path)

        os.makedirs(os.path.dirname(output_xml_path), exist_ok=True)
        ov.save_model(ov_model, output_xml_path)
        print(f"  [PASS] Successfully generated OpenVINO IR:")
        print(f"    - XML: {output_xml_path}")
        print(f"    - BIN: {output_xml_path.replace('.xml', '.bin')}")
        return True
    except Exception as e:
        print(f"  [FAIL] OpenVINO conversion via API failed: {e}")
        print("  Attempting CLI fallback using 'ovc'...")
        try:
            cmd = ["ovc", pdmodel_path, "--output_model", output_xml_path]
            subprocess.run(cmd, check=True)
            print(f"  [PASS] Successfully converted with ovc CLI.")
            return True
        except Exception as e2:
            print(f"  [ERROR] Fallback ovc conversion failed: {e2}")
            return False


def _resolve_checkpoint_prefix(checkpoint_path):
    if not checkpoint_path:
        return checkpoint_path
    prefix = checkpoint_path[:-9] if checkpoint_path.endswith(".pdparams") else checkpoint_path
    if os.path.exists(prefix + ".pdparams"):
        return prefix
    alt_latest = os.path.join(os.path.dirname(prefix), "latest")
    if os.path.exists(alt_latest + ".pdparams"):
        print(f"  [WARN] {prefix}.pdparams not found; falling back to {alt_latest}.pdparams")
        return alt_latest
    return prefix


def export_model(model_type, config_path, checkpoint_path, output_dir="output/inference_v2"):
    print("=" * 60)
    print(f"[Export] Exporting {model_type.upper()} model...")
    print(f"  Config: {config_path}")
    print(f"  Checkpoint: {checkpoint_path}")
    print("=" * 60)

    target_infer_dir = os.path.join(output_dir, model_type)
    os.makedirs(target_infer_dir, exist_ok=True)
    rec_w = 160
    resolved_dict_path = None

    # 1. Export Paddle dynamic model to static inference model
    try:
        import yaml
        import paddle
        paddle.set_device("cpu")
        from ppocr.modeling.architectures import build_model
        from ppocr.postprocess import build_post_process
        from ppocr.utils.save_load import load_model

        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        ckpt_prefix = _resolve_checkpoint_prefix(checkpoint_path)

        if model_type == "rec":
            dict_rel = config["Global"].get("character_dict_path", "configs/rec/keyboard_dict.txt")
            resolved_dict_path = dict_rel if os.path.exists(dict_rel) else os.path.join(project_root, dict_rel)
            config["Global"]["character_dict_path"] = resolved_dict_path

            post_process = build_post_process(config["PostProcess"], config["Global"])
            char_num = len(getattr(post_process, "character", []))
            if "Head" in config["Architecture"]:
                head_name = config["Architecture"]["Head"].get("name", "")
                if head_name == "MultiHead":
                    config["Architecture"]["Head"]["out_channels_list"] = {
                        "CTCLabelDecode": char_num,
                        "SARLabelDecode": char_num + 2,
                        "NRTRLabelDecode": char_num + 3,
                    }
                elif "out_channels" not in config["Architecture"]["Head"]:
                    config["Architecture"]["Head"]["out_channels"] = char_num
            model = build_model(config["Architecture"])
            if ckpt_prefix and os.path.exists(ckpt_prefix + ".pdparams"):
                config["Global"]["checkpoints"] = ckpt_prefix
                load_model(config, model)
            elif config["Global"].get("pretrained_model"):
                load_model(config, model)
            model.eval()
            for layer in model.sublayers():
                if hasattr(layer, "rep") and not getattr(layer, "is_repped", False):
                    layer.rep()
            for t in config.get("Eval", {}).get("dataset", {}).get("transforms", []):
                if "RecResizeImg" in t:
                    rec_w = t["RecResizeImg"]["image_shape"][2]
                    break
            spec = [paddle.static.InputSpec(shape=[1, 3, 48, rec_w], dtype="float32", name="x")]
        else:
            model = build_model(config["Architecture"])
            if ckpt_prefix and os.path.exists(ckpt_prefix + ".pdparams"):
                config["Global"]["checkpoints"] = ckpt_prefix
                load_model(config, model)
            elif config["Global"].get("pretrained_model"):
                load_model(config, model)
            model.eval()
            for layer in model.sublayers():
                if hasattr(layer, "rep") and not getattr(layer, "is_repped", False):
                    layer.rep()
            spec = [paddle.static.InputSpec(shape=[1, 3, 800, 800], dtype="float32", name="x")]

        save_path = os.path.join(target_infer_dir, "inference")
        paddle.jit.save(model, save_path, input_spec=spec)
        print(f"[OK] Static Paddle inference model exported to: {target_infer_dir}")
    except Exception as e:
        print(f"[ERROR] Native Paddle export failed: {e}")
        raise

    pdmodel_path = os.path.join(target_infer_dir, "inference.pdmodel")
    if not os.path.exists(pdmodel_path):
        alt_json = os.path.join(target_infer_dir, "inference.json")
        if os.path.exists(alt_json):
            pdmodel_path = alt_json
        else:
            for f in os.listdir(target_infer_dir) if os.path.exists(target_infer_dir) else []:
                if f.endswith(".pdmodel"):
                    pdmodel_path = os.path.join(target_infer_dir, f)
                    break

    # 2. Compile to OpenVINO IR
    if os.path.exists(pdmodel_path):
        ov_xml_path = os.path.join(target_infer_dir, f"{model_type}_openvino.xml")
        shape = [1, 3, 48, rec_w] if model_type == "rec" else [1, 3, 800, 800]
        ok = convert_paddle_to_openvino(pdmodel_path, ov_xml_path, input_shape=shape)
        if not ok:
            raise RuntimeError(f"OpenVINO conversion failed for {pdmodel_path}")
    else:
        raise FileNotFoundError(f"No exported static model file found at {pdmodel_path}")

    # 3. Co-locate dictionary & special_symbol_mapping.json for recognition model
    if model_type == "rec" and resolved_dict_path and os.path.exists(resolved_dict_path):
        bundled_dict_path = os.path.join(target_infer_dir, "keyboard_dict.txt")
        shutil.copy2(resolved_dict_path, bundled_dict_path)
        bundled_map_path = os.path.join(target_infer_dir, "special_symbol_mapping.json")
        meta = generate_special_symbol_mapping(bundled_dict_path, bundled_map_path)
        print(
            f"[OK] Co-located dictionary ({meta['num_dict_lines']} chars, {meta['num_ctc_classes']} CTC classes) "
            f"& mapping JSON in: {target_infer_dir}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export PaddleOCR Models to Static & OpenVINO IR")
    parser.add_argument("--type", type=str, default="rec", choices=["rec", "det", "all"], help="Model type to export")
    parser.add_argument("--config", type=str, default="configs/rec/PP-OCRv6_keyboard_finetune_v2.yml", help="Path to config YAML")
    parser.add_argument("--checkpoint", type=str, default="./output/rec_finetune_v2/best_accuracy", help="Path to checkpoint")
    parser.add_argument("--output_dir", type=str, default="output/inference_v2", help="Target output folder")
    args = parser.parse_args()

    if args.type == "all":
        export_model("rec", "configs/rec/PP-OCRv6_keyboard_finetune_v2.yml", "./output/rec_finetune_v2/best_accuracy", args.output_dir)
        export_model("det", "configs/det/PP-OCRv6_det_keyboard_finetune_v2.yml", "./output/det_finetune_v2/best_accuracy", args.output_dir)
    else:
        export_model(args.type, args.config, args.checkpoint, args.output_dir)
    sys.stdout.flush()
    os._exit(0)
