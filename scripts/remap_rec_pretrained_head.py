#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dictionary-Aware Pretrained Head Weight Remapping (Warm-Start Surgery) for PP-OCRv6 Recognition.
Maps Backbone + Neck weights 100% intact and remaps CTCHead & NRTRHead classification/embedding
channels by exact character identity from an old dictionary to an updated dictionary.
"""

import os
import sys
import shutil
import argparse
import numpy as np

__dir__ = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(__dir__, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def load_raw_dict_lines(dict_path):
    chars = []
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            c = line.strip("\r\n")
            if c:
                chars.append(c)
    return chars


def build_ctc_and_nrtr_token_lists(dict_path, use_space_char=True):
    raw_chars = load_raw_dict_lines(dict_path)
    if use_space_char and " " not in raw_chars:
        raw_chars = raw_chars + [" "]
    # CTCLabelDecode: ['blank'] + chars
    ctc_tokens = ["blank"] + list(raw_chars)
    # NRTRLabelEncode: ['blank', '<unk>', '<s>', '</s>'] + chars
    nrtr_tokens = ["blank", "<unk>", "<s>", "</s>"] + list(raw_chars)
    return ctc_tokens, nrtr_tokens


def remap_rec_checkpoint(
    src_ckpt_prefix,
    old_dict_path,
    new_dict_path,
    dst_ckpt_prefix=None,
    use_space_char=True,
    seed=42,
):
    import paddle

    paddle.set_device("cpu")
    rng = np.random.default_rng(seed)

    src_pdparams = src_ckpt_prefix if src_ckpt_prefix.endswith(".pdparams") else src_ckpt_prefix + ".pdparams"
    if not os.path.exists(src_pdparams):
        raise FileNotFoundError(f"Source checkpoint not found: {src_pdparams}")

    src_params = paddle.load(src_pdparams)
    old_ctc, old_nrtr = build_ctc_and_nrtr_token_lists(old_dict_path, use_space_char=use_space_char)
    new_ctc, new_nrtr = build_ctc_and_nrtr_token_lists(new_dict_path, use_space_char=use_space_char)

    old_ctc_idx = {tok: i for i, tok in enumerate(old_ctc)}
    old_nrtr_idx = {tok: i for i, tok in enumerate(old_nrtr)}

    new_params = {}
    stats = {
        "copied_tensors": 0,
        "remapped_tensors": [],
        "ctc_shared_tokens": 0,
        "ctc_new_tokens": [],
        "nrtr_shared_tokens": 0,
    }

    for key, tensor in src_params.items():
        arr = tensor.numpy()

        # 1. CTCHead FC weight: [in_dim, C_ctc]
        if key == "head.ctc_head.fc.weight" and arr.ndim == 2 and arr.shape[1] == len(old_ctc):
            in_dim = arr.shape[0]
            std = float(np.sqrt(2.0 / (in_dim + len(new_ctc))))
            out_arr = rng.normal(0.0, std, size=(in_dim, len(new_ctc))).astype(arr.dtype)
            shared = 0
            new_toks = []
            for j, tok in enumerate(new_ctc):
                if tok in old_ctc_idx:
                    out_arr[:, j] = arr[:, old_ctc_idx[tok]]
                    shared += 1
                else:
                    new_toks.append(tok)
            new_params[key] = paddle.to_tensor(out_arr)
            stats["remapped_tensors"].append((key, list(arr.shape), list(out_arr.shape)))
            stats["ctc_shared_tokens"] = shared
            stats["ctc_new_tokens"] = new_toks

        # 2. CTCHead FC bias: [C_ctc]
        elif key == "head.ctc_head.fc.bias" and arr.ndim == 1 and arr.shape[0] == len(old_ctc):
            out_arr = np.zeros((len(new_ctc),), dtype=arr.dtype)
            for j, tok in enumerate(new_ctc):
                if tok in old_ctc_idx:
                    out_arr[j] = arr[old_ctc_idx[tok]]
            new_params[key] = paddle.to_tensor(out_arr)
            stats["remapped_tensors"].append((key, list(arr.shape), list(out_arr.shape)))

        # 3. NRTRHead Embedding weight: [len(nrtr)+1, d_model]
        elif (
            "gtc_head" in key
            and "embedding.weight" in key
            and arr.ndim == 2
            and arr.shape[0] in (len(old_nrtr), len(old_nrtr) + 1)
        ):
            extra = arr.shape[0] - len(old_nrtr)
            d_model = arr.shape[1]
            out_vocab = len(new_nrtr) + extra
            out_arr = rng.normal(0.0, d_model ** -0.5, size=(out_vocab, d_model)).astype(arr.dtype)
            shared = 0
            for j, tok in enumerate(new_nrtr):
                if tok in old_nrtr_idx:
                    out_arr[j, :] = arr[old_nrtr_idx[tok], :]
                    shared += 1
            if extra == 1:
                out_arr[-1, :] = arr[-1, :]
            new_params[key] = paddle.to_tensor(out_arr)
            stats["remapped_tensors"].append((key, list(arr.shape), list(out_arr.shape)))
            stats["nrtr_shared_tokens"] = shared

        # 4. NRTRHead Target Word Projection weight: [d_model, len(nrtr)+1]
        elif (
            key == "head.gtc_head.tgt_word_prj.weight"
            and arr.ndim == 2
            and arr.shape[1] in (len(old_nrtr), len(old_nrtr) + 1)
        ):
            extra = arr.shape[1] - len(old_nrtr)
            d_model = arr.shape[0]
            out_vocab = len(new_nrtr) + extra
            out_arr = rng.normal(0.0, d_model ** -0.5, size=(d_model, out_vocab)).astype(arr.dtype)
            for j, tok in enumerate(new_nrtr):
                if tok in old_nrtr_idx:
                    out_arr[:, j] = arr[:, old_nrtr_idx[tok]]
            if extra == 1:
                out_arr[:, -1] = arr[:, -1]
            new_params[key] = paddle.to_tensor(out_arr)
            stats["remapped_tensors"].append((key, list(arr.shape), list(out_arr.shape)))

        else:
            new_params[key] = tensor
            stats["copied_tensors"] += 1

    if dst_ckpt_prefix:
        if dst_ckpt_prefix.endswith(".pdparams"):
            dst_ckpt_prefix = dst_ckpt_prefix[:-9]
        os.makedirs(os.path.dirname(os.path.abspath(dst_ckpt_prefix)), exist_ok=True)
        paddle.save(new_params, dst_ckpt_prefix + ".pdparams")
        shutil.copy2(new_dict_path, dst_ckpt_prefix + ".dict.txt")

    return new_params, stats


def verify_remapped_alignment(src_ckpt_prefix, dst_ckpt_prefix, old_dict_path, new_dict_path, use_space_char=True):
    import paddle

    paddle.set_device("cpu")
    p_old = paddle.load(src_ckpt_prefix + ".pdparams")
    p_new = paddle.load(dst_ckpt_prefix + ".pdparams")
    old_ctc, old_nrtr = build_ctc_and_nrtr_token_lists(old_dict_path, use_space_char=use_space_char)
    new_ctc, new_nrtr = build_ctc_and_nrtr_token_lists(new_dict_path, use_space_char=use_space_char)
    old_ctc_idx = {t: i for i, t in enumerate(old_ctc)}
    old_nrtr_idx = {t: i for i, t in enumerate(old_nrtr)}

    # Check all shared CTC columns & biases
    w_old = p_old["head.ctc_head.fc.weight"].numpy()
    w_new = p_new["head.ctc_head.fc.weight"].numpy()
    b_old = p_old["head.ctc_head.fc.bias"].numpy()
    b_new = p_new["head.ctc_head.fc.bias"].numpy()

    for j, tok in enumerate(new_ctc):
        if tok in old_ctc_idx:
            oi = old_ctc_idx[tok]
            assert np.array_equal(w_new[:, j], w_old[:, oi]), f"CTC weight mismatch for token {repr(tok)}"
            assert np.array_equal(b_new[j], b_old[oi]), f"CTC bias mismatch for token {repr(tok)}"

    # Check NRTR embedding & projection
    e_old = p_old["head.gtc_head.embedding.embedding.weight"].numpy()
    e_new = p_new["head.gtc_head.embedding.embedding.weight"].numpy()
    pj_old = p_old["head.gtc_head.tgt_word_prj.weight"].numpy()
    pj_new = p_new["head.gtc_head.tgt_word_prj.weight"].numpy()
    for j, tok in enumerate(new_nrtr):
        if tok in old_nrtr_idx:
            oi = old_nrtr_idx[tok]
            assert np.array_equal(e_new[j, :], e_old[oi, :]), f"NRTR emb mismatch for {repr(tok)}"
            assert np.array_equal(pj_new[:, j], pj_old[:, oi]), f"NRTR prj mismatch for {repr(tok)}"

    # Check non-head tensors
    for k in p_old:
        if k not in {
            "head.ctc_head.fc.weight",
            "head.ctc_head.fc.bias",
            "head.gtc_head.embedding.embedding.weight",
            "head.gtc_head.tgt_word_prj.weight",
        }:
            assert np.array_equal(p_new[k].numpy(), p_old[k].numpy()), f"Backbone/Neck tensor altered: {k}"

    return True


def main():
    parser = argparse.ArgumentParser(description="Remap PP-OCRv6 Recognition Pretrained Head Weights")
    parser.add_argument("--src", type=str, default="output/rec_finetune_v2/best_accuracy", help="Source checkpoint prefix")
    parser.add_argument(
        "--old-dict",
        type=str,
        default="configs/rec/dictbak/keyboard_dict_211_pre_expand.txt",
        help="Old dictionary file matching --src",
    )
    parser.add_argument("--new-dict", type=str, default="configs/rec/keyboard_dict.txt", help="New target dictionary")
    parser.add_argument("--dst", type=str, default="weights/PP-OCRv6_rec_v2_226dict_init", help="Destination checkpoint prefix")
    args = parser.parse_args()

    _, stats = remap_rec_checkpoint(
        src_ckpt_prefix=args.src,
        old_dict_path=args.old_dict,
        new_dict_path=args.new_dict,
        dst_ckpt_prefix=args.dst,
    )
    ok = verify_remapped_alignment(args.src, args.dst, args.old_dict, args.new_dict)
    print("=" * 70)
    print("[OK] Pretrained Head Weight Remapping Complete & 100% Verified!")
    print(f"  Source Checkpoint  : {args.src}")
    print(f"  Target Checkpoint  : {args.dst}.pdparams")
    print(f"  Unchanged Tensors  : {stats['copied_tensors']}")
    print(f"  Remapped Tensors   : {len(stats['remapped_tensors'])}")
    for k, s_old, s_new in stats["remapped_tensors"]:
        print(f"    - {k}: {s_old} -> {s_new}")
    print(f"  CTC Shared Tokens  : {stats['ctc_shared_tokens']} (incl. blank & space)")
    print(f"  CTC New Init Chars : {len(stats['ctc_new_tokens'])} -> {''.join(stats['ctc_new_tokens'])}")
    print(f"  NRTR Shared Tokens : {stats['nrtr_shared_tokens']}")
    print(f"  Numerical Verify   : {'PASS' if ok else 'FAIL'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
