"""
PP-OCRv6 Keyboard Recognition Transfer Training Script
Uses direct ppocr pipeline with auto-head adaptation, dictionary-aware pretrained
classification head remapping, and checkpoint management.
"""

import os
import sys
import copy

__dir__ = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(__dir__, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import yaml
import paddle
import paddle.distributed as dist
import tools.program as program
from ppocr.modeling.architectures import build_model
from ppocr.data import build_dataloader, set_signal_handlers
from ppocr.postprocess import build_post_process
from ppocr.losses import build_loss
from ppocr.optimizer import build_optimizer
from ppocr.metrics import build_metric
from ppocr.utils.save_load import load_model
from ppocr.utils.utility import set_seed
from ppocr.utils.logging import get_logger


def _resolve_companion_old_dict(init_prefix, expected_old_ctc_classes):
    """
    Locates the dictionary file that matches a pretrained checkpoint's CTC output dimension
    so head weights can be remapped by character identity instead of dropped on shape mismatch.
    """
    candidates = [
        init_prefix + ".dict.txt",
        os.path.join(os.path.dirname(init_prefix), "keyboard_dict.txt"),
        os.path.join(project_root, "configs", "rec", "dictbak", "keyboard_dict_211_pre_expand.txt"),
        os.path.join(project_root, "configs", "rec", "dictbak", "keyboard_dict.txt"),
    ]
    for cand in candidates:
        if os.path.exists(cand):
            with open(cand, "r", encoding="utf-8") as f:
                n_chars = sum(1 for line in f if line.strip("\r\n"))
            if n_chars + 2 == expected_old_ctc_classes:
                return cand
    return None


def _load_pretrained_with_dict_compat(config, model, init_model, char_num, logger):
    init_prefix = init_model[:-9] if init_model.endswith(".pdparams") else init_model
    pdparams_path = init_prefix + ".pdparams"
    if not os.path.exists(pdparams_path):
        load_model(config, model)
        return

    raw_params = paddle.load(pdparams_path)
    ctc_w = raw_params.get("head.ctc_head.fc.weight")
    if ctc_w is not None and list(ctc_w.shape)[1] != char_num:
        old_ctc_c = int(list(ctc_w.shape)[1])
        old_dict = _resolve_companion_old_dict(init_prefix, old_ctc_c)
        new_dict = config["Global"].get("character_dict_path", "configs/rec/keyboard_dict.txt")
        if not os.path.exists(new_dict):
            new_dict = os.path.join(project_root, new_dict)
        if old_dict and os.path.exists(new_dict):
            logger.info(
                f"[DictCompat] Pretrained CTC classes ({old_ctc_c}) != target ({char_num}). "
                f"Remapping classification head weights via {old_dict} -> {new_dict}..."
            )
            from scripts.remap_rec_pretrained_head import remap_rec_checkpoint

            remapped_state, stats = remap_rec_checkpoint(
                src_ckpt_prefix=init_prefix,
                old_dict_path=old_dict,
                new_dict_path=new_dict,
                dst_ckpt_prefix=None,
                use_space_char=config["Global"].get("use_space_char", True),
            )
            model.set_state_dict(remapped_state)
            logger.info(
                f"[DictCompat] Warm-start head remapping loaded: {stats['ctc_shared_tokens']} shared CTC tokens "
                f"preserved, {len(stats['ctc_new_tokens'])} new characters initialized."
            )
            return

    load_model(config, model)


def main(config, device, logger, vdl_writer):
    # Init seed
    set_seed(config["Global"].get("seed", 42))

    # Init dataloaders
    train_dataloader = build_dataloader(config, "Train", device, logger)
    if len(train_dataloader) == 0:
        logger.error("No training data found. Please run scripts/synthesize_keyboard_dataset.py first.")
        sys.exit(1)

    if config["Eval"]:
        valid_dataloader = build_dataloader(config, "Eval", device, logger)
    else:
        valid_dataloader = None

    # Post process & Metric
    post_process_class = build_post_process(config["PostProcess"], config["Global"])
    eval_class = build_metric(config["Metric"])

    # Auto-calculate output channels for MultiHead / CTCHead
    char_num = len(getattr(post_process_class, "character", []))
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

    # Model
    model = build_model(config["Architecture"])

    # Loss
    loss_class = build_loss(config["Loss"])

    # Optimizer
    opt_res = build_optimizer(
        config["Optimizer"],
        epochs=config["Global"]["epoch_num"],
        step_each_epoch=len(train_dataloader),
        model=model,
    )
    if len(opt_res) == 3:
        optimizer, lr_scheduler, wd_scheduler = opt_res
    else:
        optimizer, lr_scheduler = opt_res
        wd_scheduler = None

    # Load pretrained model or resume checkpoint
    init_model = config["Global"].get("pretrained_model", None)
    checkpoints = config["Global"].get("checkpoints", None)

    if checkpoints:
        logger.info(f"Resuming from checkpoint: {checkpoints}")
        load_model(config, model, optimizer)
    elif init_model:
        if os.path.exists(init_model + ".pdparams") or os.path.exists(init_model):
            logger.info(f"Loading pretrained model from: {init_model}")
            _load_pretrained_with_dict_compat(config, model, init_model, char_num, logger)
        else:
            logger.warning(f"Pretrained model {init_model} not found. Training from scratch.")

    # Train loop
    program.train(
        config,
        train_dataloader,
        valid_dataloader,
        device,
        model,
        loss_class,
        optimizer,
        lr_scheduler,
        post_process_class,
        eval_class,
        pre_best_model_dict={},
        logger=logger,
        step_pre_epoch=len(train_dataloader),
        log_writer=vdl_writer,
        wd_scheduler=wd_scheduler,
    )


if __name__ == "__main__":
    try:
        config, device, logger, vdl_writer = program.preprocess(is_train=True)
        set_signal_handlers()
        main(config, device, logger, vdl_writer)
    except Exception as e:
        import traceback
        print("EXCEPTION IN TRAIN_REC:", file=sys.stderr)
        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        sys.exit(1)
