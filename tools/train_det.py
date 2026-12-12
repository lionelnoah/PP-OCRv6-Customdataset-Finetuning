"""
PP-OCRv6 DB Text Detection Transfer Training Script for Keyboards
Uses direct ppocr pipeline with architecture building and checkpoint management.
"""

import os
import sys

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

def main(config, device, logger, vdl_writer):
    set_seed(config["Global"].get("seed", 1024))

    # Dataloader
    train_dataloader = build_dataloader(config, "Train", device, logger)
    if len(train_dataloader) == 0:
        logger.error("No training data found! Please prepare detection dataset first.")
        sys.exit(1)

    if config["Eval"]:
        valid_dataloader = build_dataloader(config, "Eval", device, logger)
    else:
        valid_dataloader = None

    # Post process & Metric
    post_process_class = build_post_process(config["PostProcess"], config["Global"])
    eval_class = build_metric(config["Metric"])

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
            load_model(config, model)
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
        print("EXCEPTION IN TRAIN_DET:", file=sys.stderr)
        traceback.print_exc()
        sys.stderr.flush()
        sys.exit(1)
