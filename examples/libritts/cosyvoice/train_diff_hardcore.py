#!/usr/bin/env python3
import os
import sys
import logging
import datetime
import torch

from types import SimpleNamespace
from hyperpyyaml import load_hyperpyyaml
import torch.distributed as dist

from cosyvoice.utils.executor import Executor
from cosyvoice.utils.train_utils import (
    init_dataset_and_dataloader,
    init_optimizer_and_scheduler,
    init_summarywriter, save_model,
    wrap_cuda_model, check_modify_and_save_config,
)


def get_args() -> SimpleNamespace:
    args = SimpleNamespace()
    # ---- Training engine & model ----
    args.train_engine      = "torch_ddp"    # Single GPU can also use torch_ddp
    args.model             = "llm"
    # ---- I/O & config ----
    args.config            = "conf/DIFcosyvoice.fromscratch.yaml"
    args.train_data        = "data/train.data.list"
    args.cv_data           = "data/dev.data.list"
    args.checkpoint        = None
    args.model_dir         = os.path.abspath("exp/single/llm")
    args.tensorboard_dir   = os.path.abspath("tensorboard/single/llm")
    # ---- DataLoader ----
    args.num_workers       = 2
    args.prefetch          = 100
    args.pin_memory        = True
    # ---- AMP ----
    args.use_amp           = True
    # ---- timeout (skip for non-distributed runs) ----
    args.timeout           = 60
    return args

class PGWithOptions:
    __slots__ = ("_pg", "options")
    def __init__(self, pg, timeout):
        self._pg = pg
        self.options = SimpleNamespace(_timeout=timeout)
    def __getattr__(self, name):
        return getattr(self._pg, name)


def main():
    args = get_args()
    logging.basicConfig(level=logging.DEBUG,
                        format="%(asctime)s %(levelname)s %(message)s",
                        stream=sys.stdout)
    logging.info("Single-GPU training start. Args:\n%s", args)
    override_dict = {k: None for k in ['llm', 'flow', 'hift', 'hifigan'] if k != args.model}
    # 1. Load config
    with open(args.config, "r") as f:
        configs = load_hyperpyyaml(f, overrides=override_dict)
    configs["train_conf"].update(vars(args))

    # 2. Data & DataLoader
    train_ds, cv_ds, train_loader, cv_loader = \
        init_dataset_and_dataloader(args, configs, gan=False)

    # 3. Validate & save config
    configs = check_modify_and_save_config(args, configs)

    # 4. TensorBoard
    writer = init_summarywriter(args)

    # 5. Model & checkpoint
    model = configs[args.model]
    start_step, start_epoch = 0, -1
    if args.checkpoint and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(ckpt, strict=False)
        start_step  = ckpt.get("step",  0)
        start_epoch = ckpt.get("epoch", -1)

    # 6. GPU
    model = wrap_cuda_model(args, model)

    # 7. Optimizer & scheduler
    model, optim, sched, _, _ = init_optimizer_and_scheduler(
        args, configs, model, gan=False)
    sched.set_step(start_step)

    # 8. Save initial state
    info = dict(**configs["train_conf"], step=start_step, epoch=start_epoch)
    save_model(model, "init", info)

    # 9. Executor + AMP
    executor = Executor(gan=False)
    executor.step = start_step
    scaler = torch.cuda.amp.GradScaler() if args.use_amp else None
    max_epoch = configs["train_conf"].get("max_epoch", 100)
    logging.info(f"Starting from step={start_step}, epoch={start_epoch}")
    
    timeout = datetime.timedelta(seconds=args.timeout)
    real_pg = dist.new_group(backend="gloo", timeout=timeout)
    group_join = PGWithOptions(real_pg, timeout)
    # 10. Training loop (no dist.barrier)
    for epoch in range(start_epoch + 1, max_epoch):
        executor.epoch = epoch
        # The last arg used to be group_join; pass it here directly.
        executor.train_one_epoc(
            model, optim, sched,
            train_loader, cv_loader,
            writer, configs["train_conf"],
            scaler,
            group_join=group_join,
        )
        logging.info(f"Epoch {epoch} finished")

    logging.info("Training complete.")


if __name__ == "__main__":
    # try:

    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "1234"
    dist.init_process_group(backend="nccl", init_method="env://", world_size=1, rank=0)
    main()
    # except Exception:
    #     import traceback
    #     print("=== TRAINING FAILED ===", file=sys.stderr)
    #     traceback.print_exc()
    #     sys.exit(1)
