
import glob
import json
import os
import pickle
import random
import wandb 
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

import hydra
from omegaconf import DictConfig

from src.trainer import Trainer
from src.utils.utils import set_global_seed


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(args: DictConfig):
    wandb.init()
    set_global_seed(args.seed)

    assert args.domain in ['cldc'], f"domain {args.domain} not supported yet!"

    if args.mode == "train":
        # only training: reuses a saved error report, no detection/classification
        if args.domain == 'cldc':
            Trainer(args).train()
    elif args.mode == "offline_mp4":
        if args.domain == 'cldc':
            from src.cldc import CLDCEvaluator
            CLDCEvaluator(args).eval_cldc()
    else:
        raise ValueError(f"Mode {args.mode} not defined!")

    wandb.finish()

if __name__ == '__main__':
    main()



# profiles = {}
# for p in train_paths + test_paths:
#     with open(p) as f:
#         profiles[p] = json.load(f)

# error report: frame -> {(rule, phase, intervention): ...}
# for now all students share the same error report (only one recorded video)

# with open(args.error_report_path_train, "rb") as f:
#     error_report = pickle.load(f)



# total_duration = len(error_report)  # in frames, same scale as the frame keys
# timestamps = [t for t, v in error_report.items() if v]