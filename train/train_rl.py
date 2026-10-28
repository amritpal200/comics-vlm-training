"""RL post-training entry point (rl/trainer.py). Same launcher and config format as SFT:

    torchrun ... -m train.train_rl --config configs/mn5/rl/ra_dapo.toml
"""
import faulthandler
import signal
import sys

import torch

from rl.trainer import RLTrainer
from train.config import Config
from train.config_manager import ConfigManager
from train.logger import init_logger

if __name__ == "__main__":
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    config = ConfigManager(Config).parse_args(sys.argv[1:])
    init_logger()
    torch.manual_seed(42)
    RLTrainer(config).train()
