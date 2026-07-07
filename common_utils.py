"""
common_utils.py
公共工具模块：随机种子设置、日志配置

被其余所有模块共用，避免重复代码。
"""

import random
import logging

import numpy as np
import torch


def set_random_seeds(seed=42):
    """设定所有相关的随机种子（random / numpy / torch / cuda）"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(log_file='lane_decomposed_55_training_optimized.log', level=logging.INFO):
    """
    初始化全局日志配置。

    只需要在程序入口（例如 train.py 的 __main__）调用一次即可，
    其余模块直接使用 `logging.getLogger(__name__)` 获取 logger。
    """
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
