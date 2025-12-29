import argparse


def get_config():
    """
    返回项目的默认配置。
    这些参数可以通过命令行覆盖。
    """
    parser = argparse.ArgumentParser(description='PyTorch MNIST Example')

    # 训练参数
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--test-batch-size', type=int, default=1000)
    parser.add_argument('--epochs', type=int, default=14)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--val-split', type=float, default=0.2)

    # 系统参数
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--no-cuda', action='store_true', default=False)
    parser.add_argument('--log-interval', type=int, default=10)

    # 功能开关
    parser.add_argument('--dry-run', action='store_true', default=False)
    parser.add_argument('--save-model', action='store_true', default=False)

    return parser.parse_args()