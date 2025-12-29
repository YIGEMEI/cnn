from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from visualization import visualize_mnist_samples,plot_label_distribution,visualize_single_image,plot_data_statistics


def get_data_loaders(args):

    # 数据预处理管道
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # 加载数据集
    train_dataset = datasets.MNIST('../data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('../data', train=False, transform=transform)

    # 数据增强
    # 训练集使用增强的变换管道
    # train_transform = transforms.Compose([
    #     transforms.RandomRotation(degrees=10),  # 随机旋转±10度
    #     transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # 随机平移10%
    #     transforms.ToTensor(),
    #     transforms.Normalize((0.1307,), (0.3081,))
    # ])
    #
    # # 测试集保持不变
    # test_transform = transforms.Compose([
    #     transforms.ToTensor(),
    #     transforms.Normalize((0.1307,), (0.3081,))
    # ])
    # 加载数据集
    # train_dataset = datasets.MNIST('../data', train=True, download=True, transform=train_transform)
    # test_dataset = datasets.MNIST('../data', train=False, transform=test_transform)

    # 划分训练集和验证集
    val_size = int(len(train_dataset) * args.val_split)
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = random_split(train_dataset, [train_size, val_size])

    # 创建数据加载器
    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=args.test_batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.test_batch_size)

    print("开始数据可视化...")

    # 1. 显示样本图像
    visualize_mnist_samples(train_loader, title="MNIST训练集样本")

    # 2. 显示标签分布
    plot_label_distribution(train_loader, test_loader, val_loader)

    # 3. 显示数据集统计信息
    plot_data_statistics(train_loader, test_loader, val_loader)

    # 4. 查看单张图像详情（可选）
    visualize_single_image(train_loader, index=0)

    return train_loader, val_loader, test_loader, train_size, val_size