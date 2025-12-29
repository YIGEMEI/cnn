import numpy as np
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
import platform

# 解决中文显示问题
if platform.system() == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']  # Windows系统
elif platform.system() == 'Darwin':  # macOS
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti SC']
else:  # Linux或其他系统
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK SC']

# 解决负号('-')显示为方块的问题
plt.rcParams['axes.unicode_minus'] = False

def visualize_mnist_samples(loader, num_samples=16, title="MNIST Samples"):
    """
    可视化MNIST数据集中的样本图像
    """
    # 获取一个批次的数据
    dataiter = iter(loader)
    images, labels = next(dataiter)

    # 设置图像网格
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    fig.suptitle(title, fontsize=16)

    for i in range(min(num_samples, 16)):
        row, col = i // 4, i % 4
        ax = axes[row, col]

        # 显示图像（需要从张量转换为numpy数组）
        img = images[i].numpy().squeeze()
        ax.imshow(img, cmap='gray')
        ax.set_title(f'Label: {labels[i].item()}')
        ax.axis('off')

    plt.tight_layout()
    plt.show()


def plot_label_distribution(train_loader, test_loader, val_loader=None):
    """
    绘制训练集、测试集和验证集的标签分布图
    """

    def get_label_counts(loader):
        counts = [0] * 10
        for _, labels in loader:
            for label in labels:
                counts[label.item()] += 1
        return counts

    train_counts = get_label_counts(train_loader)
    test_counts = get_label_counts(test_loader)

    x = np.arange(10)
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    rects1 = ax.bar(x - width / 2, train_counts, width, label='训练集', alpha=0.7)
    rects2 = ax.bar(x + width / 2, test_counts, width, label='测试集', alpha=0.7)

    if val_loader is not None:
        val_counts = get_label_counts(val_loader)
        rects3 = ax.bar(x + width * 1.5, val_counts, width, label='验证集', alpha=0.7)

    ax.set_xlabel('数字类别')
    ax.set_ylabel('样本数量')
    ax.set_title('MNIST数据集标签分布')
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in range(10)])
    ax.legend()

    # 在柱子上添加数值标签
    for rect in rects1:
        height = rect.get_height()
        ax.annotate(f'{height}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom')

    for rect in rects2:
        height = rect.get_height()
        ax.annotate(f'{height}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom')

    plt.tight_layout()
    plt.show()


def visualize_single_image(loader, index=0):
    """
    可视化单张图像及其详细信息
    """
    # 获取指定索引的图像
    images, labels = next(iter(loader))
    if index >= len(images):
        print(f"索引{index}超出范围，最大索引为{len(images) - 1}")
        return

    image = images[index].numpy().squeeze()
    label = labels[index].item()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 显示图像
    ax1.imshow(image, cmap='gray')
    ax1.set_title(f'标签: {label}')
    ax1.axis('off')

    # 显示像素值分布
    ax2.hist(image.flatten(), bins=50, alpha=0.7, color='blue')
    ax2.set_xlabel('像素值')
    ax2.set_ylabel('频次')
    ax2.set_title('像素值分布直方图')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print(f"图像形状: {image.shape}")
    print(f"像素值范围: [{image.min():.3f}, {image.max():.3f}]")
    print(f"平均像素值: {image.mean():.3f}")


def plot_data_statistics(train_loader, test_loader, val_loader=None):
    """
    绘制数据集的统计信息
    """
    train_size = len(train_loader.dataset)
    test_size = len(test_loader.dataset)

    sizes = [train_size, test_size]
    labels = ['训练集', '测试集']

    if val_loader is not None:
        val_size = len(val_loader.dataset)
        sizes.append(val_size)
        labels.append('验证集')

    plt.figure(figsize=(8, 6))
    bars = plt.bar(labels, sizes, color=['blue', 'orange', 'green'][:len(labels)], alpha=0.7)
    plt.ylabel('样本数量')
    plt.title('MNIST数据集规模统计')

    # 在柱子上添加数值
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 100,
                 f'{int(height)}', ha='center', va='bottom')

    plt.tight_layout()
    plt.show()

