import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x


def train_single_epoch(model, device, train_loader, optimizer, criterion):
    """训练一个epoch，返回损失和准确率"""
    model.train()
    train_loss = 0
    correct = 0
    total = 0

    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += len(data)

    train_acc = 100. * correct / total
    avg_loss = train_loss / len(train_loader)
    return avg_loss, train_acc


def validate(model, device, val_loader, criterion):
    """验证模型，返回损失和准确率"""
    model.eval()
    val_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            val_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += len(data)

    val_loss /= total
    val_acc = 100. * correct / total
    return val_loss, val_acc


def test(model, device, test_loader, criterion):
    """测试模型，返回准确率和各类别准确率"""
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    class_correct = [0] * 10
    class_total = [0] * 10

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += len(data)

            for i in range(len(target)):
                label = target[i]
                class_correct[label] += (pred[i] == label).item()
                class_total[label] += 1

    test_loss /= total
    test_acc = 100. * correct / total
    return test_acc, class_correct, class_total


def run_experiment(lr, args, device, train_loader, val_loader, test_loader):
    """使用特定学习率运行完整训练实验"""
    print(f"\n{'=' * 50}")
    print(f"开始训练 - 学习率: {lr}")
    print(f"{'=' * 50}")

    # 初始化模型（确保每次实验都是重新开始）
    model = Net().to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=args.momentum, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()


    # 记录训练过程
    train_accuracies = []
    val_accuracies = []
    train_losses = []

    # 训练循环
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_single_epoch(model, device, train_loader, optimizer, criterion)
        val_loss, val_acc = validate(model, device, val_loader, criterion)

        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)
        train_losses.append(train_loss)


        if epoch % 2 == 0 or epoch == 1 or epoch == args.epochs:
            print(f'Epoch {epoch:2d}: Train Acc: {train_acc:6.2f}%, Val Acc: {val_acc:6.2f}%, Loss: {train_loss:.4f}')

    # 最终测试
    test_acc, class_correct, class_total = test(model, device, test_loader, criterion)
    print(f"最终测试准确率: {test_acc:.2f}%")

    return {
        'lr': lr,
        'train_accuracies': train_accuracies,
        'val_accuracies': val_accuracies,
        'train_losses': train_losses,
        'test_accuracy': test_acc
    }


def plot_comparison(results, epochs):
    """绘制学习率对比图表"""
    # 设置颜色和线型
    colors = ['blue', 'orange', 'green', 'red']
    lr_values = [0.001, 0.005, 0.01, 0.05]

    # 创建3个子图
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. 训练准确率对比
    for i, lr in enumerate(lr_values):
        if lr in results:
            axes[0].plot(range(1, epochs + 1), results[lr]['train_accuracies'],
                         color=colors[i], label=f'lr {lr}', linewidth=2)

    axes[0].set_title('Training Accuracy - Epochs Curve', fontsize=14)
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(50, 100)

    # 2. 验证准确率对比
    for i, lr in enumerate(lr_values):
        if lr in results:
            axes[1].plot(range(1, epochs + 1), results[lr]['val_accuracies'],
                         color=colors[i], label=f'lr {lr}', linewidth=2)

    axes[1].set_title('Validation Accuracy - Epochs Curve', fontsize=14)
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(50, 100)

    # 3. 训练损失对比
    for i, lr in enumerate(lr_values):
        if lr in results:
            axes[2].plot(range(1, epochs + 1), results[lr]['train_losses'],
                         color=colors[i], label=f'lr {lr}', linewidth=2)

    axes[2].set_title('Training Loss Curve', fontsize=14)
    axes[2].set_xlabel('Epochs')
    axes[2].set_ylabel('Loss')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('lr_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 打印最终测试准确率对比
    print(f"\n{'=' * 60}")
    print("最终测试准确率对比:")
    print(f"{'=' * 60}")
    for lr in lr_values:
        if lr in results:
            print(f"学习率 {lr}: {results[lr]['test_accuracy']:.2f}%")
    print(f"{'=' * 60}")


def main():
    # 训练设置
    parser = argparse.ArgumentParser(description='PyTorch MNIST Learning Rate Comparison')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--test-batch-size', type=int, default=1000)
    parser.add_argument('--epochs', type=int, default=14)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--no-cuda', action='store_true', default=False)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--val-split', type=float, default=0.1)
    args = parser.parse_args()

    # 设备设置
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.manual_seed(args.seed)

    print(f"设备: {device}")

    # 数据预处理和加载
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST('../data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('../data', train=False, transform=transform)

    # 划分训练集和验证集
    val_size = int(len(train_dataset) * args.val_split)
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = random_split(train_dataset, [train_size, val_size])

    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=args.test_batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.test_batch_size)

    print(f"训练集: {train_size}, 验证集: {val_size}, 测试集: {len(test_dataset)}")

    # 定义要比较的学习率
    learning_rates = [0.001, 0.005, 0.01, 0.05]
    results = {}

    # 对每个学习率运行实验
    for lr in learning_rates:
        result = run_experiment(lr, args, device, train_loader, val_loader, test_loader)
        results[lr] = result

    # 绘制对比图表
    plot_comparison(results, args.epochs)


if __name__ == '__main__':
    main()