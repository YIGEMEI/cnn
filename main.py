import torch
import torch.nn as nn
from config import get_config
from model_cnn import Net
from core_data_loader import get_data_loaders
from core_trainer import train, validate, test_with_class_accuracy
from utils_visualization import plot_curves, plot_class_accuracy
import torch.optim as optim


def main():
    # 1. 获取配置
    args = get_config()

    # 2. 设置设备（CPU/GPU）
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.manual_seed(args.seed)

    # 3. 准备数据
    train_loader, val_loader, test_loader, train_size, val_size = get_data_loaders(args)
    print(f"训练集大小: {train_size}, 验证集大小: {val_size}")

    # 4. 初始化模型、优化器、损失函数
    model = Net().to(device)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    # 自适应学习率
    # optimizer = optim.Adadelta(model.parameters())
    criterion = nn.CrossEntropyLoss()

    # 5. 记录训练过程
    train_accuracies = []
    val_accuracies = []
    train_losses = []

    # 6. 训练循环
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train(args, model, device, train_loader, optimizer, epoch, criterion)
        val_loss, val_acc = validate(model, device, val_loader, criterion)

        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)
        train_losses.append(train_loss)

        print(f'Epoch {epoch}: Train Acc: {train_acc:.1f}%, Val Acc: {val_acc:.1f}%')

    # 7. 最终测试和可视化
    test_loss, test_acc, class_correct, class_total = test_with_class_accuracy(model, device, test_loader, criterion)
    plot_curves(train_accuracies, val_accuracies, train_losses, args.epochs)
    plot_class_accuracy(class_correct, class_total)

    if args.save_model:
        torch.save(model.state_dict(), "mnist_cnn.pt")


if __name__ == '__main__':
    main()