import matplotlib.pyplot as plt

def plot_curves(train_accuracies, val_accuracies, train_losses, epochs):
    """绘制准确率和损失曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # 准确率曲线
    ax1.plot(range(1, epochs + 1), train_accuracies, 'b-', label='train acc', linewidth=2)
    ax1.plot(range(1, epochs + 1), val_accuracies, 'orange', label='validation acc', linewidth=2)
    ax1.set_title('accuracy-epochs curve')
    ax1.set_xlabel('epochs')
    ax1.set_ylabel('accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)

    # 损失曲线
    ax2.plot(range(1, epochs + 1), train_losses, 'b-', label='train loss', linewidth=2)
    ax2.set_title('training loss curve')
    ax2.set_xlabel('epochs')
    ax2.set_ylabel('loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_class_accuracy(class_correct, class_total):
    """绘制各类别准确率柱状图"""
    accuracies = []
    for i in range(10):
        if class_total[i] > 0:
            accuracy = 100. * class_correct[i] / class_total[i]
            accuracies.append(accuracy)
        else:
            accuracies.append(0)

    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(10), accuracies, color='skyblue', edgecolor='black', alpha=0.7)
    plt.title('Accuracy per Digit Class', fontsize=14)
    plt.xlabel('Digit Class', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.xticks(range(10), [str(i) for i in range(10)])
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.3, axis='y')

    # 在柱子上添加数值标签
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 1,
                 f'{height:.1f}%', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig('class_accuracy.png', dpi=300, bbox_inches='tight')
    plt.show()