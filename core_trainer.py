import torch


def train(args, model, device, train_loader, optimizer, epoch, criterion):
    model.train()
    train_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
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

        if batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                       100. * batch_idx / len(train_loader), loss.item()))
            if args.dry_run:
                break

    train_acc = 100. * correct / total
    avg_loss = train_loss / len(train_loader)
    return avg_loss, train_acc

def validate(model, device, val_loader, criterion):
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

    print('Validation set: Average loss: {:.4f}, Accuracy: {}/{} ({:.1f}%)'.format(
        val_loss, correct, total, val_acc))

    return val_loss, val_acc

def test_with_class_accuracy(model, device, test_loader, criterion):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0

    # 为每个类别（0-9）初始化计数器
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

            # 计算每个类别的准确率
            for i in range(len(target)):
                label = target[i]
                class_correct[label] += (pred[i] == label).item()
                class_total[label] += 1

    test_loss /= total
    test_acc = 100. * correct / total

    # 打印每个类别的准确率
    print("\n" + "=" * 50)
    print("各数字类别准确率:")
    print("=" * 50)

    for i in range(10):
        if class_total[i] > 0:
            accuracy = 100. * class_correct[i] / class_total[i]
            print(f"Accuracy for class: {i} is {accuracy:.1f} %")
        else:
            print(f"Accuracy for class: {i} is 0.0 % (无样本)")

    print("-" * 50)
    print(f"Test Accuracy: {test_acc:.2f} %")
    print("=" * 50)

    return test_loss, test_acc, class_correct, class_total