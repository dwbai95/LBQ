import torch
from spikingjelly.activation_based import functional
from torch.amp import autocast
from tqdm import tqdm


def train_one_epoch(
    net,
    device,
    train_loader,
    optimizer,
    criterion,
    aug=None,
    trivial_aug=None,
    mixup_fn=None,
    scaler=None,
    reset_each_batch=True,
    use_amp=True,
    progress_bar=True,
):
    net.train()
    total_loss = 0.0
    correct = 0
    total = 0
    use_amp = use_amp and device.type == "cuda"

    for image, targets in tqdm(train_loader, desc="Training", leave=False, disable=not progress_bar):
        image = image.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        batch_size = image.shape[0]

        if aug is not None:
            image = torch.stack([aug(image[i]) for i in range(batch_size)])
        if trivial_aug is not None:
            image = torch.stack([trivial_aug(image[i]) for i in range(batch_size)])

        if mixup_fn is not None:
            image, targets = mixup_fn(image, targets)
            target_for_accuracy = targets.argmax(dim=-1)
        else:
            target_for_accuracy = targets

        optimizer.zero_grad(set_to_none=True)
        if reset_each_batch:
            functional.reset_net(net)

        with autocast("cuda", enabled=use_amp):
            outputs = net(image)
            loss = criterion(outputs, targets).mean()

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(target_for_accuracy).sum().item()

    return total_loss / len(train_loader), correct / total


def evaluate(net, device, test_loader, criterion, reset_each_batch=True, use_amp=True, progress_bar=True):
    net.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    use_amp = use_amp and device.type == "cuda"

    with torch.no_grad():
        for image, targets in tqdm(test_loader, desc="Evaluating", disable=not progress_bar):
            image = image.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if reset_each_batch:
                functional.reset_net(net)

            with autocast("cuda", enabled=use_amp):
                outputs = net(image)
                loss = criterion(outputs, targets)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    return total_loss / len(test_loader), correct / total
