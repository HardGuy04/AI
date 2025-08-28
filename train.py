import torch
from torch import nn, optim

def train_model(model, train_loader, val_loader, device, epochs=15, lr=0.003):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_loss_history = []
    val_acc_history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        train_loss_history.append(total_loss / len(train_loader))

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc_history.append(correct / total)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {train_loss_history[-1]:.4f}, Val Acc: {val_acc_history[-1]*100:.2f}%")

    return train_loss_history, val_acc_history