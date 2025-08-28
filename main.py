import os
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.cnn_model import SimpleCNN
from utils.plot import plot_training

def train_model(model, train_loader, val_loader, device, epochs=15, lr=0.003, output_dir='outputs'):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # ✅ In thông số huấn luyện
    print(f"[INFO] Batch size: {train_loader.batch_size}")
    print(f"[INFO] Learning rate: {optimizer.param_groups[0]['lr']}")

    train_losses = []
    val_accuracies = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        train_losses.append(avg_loss)

        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total
        val_accuracies.append(val_acc)

        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Val Acc: {val_acc:.2%}")

    # ✅ Vẽ biểu đồ sau huấn luyện
    os.makedirs(output_dir, exist_ok=True)
    plot_training(train_losses, val_accuracies)

def main():
    # Kiểm tra GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # Tiền xử lý ảnh
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])

    # Load dữ liệu
    train_dataset = datasets.ImageFolder('dataset/train', transform=transform)
    val_dataset = datasets.ImageFolder('dataset/val', transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=30, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=30)

    # Khởi tạo mô hình
    model = SimpleCNN(num_classes=len(train_dataset.classes)).to(device)

    # Huấn luyện
    train_model(model, train_loader, val_loader, device, epochs=15, lr=0.003)

if __name__ == "__main__":
    main()
