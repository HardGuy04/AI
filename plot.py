import matplotlib.pyplot as plt

def plot_training(train_loss, val_acc):
    plt.figure(figsize=(12,5))

    plt.subplot(1,2,1)
    plt.plot(train_loss, label='Training Loss')
    plt.title('Loss qua các epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(val_acc, label='Validation Accuracy')
    plt.title('Accuracy qua các epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig('outputs/training_plot.png')
    plt.show()
