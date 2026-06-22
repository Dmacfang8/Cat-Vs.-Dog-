import os
import torch
from torch import nn
from torchvision import datasets
from torchvision import transforms
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import copy



# Device Agnostic Code
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)

# Paths
data_path = Path("data")
image_path = data_path / "cat_dog"
train_dir = image_path / "train"
test_dir = image_path / "test"

# Train and Test Paths
train_dir = image_path / "train"
test_dir = image_path / "test"

# create a simple transform
train_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.TrivialAugmentWide(num_magnitude_bins=31),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# load and transform data
train_data = datasets.ImageFolder(root=train_dir, transform=train_transform)
test_data = datasets.ImageFolder(root=test_dir, transform=test_transform)

# batch size and number of workers
BATCH_SIZE = 64

# Create data loaders with batch size 64
train_dataloader_simple = DataLoader(
    dataset=train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    pin_memory=True
)


test_dataloader_simple = DataLoader(
    dataset=test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    pin_memory=True
)

class CNN(nn.Module):
    def __init__(self, input_shape, hidden_units, output_shape):
        super().__init__()

        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(input_shape, hidden_units, 3, padding=1),
            nn.BatchNorm2d(hidden_units),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, 3, padding=1),
            nn.BatchNorm2d(hidden_units),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2)
        )


        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units * 2, 3, padding=1),
            nn.BatchNorm2d(hidden_units * 2),
            nn.ReLU(),
            nn.Conv2d(hidden_units * 2, hidden_units * 2, 3, padding=1),
            nn.BatchNorm2d(hidden_units * 2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2)
        )

        self.conv_block_3 = nn.Sequential(
            nn.Conv2d(hidden_units * 2, hidden_units * 2, 3, padding=1),
            nn.BatchNorm2d(hidden_units * 2),
            nn.ReLU(),
            nn.Conv2d(hidden_units * 2, hidden_units * 2, 3, padding=1),
            nn.BatchNorm2d(hidden_units * 2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2)
        )

        self.conv_block_4 = nn.Sequential(
            nn.Conv2d(hidden_units * 2, hidden_units * 2, 3, padding=1),
            nn.BatchNorm2d(hidden_units * 2),
            nn.ReLU(),
            nn.Conv2d(hidden_units * 2, hidden_units * 2, 3, padding=1),
            nn.BatchNorm2d(hidden_units * 2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2)
        )

        self.conv_block_5 = nn.Sequential(
            nn.Conv2d(hidden_units * 2, hidden_units * 2, 3, padding=1),
            nn.BatchNorm2d(hidden_units * 2),
            nn.ReLU(),
            nn.Conv2d(hidden_units * 2, hidden_units * 2, 3, padding=1),
            nn.BatchNorm2d(hidden_units * 2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2)
        )

        self.dropout = nn.Dropout(0.5)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(hidden_units * 2, output_shape)
        )

    def forward(self, x):
        x = self.conv_block_1(x)
        x = self.conv_block_2(x)
        x = self.conv_block_3(x)
        x = self.conv_block_4(x)
        x = self.conv_block_5(x)
        x = self.dropout(x)
        return self.classifier(x)

class EarlyStopping:
    def __init__(self, patience=10, delta=0):
        self.patience = patience
        self.delta = delta

        self.best_loss = float("inf")
        self.counter = 0
        self.early_stop = False
        self.best_model_state = None

    def __call__(self, val_loss, model):

        if val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_model_state = copy.deepcopy(model.state_dict())

        else:
            self.counter += 1

            if self.counter >= self.patience:
                self.early_stop = True

    def load_best_model(self, model):
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)

def train_step(
    model,
    dataloader,
    loss_fn,
    optimizer,
    scaler,
    device
):
    model.train()

    train_loss = 0.0
    train_correct = 0
    total_samples = 0

    for X, y in dataloader:

        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.amp.autocast("cuda"):

            y_pred = model(X)

            loss = loss_fn(y_pred, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()

        preds = y_pred.argmax(dim=1)

        train_correct += (preds == y).sum().item()
        total_samples += y.size(0)

    train_loss /= len(dataloader)
    train_accuracy = train_correct / total_samples

    return train_loss, train_accuracy

# create a test step
def test_step(
    model,
    dataloader,
    loss_fn,
    device
):
    model.eval()

    test_loss = 0.0
    test_correct = 0
    total_samples = 0

    with torch.inference_mode():

        for X, y in dataloader:

            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            y_pred = model(X)

            loss = loss_fn(y_pred, y)

            test_loss += loss.item()

            preds = y_pred.argmax(dim=1)

            test_correct += (preds == y).sum().item()
            total_samples += y.size(0)

    test_loss /= len(dataloader)
    test_accuracy = test_correct / total_samples

    return test_loss, test_accuracy

def train(
    model,
    train_dataloader,
    test_dataloader,
    optimizer,
    scheduler,
    loss_fn,
    epochs,
    device
):

    scaler = torch.amp.GradScaler("cuda")

    early_stopping = EarlyStopping(patience=10)

    for epoch in range(epochs):

        train_loss, train_acc = train_step(
            model=model,
            dataloader=train_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scaler=scaler,
            device=device
        )

        test_loss, test_acc = test_step(
            model=model,
            dataloader=test_dataloader,
            loss_fn=loss_fn,
            device=device
        )

        scheduler.step(test_loss)

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Train Acc: {train_acc:.4f} "
            f"| Test Loss: {test_loss:.4f} "
            f"| Test Acc: {test_acc:.4f}"
        )

        early_stopping(test_loss, model)

        if early_stopping.early_stop:
            print("Early stopping triggered.")
            early_stopping.load_best_model(model)
            break

if __name__ == "__main__":

    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    model = CNN(
        input_shape=3,
        hidden_units=128,
        output_shape=len(train_data.classes)
    ).to(device)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.1
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=3
        )


    train(
        model=model,
        train_dataloader=train_dataloader_simple,
        test_dataloader=test_dataloader_simple,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        epochs=1000,

        device=device
    )



"""
    MODEL_PATH = Path("Models")
    MODEL_PATH.mkdir(parents = True, exist_ok = True)
    MODEL_NAME = "Cats_Dogs.pth"
    MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME
    torch.save(obj = model.state_dict(), f = MODEL_SAVE_PATH)
"""
