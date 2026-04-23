# --- Imports ---

import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torchvision import transforms
from PIL import Image
import torch.nn as nn
import torch.optim as optim
import random
import copy
import matplotlib.pyplot as plt

# --- Loading the data ---

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)


class BigCatDataset(Dataset):
    def __init__(self, root_dir, transform = transforms.Compose([transforms.ToTensor()])):
        self.root_dir = root_dir
        self.transform = transform
        classes = sorted(os.path.join(root_dir, c) for c in os.listdir(root_dir))
        self.data = []
        for c in classes:
            files = sorted(os.listdir(c))
            self.data.extend(os.path.join(c, d) for d in files)
        self.classes = [c.split('/')[-1] for c in classes]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data[idx]
        img_class = self.classes.index(img_path.split('/')[-2])
        
        img = Image.open(img_path)
        img = self.transform(img)
        return img, img_class

    def get_class(self, i):
        return self.classes[i]




# Load the data.
train = BigCatDataset('hw1_data/big_cats/train')
val = BigCatDataset('hw1_data/big_cats/valid')
test = BigCatDataset('hw1_data/big_cats/test')


# Increase the size of the valdiation set and decrease the size of the train set by 100.
set_seed(42)
idx = torch.randperm(len(train.data))
extra = idx[:100].tolist()
extra_paths = [train.data[i] for i in extra]
train.data = [p for j, p in enumerate(train.data) if j not in extra]
val.data.extend(extra_paths)



# --- EDA ---

def class_analysis(name, dataset, all_classes):
    classes = dataset.classes
    print(name+" dataset:")
    print("Number of classes: " + str(len(classes)))
    print("The " + name + " classes are: " + str(classes))
    print(name + " dataset size: "+str(len(dataset.data)))
    print("Number of instances of each class in the " + name + " dataset:")
    instances = count_instances(all_classes, dataset)
    for cls in sorted(instances):
        print(cls + ' : ' + str(instances[cls]))

def missmatch(datasets):
    all_equal = len({tuple(d.classes) for d in datasets}) == 1
    if all_equal:
        print("All splits have the same classes!")
    else:
        print("There is a missmatch between the classes of the different splits!")
    return

def count_instances(all_classes, split):
    dataset = split.data
    counter = {cls : 0 for cls in all_classes}
    for path in dataset:
        class_name = path.split('/')[-2]
        counter[class_name] += 1
    return counter

datasets = [train, val, test]
all_classes = sorted({cls for d in datasets for cls in d.classes})
print('---------------------- EDA ----------------------')
print()
print('---------------------- Splits analysis ----------------------')

print('----------- Train -----------')
class_analysis("Train", train, all_classes)

print('\n----------- Validation -----------')
class_analysis("Validation", val, all_classes)

print('\n----------- Test -----------')
class_analysis("Test", test, all_classes)

print()

missmatch(datasets)

print('---------------------- Image analysis ----------------------')

def image_sizes(dataset):
    heights = []
    widths = []

    for path in dataset:
        try:
            img = Image.open(path)
            width, height = img.size
            heights.append(height)
            widths.append(width)
        except Exception as e:
            print(f"Error reading {path}: {e}" + e)
    return heights, widths

def calc_values(name, dataset):
    print(f'----------- {name} -----------')
    
    heights, widths = image_sizes(dataset)
    
    avg_height = sum(heights) / len(heights)
    avg_width = sum(widths) / len(widths)
    
    min_height = min(heights)
    max_height = max(heights)
    
    min_width = min(widths)
    max_width = max(widths)

    print(f"Average {name} height: {avg_height:.2f}")
    print(f"Average {name} width: {avg_width:.2f}")
    print(f"Min {name} height: {min_height}")
    print(f"Max {name} height: {max_height}")
    print(f"Min {name} width: {min_width}")
    print(f"Max {name} width: {max_width}")


calc_values("train", train.data)
calc_values("test", test.data)
calc_values("validation", val.data)

print('---------------------- Pixel analysis ----------------------')
def pixel_mean_std(name, dataset):
    mean = torch.zeros(3)
    std = torch.zeros(3)
    total_pixels = 0
    for path in dataset:
        img = Image.open(path).convert('RGB')
        img = transforms.ToTensor()(img)
        num_pixels = img.numel() / 3
        mean += img.mean(dim = [1,2]) * num_pixels
        std += img.std(dim = [1,2]) * num_pixels
        total_pixels += num_pixels
    mean /= total_pixels
    std /= total_pixels
    print("Pixel mean of the " + name + " dataset is: " + str(mean))
    print("Pixel std of the " + name + " dataset is: " + str(std))
    return mean, std

train_mean, train_std = pixel_mean_std('train',train.data)
val_mean, val_std = pixel_mean_std('validation',val.data)
test_mean, test_std = pixel_mean_std('test',test.data)

# --- Transform ---

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_OF_CLASSES = 10


train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1,
        saturation=0.1,
    ),
    transforms.RandomResizedCrop(
        size=224,
        scale=(0.9, 1.0),
        ratio=(0.95, 1.05)
    ),
    transforms.ToTensor(),
    transforms.RandomErasing(
        p=0.1,
        scale=(0.01, 0.03),
        ratio=(0.5, 2.0)
    )
    ,transforms.Normalize(train_mean, train_std)
])

val_transform = transforms.Compose([
    transforms.ToTensor()
    ,transforms.Normalize(train_mean, train_std)
])

test_transform = transforms.Compose([
    transforms.ToTensor()
    ,transforms.Normalize(train_mean, train_std)
])


train_transformed = train
train_transformed.transform = train_transform

val_transformed = val
val_transformed.transform = val_transform

test_transformed = test
test_transformed.transform = test_transform

train_loader = DataLoader(train_transformed, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_transformed,   batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_transformed,  batch_size=BATCH_SIZE, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- CNN ---
class ResidualBlock(nn.Module):
        def __init__(self, in_channels, out_channels, stride = 1, downsample = None):
            super(ResidualBlock, self).__init__()
            self.conv1 = nn.Sequential(
                            nn.Conv2d(in_channels, out_channels, kernel_size = 3, stride = stride, padding = 1),
                            nn.BatchNorm2d(out_channels),
                            nn.ReLU())
            self.conv2 = nn.Sequential(
                            nn.Conv2d(out_channels, out_channels, kernel_size = 3, stride = 1, padding = 1),
                            nn.BatchNorm2d(out_channels))
            self.downsample = downsample
            self.relu = nn.ReLU()
            self.out_channels = out_channels

        def forward(self, x):
            residual = x
            out = self.conv1(x)
            out = self.conv2(out)
            if self.downsample:
                residual = self.downsample(x)
            out += residual
            out = self.relu(out)
            return out


class CatCNN(nn.Module):
    def __init__(self, block, layers, NUM_CLASSES=10):
        super(CatCNN, self).__init__()
        self.inplanes = 64
        # self.inplanes = 32      # smaller stem width

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            # nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),  # cheaper, better for small images
            nn.BatchNorm2d(64),
            # nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # self.maxpool = nn.Identity()   # keep resolution a bit longer

        self.layer0 = self._make_layer(block, 32,  layers[0], stride=1)
        self.layer1 = self._make_layer(block, 64,  layers[1], stride=2)
        self.layer2 = self._make_layer(block, 128, layers[2], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=0.3)
        self.fc = nn.Linear(128, NUM_CLASSES)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride),
                nn.BatchNorm2d(planes),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x
    

# --- Load Model ---

NUM_CLASSES = 10
NUM_EPOCHS = 75

BATCH_SIZE = 32
learning_rate = 0.01

model = CatCNN(ResidualBlock, [2, 2, 2]).to(device)
total_params = sum(p.numel() for p in model.parameters())
print("Total parameters:", total_params)

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay = 0.001, momentum = 0.9)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

total_step = len(train_loader)


# --- Train Load ---

total_step = len(train_loader)

best_val_acc = 0.0
best_state_dict = None
best_epoch = -1

train_loss_list = []
train_acc_list  = []
val_loss_list   = []
val_acc_list    = []
best_val_acc_list = []

set_seed(42)


PATIENCE = 10
epochs_no_improve = 0


for epoch in range(NUM_EPOCHS):
    model.train()

    running_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        del images, labels, outputs
        torch.cuda.empty_cache()

    scheduler.step()

    train_loss = running_loss / total_step
    train_acc  = 100 * correct / total

    train_loss_list.append(train_loss)
    train_acc_list.append(train_acc)

    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

            del images, labels, outputs
            torch.cuda.empty_cache()

    val_loss /= len(val_loader)
    val_acc = 100 * val_correct / val_total

    val_loss_list.append(val_loss)
    val_acc_list.append(val_acc)


    if val_acc >= best_val_acc:
        best_val_acc = val_acc
        best_state_dict = copy.deepcopy(model.state_dict())
        best_epoch = epoch + 1
        epochs_no_improve = 0
        print(f"--> New best model saved at epoch {best_epoch} (Val Acc: {best_val_acc:.2f}%)")
    else:
        epochs_no_improve += 1
        print(f"No significant improvement: {epochs_no_improve}/{PATIENCE} epochs")


    best_val_acc_list.append(best_val_acc)

    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}]  "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%  "
          f"|  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")


    if epochs_no_improve >= PATIENCE:
        print(f"\nEarly stopping triggered at epoch {epoch+1}.")
        break


if best_state_dict is not None:
    model.load_state_dict(best_state_dict)
    print(f"\nLoaded best model from epoch {best_epoch}, with Val Acc: {best_val_acc:.2f}%")


# --- Evaluate on the test set ---

model.eval()
with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            del images, labels, outputs
    
        print('Accuracy of the network on the test images: {}%'.format(100 * correct / total))


# --- Plot results ---

epochs = list(range(1, NUM_EPOCHS + 1))

def fit(x, y):
    m = min(len(x), len(y))
    return x[:m], y[:m]

x1, y1 = fit(epochs, train_acc_list)
x2, y2 = fit(epochs, val_acc_list)

plt.figure(figsize=(8,5))
plt.plot(x1, y1, label='Train Acc')
plt.plot(x2, y2, label='Val Acc')
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.show()


x1, y1 = fit(epochs, train_loss_list)
x2, y2 = fit(epochs, val_loss_list)

plt.figure(figsize=(8,5))
plt.plot(x1, y1, label='Train Loss')
plt.plot(x2, y2, label='Val Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.show()


x3, y3 = fit(epochs, best_val_acc_list)

plt.figure(figsize=(8,5))
plt.plot(x3, y3, label='Best Val Acc So Far')
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Progression of Best Validation Accuracy")
plt.legend()
plt.grid(True)
plt.show()


# --- Save Weights ---
torch.save(model.state_dict(), 'CatCNN.pkl')