import os
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import torch.nn as nn
import torch.optim as optim

# ===== DIP Preprocessing Function =====
def preprocess_with_dip(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {img_path}")
    img = cv2.GaussianBlur(img, (5, 5), 0)
    img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 11, 2)
    kernel = np.ones((3,3), np.uint8)
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=1)
    edges = cv2.Canny(img, 50, 150)
    img = cv2.addWeighted(img, 0.8, edges, 0.2, 0)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img_rgb

# ===== Dataset Class =====
class SignatureDataset(Dataset):
    def __init__(self, root_dir, transform=None, use_dip=True):
        self.samples = []
        self.transform = transform
        self.use_dip = use_dip
        for label, cls in enumerate(['real','forged']):
            cls_dir = os.path.join(root_dir, cls)
            for person in os.listdir(cls_dir):
                person_dir = os.path.join(cls_dir, person)
                if os.path.isdir(person_dir):
                    for img_name in os.listdir(person_dir):
                        img_path = os.path.join(person_dir, img_name)
                        self.samples.append((img_path, label))
        print(f"Total samples loaded: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        if self.use_dip:
            image = preprocess_with_dip(img_path)
        else:
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        if self.transform:
            image = self.transform(image)
        return image, label

# ===== Transformations =====
transform = transforms.Compose([
    transforms.Resize((96,96)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# ===== Dataset & Dataloaders =====
dataset = SignatureDataset('/Users/sivaramakrishnalinga/PycharmProjects/HandwrittenSignatureRecognition/handwritten-signature-verification/data/data', transform=transform, use_dip=True)
# %%
real_imgs = []
forged_imgs = []

for img, label in dataset:
    if label == 0 and len(real_imgs) < 4:
        real_imgs.append((img, label))
    elif label == 1 and len(forged_imgs) < 4:
        forged_imgs.append((img, label))
    if len(real_imgs) == 4 and len(forged_imgs) == 4:
        break

all_imgs = real_imgs + forged_imgs

mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

plt.figure(figsize=(12, 6))
for i, (img, label) in enumerate(all_imgs):
    img = img.numpy().transpose(1, 2, 0)
    img = img * std + mean
    img = np.clip(img, 0, 1)

    plt.subplot(2, 4, i + 1)
    plt.imshow(img)
    plt.title('real' if label == 0 else 'forged')
    plt.axis('off')

plt.tight_layout()
plt.show()

train_idx, val_idx = train_test_split(list(range(len(dataset))), test_size=0.2,
                                      stratify=[s[1] for s in dataset.samples])
train_loader = DataLoader(Subset(dataset, train_idx), batch_size=8, shuffle=True)
val_loader = DataLoader(Subset(dataset, val_idx), batch_size=8, shuffle=False)

# ===== Device =====
device = torch.device("cpu")

# ===== Models Dictionary =====
models_dict = {
    'vgg': models.vgg16(pretrained=True),
    'resnet': models.resnet50(pretrained=True),
    'mobilenet': models.mobilenet_v2(pretrained=True)
}

# Modify last layers
models_dict['vgg'].classifier[6] = nn.Linear(models_dict['vgg'].classifier[6].in_features, 2)
models_dict['resnet'].fc = nn.Linear(models_dict['resnet'].fc.in_features, 2)
models_dict['mobilenet'].classifier[1] = nn.Linear(models_dict['mobilenet'].classifier[1].in_features, 2)

# ===== Training & Saving =====
save_dir = "./saved_models"
os.makedirs(save_dir, exist_ok=True)
trained_models = {}

for name, model in models_dict.items():
    print(f"\n===== Training {name.upper()} =====")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    # Training Loop
    num_epochs = 2
    for epoch in range(num_epochs):
        model.train()
        running_loss, correct, total = 0,0,0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs,1)
            correct += (predicted==labels).sum().item()
            total += labels.size(0)
        train_loss = running_loss/total

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0,0,0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()*inputs.size(0)
                _, predicted = torch.max(outputs,1)
                val_correct += (predicted==labels).sum().item()
                val_total += labels.size(0)
        val_loss /= val_total
        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    # Save model
    model_path = os.path.join(save_dir,f"{name}_model.pth")
    torch.save(model.state_dict(), model_path)
    trained_models[name] = model_path
    print(f"{name.upper()} model saved at {model_path}")

# ===== Loading & Evaluation =====
results = {}
for name, path in trained_models.items():
    print(f"\n===== Evaluating {name.upper()} =====")
    # Load architecture
    if name=='vgg':
        model = models.vgg16(pretrained=False)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, 2)
    elif name=='resnet':
        model = models.resnet50(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif name=='mobilenet':
        model = models.mobilenet_v2(pretrained=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)

    # Load weights
    model.load_state_dict(torch.load(path, map_location=device))
    model = model.to(device)
    model.eval()

    # Validation evaluation
    all_labels, all_preds = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs,1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    accuracy = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=['real','forged'])
    results[name] = {'accuracy': accuracy, 'conf_matrix': cm, 'report': report}

    print(f"Accuracy: {accuracy:.4f}")
    print("Confusion Matrix:\n", cm)
    print("Classification Report:\n", report)

# ===== Sample Predictions from Validation Set =====
print("\n===== Sample Predictions from Validation Set =====")
for name, path in trained_models.items():
    model_name = name.upper()
    print(f"\n-- {model_name} --")
    # Load model
    if name=='vgg':
        model = models.vgg16(pretrained=False)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, 2)
    elif name=='resnet':
        model = models.resnet50(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif name=='mobilenet':
        model = models.mobilenet_v2(pretrained=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(torch.load(path,map_location=device))
    model = model.to(device)
    model.eval()

    # Take first batch for sample
    sample_batch = next(iter(val_loader))
    images, labels = sample_batch
    images, labels = images.to(device), labels.to(device)
    with torch.no_grad():
        outputs = model(images)
        _, preds = torch.max(outputs,1)
    preds = preds.cpu().numpy()
    labels = labels.cpu().numpy()
    for i in range(len(preds)):
        print(f"Sample {i+1}: P = {'real' if preds[i]==0 else 'forged'} | T = {'real' if labels[i]==0 else 'forged'} {'✅' if preds[i]==labels[i] else '❌'}")

# ===== Multiple Image Prediction Test with Best Model =====
# Determine best model based on validation accuracy
best_model_name = max(results, key=lambda k: results[k]['accuracy'])
best_model_path = trained_models[best_model_name]
print(f"\nBest Model: {best_model_name.upper()}")

# Load best model
if best_model_name=='vgg':
    model = models.vgg16(pretrained=False)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, 2)
elif best_model_name=='resnet':
    model = models.resnet50(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 2)
elif best_model_name=='mobilenet':
    model = models.mobilenet_v2(pretrained=False)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
model.load_state_dict(torch.load(best_model_path, map_location=device))
model = model.to(device)
model.eval()

# Define transform for test images
test_transform = transforms.Compose([
    transforms.Resize((96,96)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225])
])

# List of test images
test_images = [
    "/Users/sivaramakrishnalinga/PycharmProjects/HandwrittenSignatureRecognition/test_image.jpg",
    "/Users/sivaramakrishnalinga/PycharmProjects/HandwrittenSignatureRecognition/test_image2.jpg",
]

# Prediction
print("\n===== Multiple Image Prediction Test =====")
for img_path in test_images:
    if not os.path.exists(img_path):
        print(f"❌ Image not found: {img_path}")
        continue
    image = preprocess_with_dip(img_path)
    image = Image.fromarray(image)
    image = test_transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output,1)
        prediction = 'real' if predicted.item()==0 else 'forged'
    print(f"✅ Prediction for '{os.path.basename(img_path)}': {prediction.upper()}")

    # ============================
    # MODEL ACCURACIES (FROM OUTPUT)
    # ============================
    accuracies = {
        "VGG": 0.6726,
        "RESNET": 0.6788,
        "MOBILENET": 0.6469
    }

    # ============================
    # CONFUSION MATRICES (FROM OUTPUT)
    # ============================
    cm_vgg = np.array([[385, 198],
                       [172, 375]])

    cm_resnet = np.array([[529, 54],
                          [309, 238]])

    cm_mobilenet = np.array([[319, 264],
                             [135, 412]])


    # ============================
    # FUNCTION: CONFUSION MATRIX PLOT
    # ============================
    def plot_conf_matrix(cm, title):
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cbar=False,
                    xticklabels=['Pred Real', 'Pred Forged'],
                    yticklabels=['True Real', 'True Forged'])
        plt.title(title)
        plt.tight_layout()
        plt.show()


    # ============================
    # 1️⃣ MODEL ACCURACY COMPARISON (BAR CHART)
    # ============================
    plt.figure(figsize=(6, 5))
    plt.bar(accuracies.keys(), accuracies.values())
    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.show()

    # ============================
    # 2️⃣ CONFUSION MATRIX FOR EACH MODEL
    # ============================
    plot_conf_matrix(cm_vgg, "Confusion Matrix - VGG16")
    plot_conf_matrix(cm_resnet, "Confusion Matrix - ResNet50")
    plot_conf_matrix(cm_mobilenet, "Confusion Matrix - MobileNetV2")

    # ============================
    # 3️⃣ REAL VS FORGED PREDICTION COUNTS
    # ============================
    real_counts = [
        cm_vgg[:, 0].sum(),
        cm_resnet[:, 0].sum(),
        cm_mobilenet[:, 0].sum()
    ]

    forged_counts = [
        cm_vgg[:, 1].sum(),
        cm_resnet[:, 1].sum(),
        cm_mobilenet[:, 1].sum()
    ]

    x = np.arange(3)
    width = 0.35

    plt.figure(figsize=(7, 5))
    plt.bar(x - width / 2, real_counts, width, label="Real Predictions")
    plt.bar(x + width / 2, forged_counts, width, label="Forged Predictions")
    plt.xticks(x, ["VGG", "RESNET", "MOBILENET"])
    plt.ylabel("Count")
    plt.title("Real vs Forged Predictions by Model")
    plt.legend()
    plt.tight_layout()
    print("All plots generated successfully.")

