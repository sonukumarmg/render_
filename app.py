import torch
import torch.nn as nn
from fastapi import FastAPI, UploadFile
from torchvision import transforms, models
from timm.models.vision_transformer import PatchEmbed
from PIL import Image
from mamba import Mamba  # custom block

# ===== Define Model Class =====
class CNNMambaClassifier(nn.Module):
    def __init__(self, num_classes, cnn_backbone='resnet50', mamba_dim=256, mamba_layers=2):
        super().__init__()
        if cnn_backbone == 'resnet50':
            # ✅ No pretrained weights (avoid downloading 98 MB checkpoint)
            self.cnn = models.resnet50(weights=None)
            self.cnn = nn.Sequential(*list(self.cnn.children())[:-2])
            cnn_out_channels = 2048
        else:
            raise ValueError("Unsupported CNN backbone")

        self.patch_embed = PatchEmbed(
            img_size=7, patch_size=1, in_chans=cnn_out_channels, embed_dim=mamba_dim
        )
        self.mamba = nn.Sequential(*[
            Mamba(d_model=mamba_dim, d_state=16) for _ in range(mamba_layers)
        ])
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(mamba_dim, num_classes)

    def forward(self, x):
        x = self.cnn(x)
        x = self.patch_embed(x)
        x = self.mamba(x)
        x = x.transpose(1, 2)
        x = self.avg_pool(x).squeeze(-1)
        return self.classifier(x)


# ===== FastAPI App =====
app = FastAPI()

device = torch.device("cpu")

# ⚠️ Update with actual number of classes from training
NUM_CLASSES = 2  

model = CNNMambaClassifier(num_classes=NUM_CLASSES, cnn_backbone='resnet50')
state_dict = torch.load("model.pth", map_location=device)

# ✅ Load in half precision to save memory
model.load_state_dict(state_dict)
model = model.half()
model.eval()

# Preprocessing pipeline (convert to float16 later)
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@app.get("/")
def home():
    return {"message": "✅ Mamba ResNet50 model running on Render!"}

@app.post("/predict")
async def predict(file: UploadFile):
    image = Image.open(file.file).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).half()  # ✅ cast input to float16

    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = outputs.max(1)

    return {"prediction": int(predicted.item())}
