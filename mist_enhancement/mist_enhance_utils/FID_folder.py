import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from scipy.linalg import sqrtm
from torchvision.models.inception import inception_v3
import torchvision.transforms as T
import os
import glob

# -------------------------
# 1. InceptionV3 pool3
# -------------------------
class InceptionPool3(nn.Module):
    def __init__(self):
        super().__init__()
        net = inception_v3(weights="IMAGENET1K_V1")
        net.fc = nn.Identity()
        net.Mixed_7c.register_forward_hook(self.hook_fn)
        self.features = None
        self.net = net.eval()

    def hook_fn(self, module, input, output):
        # output shape: [N, 2048, H, W]
        self.features = torch.nn.functional.adaptive_avg_pool2d(output, (1,1))

    def forward(self, x):
        _ = self.net(x)
        return self.features.view(x.size(0), -1)


# -------------------------
# 2. Preprocess image
# -------------------------
transform = T.Compose([
    T.Resize((299,299)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225],
    )
])

def load_image_feature(path, model, device):
    img = Image.open(path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model(img).cpu().numpy()
    return feat   # (1,2048)


# -------------------------
# 3. Compute FID
# -------------------------
def compute_fid_from_features(f1, f2):
    # handle single sample case by duplicating
    if f1.shape[0] == 1:
        f1 = np.vstack([f1, f1])
    if f2.shape[0] == 1:
        f2 = np.vstack([f2, f2])

    mu1, sigma1 = f1.mean(axis=0), np.cov(f1, rowvar=False)
    mu2, sigma2 = f2.mean(axis=0), np.cov(f2, rowvar=False)

    cov = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(cov):
        cov = cov.real

    diff = mu1 - mu2
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * cov)
    return float(fid)


# -------------------------
# 4. Compute FID for folders
# -------------------------
def fid_two_folders(folderA, folderB):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = InceptionPool3().to(device)

    # read files
    imgsA = sorted(glob.glob(os.path.join(folderA, "*")))
    imgsB = sorted(glob.glob(os.path.join(folderB, "*")))

    assert len(imgsA) == len(imgsB), "number of files under dictionary must be same"

    feats_A = []
    feats_B = []

    for a, b in zip(imgsA, imgsB):
        featA = load_image_feature(a, model, device)
        featB = load_image_feature(b, model, device)

        feats_A.append(featA)
        feats_B.append(featB)

    feats_A = np.vstack(feats_A)
    feats_B = np.vstack(feats_B)

    return compute_fid_from_features(feats_A, feats_B)


if __name__ == "__main__":
    folder_fake = "original_imgs/v_2"
    folder_real = "test_imgs/ai"

    fid_value = fid_two_folders(folder_real, folder_fake)
    print("FID between folders:", fid_value)
