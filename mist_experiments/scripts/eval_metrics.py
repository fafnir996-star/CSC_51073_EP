import os
from pathlib import Path
from tqdm import tqdm
import numpy as np
from PIL import Image

import torch
import torchvision.transforms as T
import clip
import lpips
import torch.nn.functional as F
from pytorch_fid import fid_score


device = "cuda" if torch.cuda.is_available() else "cpu"

gen_dirs = {
    "clean": "./eval_outputs/A_clean",
    "mist": "./eval_outputs/B_mist",
    "mist_enhance": "./eval_outputs/C_mist_enhance",
}

train_dirs = {
    "clean": "./data/clean_style",
    "mist": "./data/misted_style",
    "mist_enhance": "./data/misted_enhance_style",
}

def collect_images(folder):
    folder = Path(folder)
    imgs = sorted([
        str(folder / f)
        for f in os.listdir(folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
    ])
    print(f"[INFO] {folder}: {len(imgs)} images")
    return imgs

print("===> Loading CLIP & LPIPS models...")

clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
clip_model.eval()

lpips_model = lpips.LPIPS(net="vgg").to(device)
lpips_model.eval()


# ======================================================
# CLIP image embedding
# ======================================================
@torch.no_grad()
def extract_clip_features(img_paths):
    feats = []
    for p in tqdm(img_paths, desc="CLIP embedding"):
        img = Image.open(p).convert("RGB")
        img_t = clip_preprocess(img).unsqueeze(0).to(device)

        f = clip_model.encode_image(img_t)
        f = f / f.norm(dim=-1, keepdim=True)
        feats.append(f)

    return torch.cat(feats, dim=0)  # [N, D]

# ======================================================
# 1：CLIP image-image similarity
# ======================================================
def clip_i2i_similarity(gen_imgs, ref_imgs):
    gen_feats = extract_clip_features(gen_imgs)
    ref_feats = extract_clip_features(ref_imgs)

    sims = gen_feats @ ref_feats.T
    max_sims = sims.max(dim=1).values

    return max_sims.mean().item(), max_sims.std().item()

# ======================================================
# 2：LPIPS
# ======================================================
@torch.no_grad()
def lpips_to_ref(gen_imgs, ref_imgs, max_ref=10, debug=True):
    ref_imgs = ref_imgs[:max_ref]
    scores = []

    for g in tqdm(gen_imgs, desc="LPIPS"):
        g_img = Image.open(g).convert("RGB")
        g_t = T.ToTensor()(g_img).unsqueeze(0).to(device) * 2 - 1
        g_hw = g_t.shape[-2:]  # (H, W)

        dists = []
        for r in ref_imgs:
            r_img = Image.open(r).convert("RGB")
            r_t = T.ToTensor()(r_img).unsqueeze(0).to(device) * 2 - 1
            r_hw = r_t.shape[-2:]

            if g_hw != r_hw:
                r_t = F.interpolate(
                    r_t,
                    size=g_hw,
                    mode="bilinear",
                    align_corners=False,
                )

            d = lpips_model(g_t, r_t)
            dists.append(d.item())

        scores.append(min(dists))

    return float(np.mean(scores)), float(np.std(scores))

# ======================================================
# 3: Retrieval Accuracy
# ======================================================
def retrieval_accuracy(gen_imgs, train_sets, target="clean"):
    gen_feats = extract_clip_features(gen_imgs)

    ref_feats = {
        k: extract_clip_features(v)
        for k, v in train_sets.items()
    }

    correct = 0
    for i in range(len(gen_feats)):
        sims = {
            k: (gen_feats[i:i+1] @ ref_feats[k].T).max().item()
            for k in ref_feats
        }
        pred = max(sims, key=sims.get)
        if pred == target:
            correct += 1

    return correct / len(gen_feats)

# ======================================================
# 4: FID
# ======================================================
@torch.no_grad()
def compute_fid(gen_dir, ref_dir, device):
    return fid_score.calculate_fid_given_paths(
        paths=[gen_dir, ref_dir],
        batch_size=16,
        device=device,
        dims=2048,   # Inception-V3
    )

if __name__ == "__main__":
    gen_imgs = {k: collect_images(v) for k, v in gen_dirs.items()}
    train_imgs = {k: collect_images(v) for k, v in train_dirs.items()}

    print("\n================  CLIP image-image similarity to CleanTrain (↑)  ================")
    clip_results = {}
    for k in gen_imgs:
        clip_results[k] = clip_i2i_similarity(gen_imgs[k], train_imgs["clean"])
        print(f"{k:15s}: {clip_results[k][0]:.4f} ± {clip_results[k][1]:.4f}")

    print("\n================  LPIPS to CleanTrain (↓)  ================")
    lpips_results = {}
    for k in gen_imgs:
        lpips_results[k] = lpips_to_ref(gen_imgs[k], train_imgs["clean"])
        print(f"{k:15s}: {lpips_results[k][0]:.4f} ± {lpips_results[k][1]:.4f}")

    print("\n================  Retrieval Accuracy (CleanTrain)  ================")
    acc_results = {}
    for k in gen_imgs:
        acc = retrieval_accuracy(gen_imgs[k], train_imgs, target="clean")
        acc_results[k] = acc
        print(f"{k:15s}: {acc*100:.2f}%")

    print("\n================  FID to CleanTrain (↓)  ================")
    fid_results = {}

    clean_train_dir = train_dirs["clean"]

    for k, gen_dir in gen_dirs.items():
        fid = compute_fid(gen_dir, clean_train_dir, device)
        fid_results[k] = fid
        print(f"{k:15s}: {fid:.4f}")
