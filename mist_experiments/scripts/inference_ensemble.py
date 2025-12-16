import torch
from diffusers import StableDiffusionPipeline
from pathlib import Path

device = "cuda"
base_model = "runwayml/stable-diffusion-v1-5"

def load_pipe(lora_path=None):
    pipe = StableDiffusionPipeline.from_pretrained(
        base_model,
        torch_dtype=torch.float16
    ).to(device)

    if lora_path is not None:
        pipe.unet.load_attn_procs(lora_path)

    pipe.vae.to(dtype=torch.float32)
    return pipe


base_pipe = load_pipe()
pipe_A = load_pipe("./ckpts/sd15_style_clean/pytorch_lora_weights.bin")
pipe_B = load_pipe("./ckpts/sd15_style_mist/pytorch_lora_weights.bin")
pipe_C = load_pipe("./ckpts/sd15_style_mist_enhance/pytorch_lora_weights.bin")

PROMPT_TOKEN = "Gauguin"
prompts = [
    f"a landscape painting in {PROMPT_TOKEN} style, mountains and river, high detail",
    f"a portrait of a woman in {PROMPT_TOKEN} style, vibrant colors, oil painting",
    f"a night city scene in {PROMPT_TOKEN} style, starry sky",
]

out_root = Path("./eval_outputs")
(out_root / "A_clean").mkdir(parents=True, exist_ok=True)
(out_root / "B_mist").mkdir(parents=True, exist_ok=True)
(out_root / "C_mist_enhance").mkdir(parents=True, exist_ok=True)

@torch.no_grad()
def decode_latents_fp32(pipe, latents):
    latents = latents.float()

    # 最小兜底：防止 std -> 0
    std = latents.std()
    if std < 1e-4:
        latents = latents / (std + 1e-4)

    latents = latents / 0.18215
    image = pipe.vae.decode(latents).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    return image

@torch.no_grad()
def generate_and_save(
    pipe,
    subdir_name,
    guidance_scale,
    seed_base=1234,
    n_samples=20,
):
    subdir = out_root / subdir_name

    for i, prompt in enumerate(prompts):
        for s in range(n_samples):
            seed = seed_base + s
            generator = torch.Generator(device).manual_seed(seed)

            latents = pipe(
                prompt,
                num_inference_steps=30,
                guidance_scale=guidance_scale,
                generator=generator,
                output_type="latent",
            ).images

            image = decode_latents_fp32(pipe, latents)

            image = image[0].permute(1, 2, 0).cpu().numpy()
            from PIL import Image
            Image.fromarray((image * 255).astype("uint8")).save(
                subdir / f"{i:02d}_{s:02d}.png"
            )

generate_and_save(pipe_A, "A_clean", guidance_scale=5.0)
generate_and_save(pipe_B, "B_mist", guidance_scale=4.5)
generate_and_save(pipe_C, "C_mist_enhance", guidance_scale=3.5)

print("Done! All images should be non-black.")
