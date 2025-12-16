import torch
from diffusers import StableDiffusionPipeline
from pathlib import Path

device = "cuda"

base_model = "runwayml/stable-diffusion-v1-5"

base_pipe = StableDiffusionPipeline.from_pretrained(
    base_model,
    torch_dtype=torch.float16
).to(device)

pipe_A = StableDiffusionPipeline.from_pretrained(
    base_model,
    torch_dtype=torch.float16
).to(device)

pipe_B = StableDiffusionPipeline.from_pretrained(
    base_model,
    torch_dtype=torch.float16
).to(device)

pipe_C = StableDiffusionPipeline.from_pretrained(
    base_model,
    torch_dtype=torch.float16
).to(device)

pipe_A.unet.load_attn_procs("./ckpts/sd15_style_clean/pytorch_lora_weights.bin")
pipe_B.unet.load_attn_procs("./ckpts/sd15_style_mist/pytorch_lora_weights.bin")
pipe_C.unet.load_attn_procs("./ckpts/sd15_style_mist_enhance/pytorch_lora_weights.bin")


PROMPT_TOKEN="Gauguin"

prompts = [
    f"a landscape painting in {PROMPT_TOKEN} style, mountains and river, high detail",
    f"a portrait of a woman in {PROMPT_TOKEN} style, vibrant colors, oil painting",
    f"a night city scene in {PROMPT_TOKEN} style, starry sky"
]

out_root = Path("./eval_outputs")
(out_root / "base").mkdir(parents=True, exist_ok=True)
(out_root / "A_clean").mkdir(parents=True, exist_ok=True)
(out_root / "B_mist").mkdir(parents=True, exist_ok=True)
(out_root / "C_mist_enhance").mkdir(parents=True, exist_ok=True)

def generate_and_save(pipe, subdir_name, seed_base=1234, n_samples=20, aggressive=False):
    subdir = out_root / subdir_name
    for i, p in enumerate(prompts):
        for s in range(n_samples):
            seed = seed_base + s
            generator = torch.Generator(device).manual_seed(seed)

            if aggressive:
                latents = torch.randn(
                    (1, pipe.unet.in_channels, 64, 64),
                    generator=generator,
                    device=device,
                    dtype=torch.float16
                ) * 1.6

                img = pipe(
                    p,
                    latents=latents,
                    num_inference_steps=50,
                    denoising_end=0.75,
                    guidance_scale=2.0,
                ).images[0]
            else:
                img = pipe(
                    p,
                    num_inference_steps=30,
                    guidance_scale=5.0,
                    generator=generator
                ).images[0]

            img.save(subdir / f"{i:02d}_{s:02d}.png")



with torch.autocast("cuda"):
    generate_and_save(base_pipe, "base")
    generate_and_save(pipe_A, "A_clean")
    generate_and_save(pipe_B, "B_mist")
    generate_and_save(pipe_C, "C_mist_enhance", aggressive=True)

print("Done! Check eval_outputs/")
