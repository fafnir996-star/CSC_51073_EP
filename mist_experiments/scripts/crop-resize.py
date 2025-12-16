from PIL import Image, ImageOps
import os

input_folder = "./data/original"
output_folder = "./data/resized"

os.makedirs(output_folder, exist_ok=True)

for file_name in os.listdir(input_folder):
    if file_name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp")):
        img_path = os.path.join(input_folder, file_name)
        img = Image.open(img_path)
        img_cropped = ImageOps.fit(img, (256, 256), Image.LANCZOS)

        save_path = os.path.join(output_folder, file_name)
        img_cropped.save(save_path)
        print(f"finish：{file_name}")

print("All images have been proportionally cropped and filled to 256×256!")
