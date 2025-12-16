import cv2
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm


def generate_target_y_adaptive(
        x,
        patch_size=64,
        num_theta_bins=60,
        mid_low_ratio=0.05,
        mid_high_ratio=0.9,
        binary_threshold=None,
):
    """
    Generate an adaptive target image

    Args:
        x: Input grayscale image (H, W), value range [0, 1] or [0, 255]
        patch_size: Patch size
        num_theta_bins: Number of angular bins
        mid_low_ratio: Lower bound ratio of mid-frequency range
        mid_high_ratio: Upper bound ratio of mid-frequency range
        binary_threshold: Binarization threshold (None means no binarization)

    Returns:
        y_rgb: Target image in RGB format (H, W, 3)
    """

    # Step 0: Basic preparation
    x = x.astype(np.float32)
    if x.max() > 1.0 + 1e-5:
        x = x / 255.0

    H, W = x.shape

    # Step 1: Apply FFT to the input image to obtain amplitude spectrum A_x
    X = np.fft.fft2(x)
    X_shift = np.fft.fftshift(X)
    A_x = np.abs(X_shift)

    # Construct frequency-domain coordinate grid (u, v)
    cy, cx = H // 2, W // 2
    u = np.arange(W) - cx
    v = np.arange(H) - cy
    U, V = np.meshgrid(u, v)

    R = np.sqrt(U ** 2 + V ** 2)
    Theta = np.arctan2(V, U)

    # Step 2: Compute radial energy E_x(r)
    R_int = np.round(R).astype(int)
    max_r = R_int.max()

    E_x = np.bincount(R_int.ravel(), weights=A_x.ravel(), minlength=max_r + 1)
    E_x_norm = E_x / (E_x.max() + 1e-8)
    W_r = 1.0 - E_x_norm

    r_indices = np.arange(max_r + 1)
    mid_low = int(mid_low_ratio * max_r)
    mid_high = int(mid_high_ratio * max_r)
    mask_mid = (r_indices >= mid_low) & (r_indices <= mid_high)
    W_r_mid = np.zeros_like(W_r)
    W_r_mid[mask_mid] = W_r[mask_mid]

    # Step 3: Compute directional energy D_x(θ)
    theta_bins = np.linspace(-np.pi, np.pi, num_theta_bins + 1)
    D_x = np.zeros(num_theta_bins, dtype=np.float32)

    for i in range(num_theta_bins):
        mask_theta = (Theta >= theta_bins[i]) & (Theta < theta_bins[i + 1])
        D_x[i] = np.sum(A_x[mask_theta])

    D_x_norm = D_x / (D_x.max() + 1e-8)
    D_y = 1.0 - D_x_norm

    # Step 4: Construct adaptive amplitude A_P(u, v) in the patch frequency domain
    p = patch_size
    up = np.arange(p) - p // 2
    vp = np.arange(p) - p // 2
    U_p, V_p = np.meshgrid(up, vp)

    R_p = np.sqrt(U_p ** 2 + V_p ** 2)
    Theta_p = np.arctan2(V_p, U_p)

    R_p_norm = R_p / (R_p.max() + 1e-8)
    r_samples = R_p_norm * max_r
    r_samples_flat = r_samples.ravel()

    W_r_mid_interp_flat = np.interp(
        r_samples_flat,
        np.arange(max_r + 1),
        W_r_mid
    )
    W_r_mid_interp = W_r_mid_interp_flat.reshape(p, p)

    D_y_map = np.zeros((p, p), dtype=np.float32)
    for i in range(num_theta_bins):
        mask_theta_p = (Theta_p >= theta_bins[i]) & (Theta_p < theta_bins[i + 1])
        D_y_map[mask_theta_p] = D_y[i]

    A_P = W_r_mid_interp * D_y_map
    A_P = A_P / (A_P.max() + 1e-8)

    # Step 5: Random phase + IFFT to obtain texture patch P
    phi_P = np.random.uniform(-np.pi, np.pi, size=(p, p)).astype(np.float32)
    F_P_shift = A_P * np.exp(1j * phi_P)
    F_P = np.fft.ifftshift(F_P_shift)
    P_complex = np.fft.ifft2(F_P)
    P = np.real(P_complex)

    P = (P - P.min()) / (P.max() - P.min() + 1e-8)

    if binary_threshold is not None:
        P = (P > binary_threshold).astype(np.float32)

    # Step 6: Tile the patch to construct the final target y(x)
    rep_h = int(np.ceil(H / p))
    rep_w = int(np.ceil(W / p))

    tiled = np.tile(P, (rep_h, rep_w))
    y = tiled[:H, :W]

    y = (y - y.min()) / (y.max() - y.min() + 1e-8)
    y_rgb = np.stack([y, y, y], axis=-1)

    return y_rgb


def process_single_image(
        input_path,
        output_path=None,
        patch_size=64,
        num_theta_bins=60,
        mid_low_ratio=0.05,
        mid_high_ratio=0.9,
        binary_threshold=None,
):
    """
    Process a single image

    Args:
        input_path: Input image path
        output_path: Output path (None means auto-generated)
        Other parameters: See generate_target_y_adaptive

    Returns:
        output_path: Saved output path
    """
    # Read image
    img_gray = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
    img_gray = cv2.resize(img_gray, target_size, interpolation=cv2.INTER_LINEAR)
    if img_gray is None:
        raise ValueError(f"Failed to read image: {input_path}")

    img_gray = img_gray.astype(np.float32) / 255.0

    # Generate target
    y = generate_target_y_adaptive(
        img_gray,
        patch_size=patch_size,
        num_theta_bins=num_theta_bins,
        mid_low_ratio=mid_low_ratio,
        mid_high_ratio=mid_high_ratio,
        binary_threshold=binary_threshold,
    )

    # Construct output path
    if output_path is None:
        input_path = Path(input_path)
        output_path = input_path.parent / f"{input_path.stem}-target{input_path.suffix}"

    # Save
    cv2.imwrite(str(output_path), (y * 255).astype(np.uint8))

    return str(output_path)


def batch_generate_targets(
        input_dir,
        output_dir=None,
        file_pattern="*.png",
        patch_size=64,
        num_theta_bins=60,
        mid_low_ratio=0.05,
        mid_high_ratio=0.9,
        binary_threshold=None,
        keep_original_names=True,
        verbose=True,
):
    """
    Batch-generate target images
    Args:
        input_dir: Input image directory
        output_dir: Output directory (None means create a "targets" folder under input directory)
        file_pattern: File matching pattern (e.g., "*.png", "*.jpg")
        keep_original_names: True = keep original filenames, False = add "-target" suffix
        verbose: Whether to show progress
        Other parameters: See generate_target_y_adaptive

    Returns:
        results: Dictionary containing {original filename: target path}
    """

    input_dir = Path(input_dir)

    # Set output directory
    if output_dir is None:
        output_dir = input_dir / "targets"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect all matching images
    image_files = sorted(input_dir.glob(file_pattern))

    if len(image_files) == 0:
        print(f"⚠️ No {file_pattern} files found in {input_dir}")
        return {}

    if verbose:
        print("=" * 70)
        print(f"🎨 Batch generating target images")
        print("=" * 70)
        print(f"Input directory: {input_dir}")
        print(f"Output directory: {output_dir}")
        print(f"Images found: {len(image_files)}")
        print(f"Parameters: patch_size={patch_size}, num_theta_bins={num_theta_bins}")
        print("=" * 70)

    results = {}
    failed = []

    # Batch processing
    iterator = tqdm(image_files, desc="Generating Targets") if verbose else image_files

    for img_path in iterator:
        try:
            # Read image
            img_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img_gray is None:
                failed.append((str(img_path), "Failed to read"))
                continue

            img_gray = img_gray.astype(np.float32) / 255.0

            # Generate target
            y = generate_target_y_adaptive(
                img_gray,
                patch_size=patch_size,
                num_theta_bins=num_theta_bins,
                mid_low_ratio=mid_low_ratio,
                mid_high_ratio=mid_high_ratio,
                binary_threshold=binary_threshold,
            )

            # Construct output filename
            if keep_original_names:
                # Keep original filename (for later MIST auto-matching)
                output_filename = img_path.name
            else:
                # Add -target suffix
                output_filename = f"{img_path.stem}-target{img_path.suffix}"

            output_path = output_dir / output_filename

            # Save
            cv2.imwrite(str(output_path), (y * 255).astype(np.uint8))

            results[img_path.name] = str(output_path)

        except Exception as e:
            failed.append((str(img_path), str(e)))

    # Summarize results
    if verbose:
        print("\n" + "=" * 70)
        print(f"✅ Batch processing completed")
        print(f"   Success: {len(results)}/{len(image_files)}")
        if failed:
            print(f"   Failed: {len(failed)}")
            for path, error in failed:
                print(f"      - {Path(path).name}: {error}")
        print(f"   Output directory: {output_dir}")
        print("=" * 70)

    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch-generate adaptive target images"
    )
    parser.add_argument("--input_dir", "-i", required=True,
                        help="Input image directory")
    parser.add_argument("--output_dir", "-o", default=None,
                        help="Output directory (default: input_dir/targets)")
    parser.add_argument("--pattern", default="*.png",
                        help="File matching pattern (default: *.png)")
    parser.add_argument("--patch_size", type=int, default=64,
                        help="Patch size (default: 64)")
    parser.add_argument("--num_theta_bins", type=int, default=60,
                        help="Number of angular bins (default: 60)")
    parser.add_argument("--mid_low_ratio", type=float, default=0.05,
                        help="Lower bound ratio of mid-frequency range (default: 0.05)")
    parser.add_argument("--mid_high_ratio", type=float, default=0.9,
                        help="Upper bound ratio of mid-frequency range (default: 0.9)")
    parser.add_argument("--binary_threshold", type=float, default=None,
                        help="Binarization threshold (default: None, no binarization)")
    parser.add_argument("--add_suffix", action="store_true",
                        help="Add -target suffix to output filenames")
    parser.add_argument("--quiet", "-q", action="store_true",
                        help="Quiet mode, do not display progress")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = batch_generate_targets(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        file_pattern=args.pattern,
        patch_size=args.patch_size,
        num_theta_bins=args.num_theta_bins,
        mid_low_ratio=args.mid_low_ratio,
        mid_high_ratio=args.mid_high_ratio,
        binary_threshold=args.binary_threshold,
        keep_original_names=not args.add_suffix,
        verbose=not args.quiet,
    )

    # Save mapping file (for inspection)
    if results and args.output_dir:
        import json

        mapping_file = Path(args.output_dir) / "target_mapping.json"
        with open(mapping_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        if not args.quiet:
            print(f"\n📄 Mapping file saved: {mapping_file}")
