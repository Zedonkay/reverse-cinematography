"""Run in the upstream Python environment. Paths are isolated by the caller."""

from pathlib import Path
import runpy
import sys


def main():
    import torch

    with torch.inference_mode():
        preprocess(sys.argv[1])
        runpy.run_path(sys.argv[1] + "/2_intrinsic_decomp.py", run_name="__main__")
        indoor()


def preprocess(repo):
    import cv2
    import numpy as np
    from utils.general import read_image, write_image

    upstream = runpy.run_path(repo + "/1_preprocess.py")
    get_model = upstream["get_segment_model"]
    get_model.__globals__["ckpt_dir"] = Path("model_files")
    model, transform = get_model()
    output = Path("images/pre_processed")
    output.mkdir()
    for path in sorted(Path("images/face").glob("*.png")):
        face, _ = upstream["detect_and_crop"](read_image(path), crop_size=512)
        if face is None:
            continue
        mask = upstream["segment_image"](face, model, transform, include_eye=False, include_mouth=False)
        # SPLiT's released fill, face erosion and exclusion of dilated eye holes.
        original = (mask.squeeze(-1) * 255).astype(np.uint8)
        interior = original.copy()
        cv2.floodFill(interior, mask=None, seedPoint=(0, 0), newVal=(255,))
        holes = 255 - interior
        face_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        eye_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
        filled = cv2.erode(original + holes, face_kernel)
        mask = cv2.subtract(filled, cv2.dilate(holes, eye_kernel))
        if not np.any(mask):
            continue
        write_image(output / path.name, face)
        write_image(output / (path.stem + "_mask.png"), mask[..., None] / 255.)



def indoor():
    import numpy as np
    import torch
    from torchvision.transforms.functional import to_tensor

    from models.lighting_networks import LightingEstimator
    from utils.general import read_image, read_mask, tensor2ndarray
    from utils.geotransform import generate_sphere_mask_and_normal

    model = LightingEstimator(ckpt_path=Path("model_files/lighting_estim_indoor.pth"), device="cuda:0")
    model.eval().requires_grad_(False)
    _, normals = generate_sphere_mask_and_normal(out_hw=64)
    normal = to_tensor(normals).float().cuda().unsqueeze(0)
    preprocessed = Path("images/pre_processed")
    intrinsic = Path("images/intrinsic")
    output = Path("lighting")
    output.mkdir()
    for path in sorted(preprocessed.glob("*.png")):
        name = path.stem
        if name.endswith(("_mask", "_masked")):
            continue
        data = {"normal": normal}
        for key, suffix, reader in (("specular", "_distS.hdr", read_image),
                                    ("shading", "_distD.hdr", read_image),
                                    ("mask", "_distM.png", read_mask)):
            data[key] = to_tensor(reader(intrinsic / (name + suffix))).float().cuda().unsqueeze(0)
        _, _, prediction = model(data)
        np.save(output / (name + ".npy"), tensor2ndarray(prediction[0]), allow_pickle=False)


if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])
    main()
