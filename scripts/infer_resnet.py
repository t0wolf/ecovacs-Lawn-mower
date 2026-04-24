#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import torch
from PIL import Image
from torchvision import models, transforms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ResNet prescreen inference.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Image path or directory.")
    parser.add_argument("--top-k", type=int, default=10, help="Used when input is a directory.")
    return parser.parse_args()


def build_model(model_name: str, num_classes: int) -> torch.nn.Module:
    if model_name == "resnet18":
        model = models.resnet18(weights=None)
    elif model_name == "resnet34":
        model = models.resnet34(weights=None)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model


def build_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def score_image(model, image_path: Path, transform, class_names: List[str], device: torch.device) -> dict:
    image = Image.open(image_path).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].cpu()
    scores = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
    pred_idx = int(probs.argmax().item())
    return {"path": str(image_path), "pred": class_names[pred_idx], "scores": scores}


def iter_images(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sorted([p for p in input_path.rglob("*") if p.suffix.lower() in exts])


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    class_names = ckpt["class_names"]
    image_size = ckpt.get("image_size", 224)
    model = build_model(ckpt["model_name"], len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    transform = build_transform(image_size)

    results = [score_image(model, p, transform, class_names, device) for p in iter_images(args.input)]

    if args.input.is_dir():
        results.sort(key=lambda x: x["scores"].get("suspicious", 0.0), reverse=True)
        results = results[: args.top_k]

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
