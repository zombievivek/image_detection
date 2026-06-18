"""
Object Detection on a Single Image using DETR (Hugging Face)
================================================================
Use this if you don't want live webcam — just pass an image path
and get a detected/annotated output image.

Usage:
    python detect_image.py path/to/your/image.jpg
"""

import sys
import cv2
import torch
import numpy as np
from PIL import Image
from transformers import DetrImageProcessor, DetrForObjectDetection

CONFIDENCE_THRESHOLD = 0.7


def load_model():
    print("⏳ Loading DETR model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50").to(device)
    model.eval()
    print(f"✅ Model loaded on {device}")
    return processor, model, device


def detect_and_save(image_path, processor, model, device, output_path="output_detected.jpg"):
    pil_image = Image.open(image_path).convert("RGB")

    inputs = processor(images=pil_image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([pil_image.size[::-1]]).to(device)
    results = processor.post_process_object_detection(
        outputs, target_sizes=target_sizes, threshold=CONFIDENCE_THRESHOLD
    )[0]

    # Convert PIL to OpenCV format for drawing
    cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(len(model.config.id2label), 3), dtype=np.uint8)

    print(f"\n🔍 Detected {len(results['scores'])} object(s):")
    print("-" * 40)

    for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
        box = [int(c) for c in box.tolist()]
        x1, y1, x2, y2 = box
        label_name = model.config.id2label[label_id.item()]
        confidence = score.item()

        print(f"  • {label_name:20s} confidence: {confidence:.1%}")

        color = colors[label_id.item()].tolist()
        cv2.rectangle(cv_image, (x1, y1), (x2, y2), color, 2)

        text = f"{label_name} {confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(cv_image, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
        cv2.putText(cv_image, text, (x1 + 3, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    print("-" * 40)
    cv2.imwrite(output_path, cv_image)
    print(f"\n✅ Saved annotated image to: {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("⚠️  Usage: python detect_image.py path/to/image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    processor, model, device = load_model()
    detect_and_save(image_path, processor, model, device)
