"""
Real-Time Object Detection using DETR (Hugging Face) + OpenCV
================================================================
Detects objects from your webcam feed in real-time:
mouse, watch, cup, phone, bottle, person, and 90+ more objects (COCO classes)

Author: Your Name
Model : facebook/detr-resnet-50 (Hugging Face)
"""

import cv2
import torch
import numpy as np
from PIL import Image
from transformers import DetrImageProcessor, DetrForObjectDetection

# ── Configuration ────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.7   # Only show detections above 70% confidence
CAMERA_INDEX = 0              # 0 = default webcam. Change to 1 if you have multiple cameras
FRAME_SKIP = 2                 # Process every Nth frame (higher = faster but less smooth)

# ── Load DETR Model from Hugging Face ───────────────────────
print("⏳ Loading DETR model from Hugging Face... (first run downloads ~160MB)")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️  Using device: {device}")

processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50").to(device)
model.eval()

print("✅ Model loaded successfully!")

# ── Generate a unique color for each class (for nice bounding boxes) ─
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(model.config.id2label), 3), dtype=np.uint8)


def detect_objects(frame):
    """Run DETR detection on a single frame and return annotated frame."""

    # Convert BGR (OpenCV) -> RGB (PIL/Model expects RGB)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)

    # Preprocess and run inference
    inputs = processor(images=pil_image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    # Post-process: convert raw outputs to bounding boxes
    target_sizes = torch.tensor([pil_image.size[::-1]]).to(device)
    results = processor.post_process_object_detection(
        outputs, target_sizes=target_sizes, threshold=CONFIDENCE_THRESHOLD
    )[0]

    # Draw boxes on the frame
    for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
        box = [int(coord) for coord in box.tolist()]
        x1, y1, x2, y2 = box

        label_name = model.config.id2label[label_id.item()]
        confidence = score.item()

        color = COLORS[label_id.item()].tolist()

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background
        text = f"{label_name} {confidence:.0%}"
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w + 6, y1), color, -1)

        # Label text
        cv2.putText(
            frame, text, (x1 + 3, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )

    return frame, len(results["scores"])


def main():
    print("\n🎥 Starting webcam... Press 'q' to quit")
    print("=" * 50)

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("❌ Could not open webcam!")
        print("👉 Try changing CAMERA_INDEX to 1 in the script")
        print("👉 On Kali Linux, check: ls /dev/video*")
        return

    # Set resolution (lower = faster)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_count = 0
    last_annotated_frame = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break

        frame_count += 1

        # Process every Nth frame for better speed
        if frame_count % FRAME_SKIP == 0:
            last_annotated_frame, num_objects = detect_objects(frame.copy())
            cv2.setWindowTitle("Object Detection - DETR", f"Object Detection | {num_objects} objects detected | Press 'q' to quit")
        else:
            last_annotated_frame = frame

        # Show result
        if last_annotated_frame is not None:
            cv2.imshow("Object Detection - DETR", last_annotated_frame)

        # Quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ Webcam closed. Goodbye!")


if __name__ == "__main__":
    main()
