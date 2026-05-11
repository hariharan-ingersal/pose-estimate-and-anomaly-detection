import json
import os
import sys
from typing import Dict, List, Tuple

import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GOLDEN_IMAGE_PATH = os.path.join(BASE_DIR, "assets", "golden.jpg")
OUTPUT_JSON_PATH = os.path.join(BASE_DIR, "assets", "golden_slots.json")
WINDOW_NAME = "Slot Capture"

SLOT_ORDER = [
    "F1",
    "F2",
    "F3",
    "F4",
    "F5",
    "F6",
    "R1",
    "R2",
    "R3",
    "R4",
    "R5",
    "R6",
]


def build_slot_payload(
    image_size: Tuple[int, int], slot_boxes: Dict[str, Tuple[int, int, int, int]]
) -> Dict:
    width, height = image_size
    fuse_slots: List[Dict] = []
    relay_slots: List[Dict] = []

    for slot_id in SLOT_ORDER:
        if slot_id not in slot_boxes:
            raise ValueError(f"Missing bounding box for {slot_id}")

        bbox = [int(value) for value in slot_boxes[slot_id]]
        slot_entry = {"id": slot_id, "bbox": bbox}

        if slot_id.startswith("F"):
            fuse_slots.append(slot_entry)
        else:
            relay_slots.append(slot_entry)

    return {
        "golden_image_size": [int(width), int(height)],
        "fuse_slots": fuse_slots,
        "relay_slots": relay_slots,
    }


def draw_completed_slots(
    image, slot_boxes: Dict[str, Tuple[int, int, int, int]], current_slot: str
):
    preview = image.copy()

    for slot_id, (x, y, w, h) in slot_boxes.items():
        color = (0, 200, 0) if slot_id.startswith("F") else (255, 180, 0)
        cv2.rectangle(preview, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            preview,
            slot_id,
            (x + 3, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    return preview


def prompt_retry(slot_id: str) -> str:
    while True:
        choice = (
            input(f"No ROI captured for {slot_id}. Type 'r' to retry or 'q' to quit: ")
            .strip()
            .lower()
        )
        if choice in {"r", "q"}:
            return choice
        print("Invalid choice. Use 'r' or 'q'.")


def select_slot_boxes(image) -> Dict[str, Tuple[int, int, int, int]]:
    slot_boxes: Dict[str, Tuple[int, int, int, int]] = {}

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    for slot_id in SLOT_ORDER:
        while True:
            print(
                f"Draw ROI for {slot_id}. Press ENTER or SPACE in the OpenCV window to confirm."
            )
            preview = draw_completed_slots(image, slot_boxes, slot_id)
            roi = cv2.selectROI(
                WINDOW_NAME,
                preview,
                showCrosshair=True,
                fromCenter=False,
            )
            x, y, w, h = [int(value) for value in roi]

            if w > 0 and h > 0:
                slot_boxes[slot_id] = (x, y, w, h)
                print(f"{slot_id}: captured bbox [{x}, {y}, {w}, {h}]")
                break

            action = prompt_retry(slot_id)
            if action == "q":
                raise KeyboardInterrupt(f"Capture aborted while annotating {slot_id}")

    cv2.destroyAllWindows()
    return slot_boxes


def save_slot_payload(payload: Dict, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def main() -> int:
    image = cv2.imread(GOLDEN_IMAGE_PATH)
    if image is None:
        print(f"ERROR: Cannot read golden image: {GOLDEN_IMAGE_PATH}", file=sys.stderr)
        return 1

    height, width = image.shape[:2]

    print(f"Loaded golden image: {GOLDEN_IMAGE_PATH}")
    print("Annotate slots in this exact order:")
    print(", ".join(SLOT_ORDER))
    print("For each slot, drag a rectangle and press ENTER or SPACE to confirm.")

    try:
        slot_boxes = select_slot_boxes(image)
    except KeyboardInterrupt as exc:
        cv2.destroyAllWindows()
        print(str(exc))
        return 1

    payload = build_slot_payload((width, height), slot_boxes)
    save_slot_payload(payload, OUTPUT_JSON_PATH)

    print(f"Saved slot data to: {OUTPUT_JSON_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
