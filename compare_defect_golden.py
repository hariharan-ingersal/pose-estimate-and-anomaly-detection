import argparse
import itertools
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


DEFAULT_SLOTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "captures", "golden_slots.json"
)

# Alignment and local refinement
ECC_ITERATIONS = 200
ECC_EPSILON = 1e-5
LOCAL_SEARCH_RADIUS = 5

# Slot change thresholds
RELAY_NCC_THRESHOLD = 0.76
RELAY_EDGE_DIFF_THRESHOLD = 0.17
RELAY_DEPTH_DELTA_MM = 10.0
RELAY_VALID_FRACTION_DROP = 0.15

FUSE_DEPTH_DELTA_MM = 8.0
FUSE_VALID_FRACTION_DROP = 0.12
FUSE_COLOR_FRACTION_MIN = 0.35
FUSE_COLOR_FRACTION_RELAXED = 0.25
FUSE_CLEAR_FRACTION_MIN = 0.12
FUSE_CLEAR_SAT_MAX = 85
FUSE_CLEAR_SAT_FRACTION_MAX = 0.75
FUSE_CLEAR_DOMINANCE_MAX = 0.35
FUSE_BODY_VALUE_MIN = 80

EXPECTED_FUSE_CLASSES = {
    "F1": "green",
    "F2": "clear",
    "F3": "yellow",
    "F4": "blue",
    "F5": "red",
    "F6": "orange",
}

FUSE_CLASS_HUE_CENTERS = {
    "green": 65,
    "yellow": 22,
    "blue": 108,
    "red": 0,
    "orange": 10,
}
FUSE_REASSIGN_PENALTY = 2.0
FUSE_ASSIGNMENT_GAIN_MIN = 0.75


def load_capture(image_path: str) -> Tuple[np.ndarray, Optional[np.ndarray], Dict]:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    base = os.path.splitext(image_path)[0]

    depth = None
    depth_path = base + "_depth.npy"
    if os.path.exists(depth_path):
        depth = np.load(depth_path).astype(np.float32)

    meta = {}
    meta_path = base + "_meta.json"
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)

    return img, depth, meta


def load_slots(slots_path: str) -> Dict:
    with open(slots_path, encoding="utf-8") as f:
        return json.load(f)


def resize_to_golden(
    defective_img: np.ndarray,
    defective_depth: Optional[np.ndarray],
    golden_shape: Tuple[int, int, int],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    gh, gw = golden_shape[:2]
    resized_img = cv2.resize(defective_img, (gw, gh), interpolation=cv2.INTER_CUBIC)
    resized_depth = None
    if defective_depth is not None:
        resized_depth = cv2.resize(
            defective_depth, (gw, gh), interpolation=cv2.INTER_NEAREST
        )
    return resized_img, resized_depth


def generate_rotation_candidates(
    defective_img: np.ndarray, defective_depth: Optional[np.ndarray]
) -> List[Tuple[str, np.ndarray, Optional[np.ndarray]]]:
    candidates = [("rot0", defective_img, defective_depth)]

    rotations = [
        ("rot90", cv2.ROTATE_90_CLOCKWISE),
        ("rot180", cv2.ROTATE_180),
        ("rot270", cv2.ROTATE_90_COUNTERCLOCKWISE),
    ]
    for label, rotate_flag in rotations:
        rotated_img = cv2.rotate(defective_img, rotate_flag)
        rotated_depth = (
            cv2.rotate(defective_depth, rotate_flag)
            if defective_depth is not None
            else None
        )
        candidates.append((label, rotated_img, rotated_depth))

    return candidates


def preprocess_gray(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def edge_map(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.Canny(blurred, 60, 140)


def register_to_golden(
    golden_img: np.ndarray,
    defective_img: np.ndarray,
    golden_gray: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    if golden_gray is None:
        golden_gray = preprocess_gray(golden_img).astype(np.float32) / 255.0
    defective_gray = preprocess_gray(defective_img).astype(np.float32) / 255.0

    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        ECC_ITERATIONS,
        ECC_EPSILON,
    )

    try:
        ecc_score, warp_matrix = cv2.findTransformECC(
            golden_gray,
            defective_gray,
            warp_matrix,
            cv2.MOTION_AFFINE,
            criteria,
            None,
            5,
        )
    except cv2.error:
        ecc_score = float("nan")
        warp_matrix = np.eye(2, 3, dtype=np.float32)

    return warp_matrix, float(ecc_score)


def register_with_features(
    golden_img: np.ndarray, defective_img: np.ndarray
) -> Tuple[np.ndarray, float]:
    golden_gray = preprocess_gray(golden_img)
    defective_gray = preprocess_gray(defective_img)

    orb = cv2.ORB_create(1000)
    keypoints_g, descriptors_g = orb.detectAndCompute(golden_gray, None)
    keypoints_d, descriptors_d = orb.detectAndCompute(defective_gray, None)

    if descriptors_g is None or descriptors_d is None:
        return np.eye(2, 3, dtype=np.float32), float("nan")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = matcher.knnMatch(descriptors_d, descriptors_g, k=2)

    good_matches = []
    for pair in matches:
        if len(pair) != 2:
            continue
        first, second = pair
        if first.distance < 0.75 * second.distance:
            good_matches.append(first)

    if len(good_matches) < 6:
        return np.eye(2, 3, dtype=np.float32), float("nan")

    src_pts = np.float32([keypoints_d[m.queryIdx].pt for m in good_matches]).reshape(
        -1, 1, 2
    )
    dst_pts = np.float32([keypoints_g[m.trainIdx].pt for m in good_matches]).reshape(
        -1, 1, 2
    )

    warp_matrix, inliers = cv2.estimateAffine2D(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=2000,
        confidence=0.99,
    )
    if warp_matrix is None:
        return np.eye(2, 3, dtype=np.float32), float("nan")

    inlier_ratio = (
        float(inliers.sum() / max(1, len(inliers)))
        if inliers is not None
        else float("nan")
    )
    return warp_matrix.astype(np.float32), inlier_ratio


def warp_with_affine(
    img: np.ndarray,
    warp_matrix: np.ndarray,
    size: Tuple[int, int],
    interpolation: int,
) -> np.ndarray:
    return cv2.warpAffine(
        img,
        warp_matrix,
        size,
        flags=interpolation | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def choose_best_aligned_candidate(
    golden_img: np.ndarray,
    defective_img: np.ndarray,
    defective_depth: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict]:
    best = None
    size = (golden_img.shape[1], golden_img.shape[0])
    golden_gray = preprocess_gray(golden_img).astype(np.float32) / 255.0

    for rotation_label, candidate_img, candidate_depth in generate_rotation_candidates(
        defective_img, defective_depth
    ):
        resized_img, resized_depth = resize_to_golden(
            candidate_img, candidate_depth, golden_img.shape
        )
        warp_matrix, ecc_score = register_to_golden(
            golden_img, resized_img, golden_gray=golden_gray
        )
        aligned_img = warp_with_affine(
            resized_img, warp_matrix, size, interpolation=cv2.INTER_CUBIC
        )
        aligned_depth = None
        if resized_depth is not None:
            aligned_depth = warp_with_affine(
                resized_depth, warp_matrix, size, interpolation=cv2.INTER_NEAREST
            )

        score = ecc_score if not np.isnan(ecc_score) else -1.0
        if best is None or score > best["score"]:
            best = {
                "score": score,
                "rotation_label": rotation_label,
                "aligned_img": aligned_img,
                "aligned_depth": aligned_depth,
                "warp_matrix": warp_matrix,
            }

    return (
        best["aligned_img"],
        best["aligned_depth"],
        {
            "ecc_score": best["score"],
            "rotation_label": best["rotation_label"],
            "warp_matrix": best["warp_matrix"],
        },
    )


def pad_image(img: np.ndarray, radius: int) -> np.ndarray:
    return cv2.copyMakeBorder(
        img,
        radius,
        radius,
        radius,
        radius,
        cv2.BORDER_REPLICATE,
    )


def clamp_slot_bbox(slot: Dict, shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    x, y, w, h = slot["bbox"]
    height, width = shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width, x + w)
    y2 = min(height, y + h)
    return x1, y1, max(0, x2 - x1), max(0, y2 - y1)


def find_local_offset(
    golden_gray: np.ndarray,
    defective_gray: np.ndarray,
    slot: Dict,
    search_radius: int,
) -> Tuple[int, int, float]:
    x, y, w, h = clamp_slot_bbox(slot, golden_gray.shape)
    if w == 0 or h == 0:
        return 0, 0, -1.0

    golden_patch = golden_gray[y : y + h, x : x + w]
    padded_defect = pad_image(defective_gray, search_radius)

    x_pad = x + search_radius
    y_pad = y + search_radius
    search_window = padded_defect[
        y_pad - search_radius : y_pad + h + search_radius,
        x_pad - search_radius : x_pad + w + search_radius,
    ]

    result = cv2.matchTemplate(search_window, golden_patch, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    dx = int(max_loc[0] - search_radius)
    dy = int(max_loc[1] - search_radius)
    return dx, dy, float(max_val)


def extract_shifted_patch(
    img: np.ndarray,
    slot: Dict,
    dx: int,
    dy: int,
    search_radius: int,
) -> np.ndarray:
    x, y, w, h = clamp_slot_bbox(slot, img.shape)
    padded = pad_image(img, search_radius)
    x_pad = x + search_radius + dx
    y_pad = y + search_radius + dy
    return padded[y_pad : y_pad + h, x_pad : x_pad + w]


def extract_shifted_patch_from_padded(
    padded_img: np.ndarray,
    slot: Dict,
    dx: int,
    dy: int,
    search_radius: int,
    original_shape: Tuple[int, ...],
) -> np.ndarray:
    x, y, w, h = clamp_slot_bbox(slot, original_shape)
    x_pad = x + search_radius + dx
    y_pad = y + search_radius + dy
    return padded_img[y_pad : y_pad + h, x_pad : x_pad + w]


def inset_patch(
    patch: np.ndarray,
    x_ratio: float,
    y_ratio: float,
    min_x: int,
    min_y: int,
) -> np.ndarray:
    if patch.size == 0:
        return patch

    height, width = patch.shape[:2]
    margin_x = min(max(min_x, int(width * x_ratio)), max(0, (width // 2) - 1))
    margin_y = min(max(min_y, int(height * y_ratio)), max(0, (height // 2) - 1))

    x1 = margin_x
    y1 = margin_y
    x2 = max(x1 + 1, width - margin_x)
    y2 = max(y1 + 1, height - margin_y)
    return patch[y1:y2, x1:x2]


def get_inner_patch(slot_id: str, patch: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if patch is None:
        return None
    if slot_id.startswith("F"):
        return inset_patch(patch, x_ratio=0.28, y_ratio=0.20, min_x=10, min_y=3)
    return inset_patch(patch, x_ratio=0.10, y_ratio=0.12, min_x=8, min_y=8)


def compute_ncc(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return -1.0
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("NCC expects single-channel images.")
    result = cv2.matchTemplate(
        b.astype(np.float32), a.astype(np.float32), cv2.TM_CCOEFF_NORMED
    )
    return float(result[0, 0])


def compute_edge_diff_ratio(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 1.0
    diff = cv2.absdiff(a, b)
    return float(diff.sum() / (255.0 * diff.size))


def compute_fuse_features(patch: np.ndarray) -> Dict:
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    area = max(1, patch.shape[0] * patch.shape[1])
    color_mask = (s >= 55) & (v >= FUSE_BODY_VALUE_MIN)
    clear_mask = (s < 45) & (v >= 105)

    median_hue = int(np.median(h[color_mask])) if np.any(color_mask) else None
    median_sat = int(np.median(s))
    median_val = int(np.median(v))

    return {
        "color_fraction": float(color_mask.sum() / area),
        "clear_fraction": float(clear_mask.sum() / area),
        "median_hue": median_hue,
        "median_saturation": median_sat,
        "median_value": median_val,
    }


def classify_fuse_patch(features: Dict) -> str:
    color_fraction = features["color_fraction"]
    clear_fraction = features["clear_fraction"]
    median_hue = features["median_hue"]
    median_sat = features["median_saturation"]

    if (
        median_hue is not None
        and color_fraction >= FUSE_COLOR_FRACTION_RELAXED
        and clear_fraction < FUSE_CLEAR_DOMINANCE_MAX
        and median_sat >= 45
    ):
        if 45 <= median_hue <= 95:
            return "green"
        if 90 <= median_hue <= 130:
            return "blue"
        if 15 <= median_hue <= 35:
            return "yellow"
        if 6 <= median_hue <= 14:
            return "orange"
        if median_hue <= 5 or median_hue >= 170:
            return "red"

    if median_hue is None or color_fraction < FUSE_COLOR_FRACTION_MIN:
        if clear_fraction >= FUSE_CLEAR_FRACTION_MIN:
            return "clear"
        if (
            median_sat <= FUSE_CLEAR_SAT_MAX
            and color_fraction <= FUSE_CLEAR_SAT_FRACTION_MAX
        ):
            return "clear"
        return "unknown"
    if 45 <= median_hue <= 95:
        return "green"
    if 90 <= median_hue <= 130:
        return "blue"
    if 15 <= median_hue <= 35:
        return "yellow"
    if 6 <= median_hue <= 14:
        return "orange"
    if median_hue <= 5 or median_hue >= 170:
        return "red"
    if clear_fraction >= FUSE_CLEAR_FRACTION_MIN:
        return "clear"
    if (
        median_sat <= FUSE_CLEAR_SAT_MAX
        and color_fraction <= FUSE_CLEAR_SAT_FRACTION_MAX
    ):
        return "clear"
    return "unknown"


def hue_distance(first: Optional[int], second: Optional[int]) -> Optional[int]:
    if first is None or second is None:
        return None
    diff = abs(first - second)
    return min(diff, 180 - diff)


def matches_expected_fuse_class(expected_class: str, features: Dict) -> bool:
    color_fraction = features["color_fraction"]
    clear_fraction = features["clear_fraction"]
    median_hue = features["median_hue"]
    median_sat = features["median_saturation"]

    if expected_class == "clear":
        return clear_fraction >= FUSE_CLEAR_FRACTION_MIN or (
            median_sat <= FUSE_CLEAR_SAT_MAX
            and color_fraction <= FUSE_CLEAR_SAT_FRACTION_MAX
        )

    if median_hue is None or color_fraction < 0.30:
        return False
    if expected_class == "green":
        return 45 <= median_hue <= 95
    if expected_class == "blue":
        return 90 <= median_hue <= 130
    if expected_class == "yellow":
        return 15 <= median_hue <= 35
    if expected_class == "orange":
        return 6 <= median_hue <= 14
    if expected_class == "red":
        return median_hue <= 5 or median_hue >= 170
    return False


def fuse_features_close_to_golden(
    golden_features: Dict,
    defect_features: Dict,
    golden_class: str,
    defect_class: str,
) -> bool:
    hue_diff = hue_distance(
        golden_features["median_hue"], defect_features["median_hue"]
    )
    sat_diff = abs(
        defect_features["median_saturation"] - golden_features["median_saturation"]
    )
    color_fraction_diff = abs(
        defect_features["color_fraction"] - golden_features["color_fraction"]
    )
    clear_fraction_diff = abs(
        defect_features["clear_fraction"] - golden_features["clear_fraction"]
    )

    if golden_class in {"green", "yellow", "blue", "red", "orange"}:
        return (
            golden_class == defect_class
            and hue_diff is not None
            and hue_diff <= 6
            and sat_diff <= 60
            and color_fraction_diff <= 0.20
        )

    return (
        golden_class == defect_class and sat_diff <= 40 and clear_fraction_diff <= 0.22
    )


def compute_depth_metrics(
    golden_patch: Optional[np.ndarray], defective_patch: Optional[np.ndarray]
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if golden_patch is None or defective_patch is None:
        return None, None, None

    golden_valid = golden_patch > 0
    defect_valid = defective_patch > 0
    slot_area = max(1, golden_patch.size)

    golden_fraction = float(golden_valid.sum() / slot_area)
    defect_fraction = float(defect_valid.sum() / slot_area)

    overlap = golden_valid & defect_valid
    if overlap.sum() < 10:
        return None, golden_fraction, defect_fraction

    median_delta = float(
        np.median(defective_patch[overlap]) - np.median(golden_patch[overlap])
    )
    return median_delta, golden_fraction, defect_fraction


def analyze_fuse_slot(
    slot_id: str,
    golden_bgr_patch: np.ndarray,
    defect_bgr_patch: np.ndarray,
    golden_depth_patch: Optional[np.ndarray],
    defect_depth_patch: Optional[np.ndarray],
) -> Dict:
    golden_features = compute_fuse_features(golden_bgr_patch)
    defect_features = compute_fuse_features(defect_bgr_patch)
    golden_class = classify_fuse_patch(golden_features)
    defect_class = classify_fuse_patch(defect_features)
    depth_delta, golden_valid_fraction, defect_valid_fraction = compute_depth_metrics(
        golden_depth_patch, defect_depth_patch
    )

    reasons: List[str] = []
    presence_changed = False

    if depth_delta is not None:
        if abs(depth_delta) >= FUSE_DEPTH_DELTA_MM:
            presence_changed = True
            reasons.append(f"depth_delta={depth_delta:.2f}mm")

    if golden_valid_fraction is not None and defect_valid_fraction is not None:
        drop = golden_valid_fraction - defect_valid_fraction
        visible_fraction = max(
            float(defect_features["color_fraction"]),
            float(defect_features["clear_fraction"]),
        )
        if drop >= FUSE_VALID_FRACTION_DROP and visible_fraction < 0.35:
            presence_changed = True
            reasons.append(f"valid_drop={drop:.2f}")

    if not reasons:
        reasons.append("matched")

    return {
        "changed": presence_changed,
        "presence_changed": presence_changed,
        "expected_color_class": EXPECTED_FUSE_CLASSES[slot_id],
        "golden_color_class": golden_class,
        "detected_color_class": defect_class,
        "golden_color_fraction": round(golden_features["color_fraction"], 4),
        "defect_color_fraction": round(defect_features["color_fraction"], 4),
        "golden_clear_fraction": round(golden_features["clear_fraction"], 4),
        "defect_clear_fraction": round(defect_features["clear_fraction"], 4),
        "golden_median_hue": golden_features["median_hue"],
        "defect_median_hue": defect_features["median_hue"],
        "golden_median_saturation": golden_features["median_saturation"],
        "defect_median_saturation": defect_features["median_saturation"],
        "depth_delta_mm": (
            round(float(depth_delta), 4) if depth_delta is not None else None
        ),
        "golden_valid_fraction": (
            round(float(golden_valid_fraction), 4)
            if golden_valid_fraction is not None
            else None
        ),
        "defect_valid_fraction": (
            round(float(defect_valid_fraction), 4)
            if defect_valid_fraction is not None
            else None
        ),
        "golden_features": golden_features,
        "defect_features": defect_features,
        "reasons": reasons,
    }


def score_fuse_expected_class(expected_class: str, features: Dict) -> float:
    color_fraction = float(features["color_fraction"])
    clear_fraction = float(features["clear_fraction"])
    median_sat = float(features["median_saturation"])
    median_hue = features["median_hue"]

    if expected_class == "clear":
        cost = 0.0
        cost += max(0.0, color_fraction - 0.55) * 8.0
        cost += max(0.0, median_sat - 80.0) / 18.0
        if median_hue is not None:
            hue_penalty = min(
                (
                    90
                    if hue_distance(median_hue, center) is None
                    else hue_distance(median_hue, center)
                )
                for center in FUSE_CLASS_HUE_CENTERS.values()
            )
            cost += max(0.0, 12.0 - hue_penalty) / 4.0
        cost -= min(clear_fraction, 0.35) * 2.0
        return max(0.0, cost)

    if median_hue is None:
        return 12.0

    hue_diff = hue_distance(median_hue, FUSE_CLASS_HUE_CENTERS[expected_class])
    hue_cost = (90.0 if hue_diff is None else float(hue_diff)) / 4.0
    color_penalty = max(0.0, 0.65 - color_fraction) * 8.0
    clear_penalty = clear_fraction * 3.5
    sat_penalty = max(0.0, 65.0 - median_sat) / 20.0
    return hue_cost + color_penalty + clear_penalty + sat_penalty


def score_fuse_golden_signature(
    golden_features: Dict,
    golden_class: str,
    defect_features: Dict,
) -> float:
    if golden_class == "clear":
        sat_diff = abs(
            float(defect_features["median_saturation"])
            - float(golden_features["median_saturation"])
        )
        clear_diff = abs(
            float(defect_features["clear_fraction"])
            - float(golden_features["clear_fraction"])
        )
        color_diff = abs(
            float(defect_features["color_fraction"])
            - float(golden_features["color_fraction"])
        )
        return (sat_diff / 25.0) + (clear_diff * 6.0) + (color_diff * 3.0)

    defect_hue = defect_features["median_hue"]
    golden_hue = golden_features["median_hue"]
    if defect_hue is None or golden_hue is None:
        return 12.0

    hue_diff = hue_distance(defect_hue, golden_hue)
    hue_cost = (90.0 if hue_diff is None else float(hue_diff)) / 4.0
    sat_diff = abs(
        float(defect_features["median_saturation"])
        - float(golden_features["median_saturation"])
    )
    color_diff = abs(
        float(defect_features["color_fraction"])
        - float(golden_features["color_fraction"])
    )
    clear_diff = abs(
        float(defect_features["clear_fraction"])
        - float(golden_features["clear_fraction"])
    )
    return hue_cost + (sat_diff / 30.0) + (color_diff * 5.0) + (clear_diff * 3.0)


def assign_fuse_slots(fuse_infos: List[Dict]) -> Dict[str, str]:
    active_infos = [info for info in fuse_infos if not info["presence_changed"]]
    if not active_infos:
        return {}

    target_ids = [info["slot_id"] for info in active_infos]
    active_info_by_id = {info["slot_id"]: info for info in active_infos}
    best_assignment: Dict[str, str] = {}
    best_cost = float("inf")

    for target_perm in itertools.permutations(target_ids):
        total_cost = 0.0
        current_assignment: Dict[str, str] = {}
        for info, target_id in zip(active_infos, target_perm):
            target_info = active_info_by_id[target_id]
            slot_cost = compute_fuse_match_cost(info, target_info)
            if target_id != info["slot_id"]:
                slot_cost += FUSE_REASSIGN_PENALTY
            total_cost += slot_cost
            current_assignment[info["slot_id"]] = target_id
            if total_cost >= best_cost:
                break
        if total_cost < best_cost:
            best_cost = total_cost
            best_assignment = current_assignment

    return best_assignment


def compute_fuse_match_cost(observed_info: Dict, target_info: Dict) -> float:
    expected_cost = score_fuse_expected_class(
        target_info["expected_color_class"], observed_info["defect_features"]
    )
    golden_cost = score_fuse_golden_signature(
        target_info["golden_features"],
        target_info["golden_color_class"],
        observed_info["defect_features"],
    )
    return min(expected_cost, golden_cost)


def analyze_relay_slot(
    golden_gray_patch: np.ndarray,
    defect_gray_patch: np.ndarray,
    golden_edge_patch: np.ndarray,
    defect_edge_patch: np.ndarray,
    golden_depth_patch: Optional[np.ndarray],
    defect_depth_patch: Optional[np.ndarray],
) -> Tuple[bool, Dict]:
    depth_delta, golden_valid_fraction, defect_valid_fraction = compute_depth_metrics(
        golden_depth_patch, defect_depth_patch
    )

    changed = False
    reasons: List[str] = []
    depth_triggered = False

    if depth_delta is not None and abs(depth_delta) >= RELAY_DEPTH_DELTA_MM:
        changed = True
        depth_triggered = True
        reasons.append(f"depth_delta={depth_delta:.2f}mm")

    if golden_valid_fraction is not None and defect_valid_fraction is not None:
        drop = golden_valid_fraction - defect_valid_fraction
        if drop >= RELAY_VALID_FRACTION_DROP:
            changed = True
            depth_triggered = True
            reasons.append(f"valid_drop={drop:.2f}")

    gray_ncc = compute_ncc(golden_gray_patch, defect_gray_patch)
    edge_diff = compute_edge_diff_ratio(golden_edge_patch, defect_edge_patch)

    if not depth_triggered and depth_delta is None and golden_valid_fraction is None:
        votes = 0
        if gray_ncc < RELAY_NCC_THRESHOLD:
            votes += 1
            reasons.append(f"ncc={gray_ncc:.3f}")
        if edge_diff > RELAY_EDGE_DIFF_THRESHOLD:
            votes += 1
            reasons.append(f"edge_diff={edge_diff:.3f}")
        if votes >= 2:
            changed = True

    if not reasons:
        reasons.append("matched")

    return changed, {
        "changed": changed,
        "gray_ncc": round(float(gray_ncc), 4),
        "edge_diff": round(float(edge_diff), 4),
        "depth_delta_mm": (
            round(float(depth_delta), 4) if depth_delta is not None else None
        ),
        "golden_valid_fraction": (
            round(float(golden_valid_fraction), 4)
            if golden_valid_fraction is not None
            else None
        ),
        "defect_valid_fraction": (
            round(float(defect_valid_fraction), 4)
            if defect_valid_fraction is not None
            else None
        ),
        "reasons": reasons,
    }


def draw_changed_slots(
    img: np.ndarray, slots: List[Dict], changed_slot_ids: List[str]
) -> np.ndarray:
    report = img.copy()
    for slot in slots:
        if slot["id"] not in changed_slot_ids:
            continue
        x, y, w, h = slot["bbox"]
        cv2.rectangle(report, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(
            report,
            slot["id"],
            (x + 3, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return report


def compare_to_golden(
    golden_path: str,
    defective_path: str,
    slots_path: str = DEFAULT_SLOTS_PATH,
    save_report: bool = False,
) -> Dict:
    golden_img, golden_depth, _ = load_capture(golden_path)
    defective_img, defective_depth, _ = load_capture(defective_path)
    slots = load_slots(slots_path)

    aligned_img, aligned_depth, alignment_info = choose_best_aligned_candidate(
        golden_img, defective_img, defective_depth
    )

    golden_gray = preprocess_gray(golden_img)
    aligned_gray = preprocess_gray(aligned_img)
    golden_edges = edge_map(golden_gray)
    aligned_edges = edge_map(aligned_gray)
    golden_gray_padded = pad_image(golden_gray, LOCAL_SEARCH_RADIUS)
    aligned_gray_padded = pad_image(aligned_gray, LOCAL_SEARCH_RADIUS)
    golden_edges_padded = pad_image(golden_edges, LOCAL_SEARCH_RADIUS)
    aligned_edges_padded = pad_image(aligned_edges, LOCAL_SEARCH_RADIUS)
    golden_img_padded = pad_image(golden_img, LOCAL_SEARCH_RADIUS)
    aligned_img_padded = pad_image(aligned_img, LOCAL_SEARCH_RADIUS)
    golden_depth_padded = (
        pad_image(golden_depth, LOCAL_SEARCH_RADIUS)
        if golden_depth is not None
        else None
    )
    aligned_depth_padded = (
        pad_image(aligned_depth, LOCAL_SEARCH_RADIUS)
        if aligned_depth is not None
        else None
    )

    changed_slots: List[str] = []
    slot_metrics: Dict[str, Dict] = {}
    fuse_infos: List[Dict] = []
    all_slots = slots["fuse_slots"] + slots["relay_slots"]

    for slot in all_slots:
        dx, dy, _ = find_local_offset(
            golden_gray, aligned_gray, slot, LOCAL_SEARCH_RADIUS
        )

        golden_gray_patch = extract_shifted_patch_from_padded(
            golden_gray_padded,
            slot,
            0,
            0,
            LOCAL_SEARCH_RADIUS,
            golden_gray.shape,
        )
        defect_gray_patch = extract_shifted_patch_from_padded(
            aligned_gray_padded,
            slot,
            dx,
            dy,
            LOCAL_SEARCH_RADIUS,
            aligned_gray.shape,
        )
        golden_edge_patch = extract_shifted_patch_from_padded(
            golden_edges_padded,
            slot,
            0,
            0,
            LOCAL_SEARCH_RADIUS,
            golden_edges.shape,
        )
        defect_edge_patch = extract_shifted_patch_from_padded(
            aligned_edges_padded,
            slot,
            dx,
            dy,
            LOCAL_SEARCH_RADIUS,
            aligned_edges.shape,
        )
        golden_bgr_patch = extract_shifted_patch_from_padded(
            golden_img_padded,
            slot,
            0,
            0,
            LOCAL_SEARCH_RADIUS,
            golden_img.shape,
        )
        defect_bgr_patch = extract_shifted_patch_from_padded(
            aligned_img_padded,
            slot,
            dx,
            dy,
            LOCAL_SEARCH_RADIUS,
            aligned_img.shape,
        )
        golden_depth_patch = (
            extract_shifted_patch_from_padded(
                golden_depth_padded,
                slot,
                0,
                0,
                LOCAL_SEARCH_RADIUS,
                golden_depth.shape,
            )
            if golden_depth_padded is not None
            else None
        )
        defect_depth_patch = (
            extract_shifted_patch_from_padded(
                aligned_depth_padded,
                slot,
                dx,
                dy,
                LOCAL_SEARCH_RADIUS,
                aligned_depth.shape,
            )
            if aligned_depth_padded is not None
            else None
        )

        inner_golden_gray = get_inner_patch(slot["id"], golden_gray_patch)
        inner_defect_gray = get_inner_patch(slot["id"], defect_gray_patch)
        inner_golden_edge = get_inner_patch(slot["id"], golden_edge_patch)
        inner_defect_edge = get_inner_patch(slot["id"], defect_edge_patch)
        inner_golden_bgr = get_inner_patch(slot["id"], golden_bgr_patch)
        inner_defect_bgr = get_inner_patch(slot["id"], defect_bgr_patch)
        inner_golden_depth = get_inner_patch(slot["id"], golden_depth_patch)
        inner_defect_depth = get_inner_patch(slot["id"], defect_depth_patch)

        if slot["id"].startswith("F"):
            metrics = analyze_fuse_slot(
                slot["id"],
                inner_golden_bgr,
                inner_defect_bgr,
                inner_golden_depth,
                inner_defect_depth,
            )
            fuse_info = {
                "slot_id": slot["id"],
                "expected_color_class": metrics["expected_color_class"],
                "golden_color_class": metrics["golden_color_class"],
                "detected_color_class": metrics["detected_color_class"],
                "golden_features": metrics["golden_features"],
                "defect_features": metrics["defect_features"],
                "presence_changed": metrics["presence_changed"],
            }
            fuse_infos.append(fuse_info)
            changed = metrics["changed"]
        else:
            changed, metrics = analyze_relay_slot(
                inner_golden_gray,
                inner_defect_gray,
                inner_golden_edge,
                inner_defect_edge,
                inner_golden_depth,
                inner_defect_depth,
            )

        if changed:
            changed_slots.append(slot["id"])

        slot_metrics[slot["id"]] = {
            "changed": changed,
            "local_offset": [dx, dy],
            **{
                key: value
                for key, value in metrics.items()
                if key not in {"golden_features", "defect_features"}
            },
        }

    fuse_assignment = assign_fuse_slots(fuse_infos)
    fuse_info_by_id = {info["slot_id"]: info for info in fuse_infos}
    for info in fuse_infos:
        slot_id = info["slot_id"]
        assigned_slot_id = fuse_assignment.get(slot_id)
        if not slot_metrics[slot_id]["presence_changed"] and info[
            "detected_color_class"
        ] not in {
            info["expected_color_class"],
            info["golden_color_class"],
            "unknown",
        }:
            slot_metrics[slot_id]["changed"] = True
            slot_metrics[slot_id]["reasons"] = [
                f"class={info['expected_color_class']}->{info['detected_color_class']}"
            ]
            if slot_id not in changed_slots:
                changed_slots.append(slot_id)

        if assigned_slot_id is None:
            slot_metrics[slot_id]["assigned_slot_id"] = None
            continue

        self_cost = compute_fuse_match_cost(info, fuse_info_by_id[slot_id])
        assigned_cost = compute_fuse_match_cost(info, fuse_info_by_id[assigned_slot_id])
        assigned_class = EXPECTED_FUSE_CLASSES[assigned_slot_id]
        slot_metrics[slot_id]["assigned_slot_id"] = assigned_slot_id
        slot_metrics[slot_id]["assigned_color_class"] = assigned_class
        slot_metrics[slot_id]["self_match_cost"] = round(float(self_cost), 4)
        slot_metrics[slot_id]["assigned_match_cost"] = round(float(assigned_cost), 4)

        if (
            not slot_metrics[slot_id]["presence_changed"]
            and not slot_metrics[slot_id]["changed"]
            and assigned_slot_id != slot_id
            and assigned_cost + FUSE_ASSIGNMENT_GAIN_MIN < self_cost
        ):
            slot_metrics[slot_id]["changed"] = True
            slot_metrics[slot_id]["reasons"] = [
                f"assigned={assigned_slot_id}:{assigned_class}"
            ]
            if slot_id not in changed_slots:
                changed_slots.append(slot_id)

    changed_slots.sort(key=lambda slot_id: (slot_id[0], int(slot_id[1:])))
    report = draw_changed_slots(aligned_img, all_slots, changed_slots)

    return {
        "changed_slots": changed_slots,
        "report_path": None,
        "preview_image": report,
        "alignment": {
            "ecc_score": (
                round(alignment_info["ecc_score"], 6)
                if alignment_info["ecc_score"] is not None
                else None
            ),
            "rotation_label": alignment_info["rotation_label"],
            "warp_matrix": alignment_info["warp_matrix"].tolist(),
        },
        "slot_metrics": slot_metrics,
    }


def emit_compare_result(
    result: Dict,
    *,
    as_json: bool = False,
    no_preview: bool = False,
) -> None:
    should_preview = bool(result["changed_slots"]) and not no_preview

    if as_json:
        json_result = {k: v for k, v in result.items() if k != "preview_image"}
        print(json.dumps(json_result, indent=2))
    else:
        changed_slots = result["changed_slots"]
        if changed_slots:
            print("Changed slots: " + ", ".join(changed_slots))
        else:
            print("Changed slots: none")
        if should_preview:
            print("Preview window will open. Close it to exit.")

    if should_preview:
        cv2.imshow("Golden Comparison Preview", result["preview_image"])
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_difference_check(
    defective_path: str,
    *,
    golden_path: str,
    slots_path: str = DEFAULT_SLOTS_PATH,
    as_json: bool = False,
    no_preview: bool = False,
) -> Dict:
    result = compare_to_golden(
        golden_path,
        defective_path,
        slots_path=slots_path,
    )
    emit_compare_result(result, as_json=as_json, no_preview=no_preview)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare a defect crop against the golden crop and mark changed slots."
    )
    parser.add_argument(
        "--golden", required=True, help="Path to the golden crop image."
    )
    parser.add_argument(
        "--defective", required=True, help="Path to the defective/input crop image."
    )
    parser.add_argument(
        "--slots",
        default=DEFAULT_SLOTS_PATH,
        help="Path to golden_slots.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full result as JSON instead of a short summary.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Do not open the annotated preview window.",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    try:
        run_difference_check(
            args.defective,
            golden_path=args.golden,
            slots_path=args.slots,
            as_json=args.json,
            no_preview=args.no_preview,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
