# pose_capture_pipeline.py
# Combined pipeline: tilt-corrected 3D centroid (X, Y, Z) + rotation angle (R)
# relative to the Tag 0 → Tag 1 reference axis.
#
# Requires: RealSense depth camera + AprilTags 0, 1, 2 in view.
#
# Output format:
#   Centroid X: ---- mm
#   Centroid Y: ---- mm
#   Centroid Z: ---- mm
#   Rotation about Z (R): ---- degrees

import pyrealsense2 as rs
import numpy as np
import cv2
import argparse
import sys
import os
import json
import time
from datetime import datetime
from dataclasses import dataclass

# --- CONFIGURATION ---
# Rotate the FINAL preview window only (0, 90, 180, -90).
# Do NOT rotate the raw depth/color arrays before math!
DISPLAY_ROTATION = 0
# Output folder for auto-saved cropped captures.
CROPPED_SAVE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "cropped_captures"
)
# Output folder for optionally saved original RGB frames.
ORIGINAL_SAVE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "report_captures/position_report"
)
# ---------------------


# ==========================================
# SHARED HELPER FUNCTIONS
# ==========================================


@dataclass
class CapturedFrame:
    depth: np.ndarray
    color: np.ndarray
    intrinsics: object
    depth_scale: float


@dataclass
class PreviewSession:
    pipeline: rs.pipeline
    align: rs.align
    temporal_filter: rs.temporal_filter
    depth_scale: float
    latest_frame: CapturedFrame | None = None


def detect_apriltags(img, verbose=False):
    """
    Detect AprilTags (DICT_APRILTAG_25h9) in a BGR color image.

    Returns
    -------
    corners     : list of corner groups (raw detector output)
    ids         : numpy array of tag IDs (raw detector output)
    roi_bbox    : (x, y, w, h) bounding box of all tag centers with -20 padding
    ref_centers : tuple (center_tag0, center_tag1) pixel float coords, or None
                  if Tag 0 and/or Tag 1 are not among the detected tags.

    Returns (None, None, None, None) when fewer than 2 tags are detected
    or the resulting bounding box is too small to be meaningful.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_25h9)
    parameters = cv2.aruco.DetectorParameters()

    # Support both OpenCV 4.7+ (ArucoDetector class) and older builds
    try:
        detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        corners, ids, rejected = detector.detectMarkers(gray)
    except AttributeError:
        corners, ids, rejected = cv2.aruco.detectMarkers(
            gray, dictionary, parameters=parameters
        )

    if ids is None or len(ids) < 2:
        return None, None, None, None

    centers = []
    for corner in corners:
        centers.append(corner[0].mean(axis=0))
    centers = np.array(centers, dtype=np.int32)

    x, y, w, h = cv2.boundingRect(centers)
    if w < 100 or h < 100:
        print(
            "ERROR: Detected tags are too close to form a valid bounding box.",
            file=sys.stderr,
        )
        return None, None, None, None

    # Extract pixel centers of Tag ID 0 and Tag ID 1 for the 2-D reference axis
    flat_ids = ids.flatten()
    tag_centers = {}
    for i, tag_id in enumerate(flat_ids):
        if tag_id in (0, 1):
            tag_centers[int(tag_id)] = corners[i][0].mean(axis=0)

    ref_centers = None
    if 0 in tag_centers and 1 in tag_centers:
        ref_centers = (tag_centers[0], tag_centers[1])
        if verbose:
            print(
                f"Success! ROI mathematically formed using {len(ids)} tags. "
                f"Reference axis: Tag 0 -> Tag 1."
            )
    else:
        if verbose:
            print(
                f"Success! ROI mathematically formed using {len(ids)} tags. "
                f"(WARNING: Tag ID 0 and/or 1 not found — falling back to camera horizontal axis)"
            )

    # Tight inward shrink (-20 px) to exclude tag pixels from the component mask
    pad = -20
    x = max(0, x + pad)
    y = max(0, y + pad)
    w = min(img.shape[1] - x, w - 2 * pad)
    h = min(img.shape[0] - y, h - 2 * pad)

    return corners, ids, (x, y, w, h), ref_centers


def longest_edge_unit_vector(box):
    """Return the unit vector along the longest edge of a 4-point box."""
    edges = []
    for i in range(4):
        p1 = box[i]
        p2 = box[(i + 1) % 4]
        v = (p2 - p1).astype(np.float32)
        length = float(np.linalg.norm(v))
        edges.append((length, v))
    edges.sort(key=lambda e: e[0], reverse=True)
    _, v = edges[0]
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        raise RuntimeError("Degenerate box edge.")
    return v / n


def directed_angle_from_plus_x(v_img):
    """
    Return the CCW angle (degrees) from the +X image axis to the given vector,
    canonicalized to the upper half-plane [0, 180].
    Also returns the canonicalized vector.
    """
    vx, vy = float(v_img[0]), float(v_img[1])
    if vy > 0:
        vx, vy = -vx, -vy
    angle = np.degrees(np.arctan2(-vy, vx))
    if angle < 0:
        angle += 360.0
    if angle > 180.0:
        angle = 360.0 - angle
    return float(angle), (vx, vy)


def save_capture_assets(colour_img, depth_crop, metadata, verbose=False):
    """Automatically save the crop and depth array and return the paths."""
    os.makedirs(CROPPED_SAVE_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"crop_{timestamp}"
    colour_path = os.path.join(CROPPED_SAVE_DIR, base + ".png")
    suffix = 1
    while os.path.exists(colour_path):
        base = f"crop_{timestamp}_{suffix:02d}"
        colour_path = os.path.join(CROPPED_SAVE_DIR, base + ".png")
        suffix += 1

    depth_path = os.path.join(CROPPED_SAVE_DIR, base + "_depth.npy")
    # meta_path = os.path.join(CROPPED_SAVE_DIR, base + "_meta.json")
    meta_path = None

    cv2.imwrite(colour_path, colour_img)
    np.save(depth_path, depth_crop)
    # with open(meta_path, "w", encoding="utf-8") as f:
    #     json.dump(metadata, f, indent=2)

    if verbose:
        print(f"[SUCCESS] Colour crop  -> {colour_path}")
        print(f"[SUCCESS] Depth crop   -> {depth_path}")
        # print(f"[SUCCESS] Metadata     -> {meta_path}\n")

    return {
        "crop_path": colour_path,
        "depth_path": depth_path,
        "meta_path": meta_path,
    }


def save_original_image_utility(colour_img):
    """Prompt for a name and save the original captured RGB image."""
    print("\n--- Save Original RGB Image ---")
    filename = input(
        "Enter a filename for the original RGB image (leave blank to skip): "
    ).strip()
    if not filename:
        return None

    os.makedirs(ORIGINAL_SAVE_DIR, exist_ok=True)

    base = os.path.splitext(filename)[0]
    image_path = os.path.join(ORIGINAL_SAVE_DIR, base + ".png")
    suffix = 1
    while os.path.exists(image_path):
        image_path = os.path.join(ORIGINAL_SAVE_DIR, f"{base}_{suffix:02d}.png")
        suffix += 1

    cv2.imwrite(image_path, colour_img)
    print(f"[SUCCESS] Original RGB image -> {image_path}\n")
    return image_path


def rotate_preview_image(colour_img):
    """Return the preview image after applying DISPLAY_ROTATION."""
    preview_colour = colour_img.copy()
    if DISPLAY_ROTATION == 90:
        preview_colour = cv2.rotate(preview_colour, cv2.ROTATE_90_CLOCKWISE)
    elif DISPLAY_ROTATION == 180:
        preview_colour = cv2.rotate(preview_colour, cv2.ROTATE_180)
    elif DISPLAY_ROTATION == -90:
        preview_colour = cv2.rotate(preview_colour, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return preview_colour


def open_preview_session(verbose=False):
    """Start the RealSense preview session and return the camera resources."""
    pipeline = rs.pipeline()
    config = rs.config()

    # Both streams required: depth for 3-D math, color for vision pipeline
    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)

    profile = pipeline.start(config)

    # Align depth pixels to color camera space so pixel coords are shared
    align = rs.align(rs.stream.color)

    depth_sensor = profile.get_device().first_depth_sensor()
    if depth_sensor.supports(rs.option.visual_preset):
        if verbose:
            print("Applying 'High Density' preset...")
        depth_sensor.set_option(rs.option.visual_preset, 4)

    return PreviewSession(
        pipeline=pipeline,
        align=align,
        temporal_filter=rs.temporal_filter(),
        depth_scale=depth_sensor.get_depth_scale(),
    )


def update_preview_frame(session, show_preview=True):
    """
    Read one aligned depth/color frame, optionally render the live preview,
    and cache the latest frame on the session.
    """
    frames = session.pipeline.wait_for_frames()
    frames = session.align.process(frames)

    depth_frame = frames.get_depth_frame()
    color_frame = frames.get_color_frame()
    if not depth_frame or not color_frame:
        return None

    # Apply temporal filter BEFORE reading data arrays
    depth_frame = session.temporal_filter.process(depth_frame)
    depth = np.asanyarray(depth_frame.get_data())
    color = np.asanyarray(color_frame.get_data())
    intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics

    session.latest_frame = CapturedFrame(
        depth=depth,
        color=color,
        intrinsics=intrinsics,
        depth_scale=session.depth_scale,
    )

    if show_preview:
        cv2.imshow("Live Preview", rotate_preview_image(color))

    return session.latest_frame


def clone_captured_frame(frame):
    """Return an owned copy of a captured frame bundle."""
    if frame is None:
        return None

    return CapturedFrame(
        depth=frame.depth.copy(),
        color=frame.color.copy(),
        intrinsics=frame.intrinsics,
        depth_scale=frame.depth_scale,
    )


def capture_current_frame(session, delay_s=0.0, show_preview=True):
    """
    Freeze the latest frame from the preview session.

    If delay_s is provided, continue updating the preview until the delay
    elapses so callers can capture slightly after a spoken confirmation.
    """
    end_time = time.monotonic() + max(0.0, delay_s)

    while session.latest_frame is None or time.monotonic() < end_time:
        frame = update_preview_frame(session, show_preview=show_preview)
        if frame is None:
            continue
        if show_preview:
            cv2.waitKey(1)

    return clone_captured_frame(session.latest_frame)


def close_preview_session(session):
    """Stop the RealSense pipeline and close preview windows."""
    try:
        session.pipeline.stop()
    finally:
        cv2.destroyAllWindows()


def wait_for_manual_capture(session, verbose=False):
    """Preserve the current keyboard-driven preview loop."""
    print("Press S to capture, Q to quit.")

    while True:
        frame = update_preview_frame(session, show_preview=True)
        if frame is None:
            continue

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            captured_frame = capture_current_frame(session, delay_s=0.0)
            if verbose:
                print("Frame and intrinsics captured into memory.")
            return captured_frame
        if key == ord("q"):
            return None


# ==========================================
# MAIN PIPELINE
# ==========================================


def analyze_captured_frame(
    captured_frame,
    debug_windows=False,
    verbose=False,
    save_og=False,
    preview_cropped=False,
):
    """Run the existing AprilTag, crop, and measurement pipeline on a frame."""
    if captured_frame is None:
        print("No frame captured. Exiting.")
        return

    captured_depth = captured_frame.depth
    captured_color = captured_frame.color
    captured_intrinsics = captured_frame.intrinsics
    depth_scale = captured_frame.depth_scale

    img = captured_color
    original_image_path = None
    if save_og:
        original_image_path = save_original_image_utility(img)
    img_h_full, img_w_full = img.shape[:2]

    # ------------------------------------------------------------------
    # STAGE 2 — Shared AprilTag Detection
    # Both downstream stages operate on the same detection results.
    # ------------------------------------------------------------------

    corners, ids, roi_bbox, ref_centers = detect_apriltags(img, verbose=verbose)

    if corners is None:
        print("Error: Could not detect at least 2 AprilTags.", file=sys.stderr)
        return

    x, y, w, h = roi_bbox

    # ------------------------------------------------------------------
    # STAGE 3 — Tilt-Corrected 3-D Centroid Coordinates  (from depth.py)
    # ------------------------------------------------------------------

    result_image = img.copy()

    # Step 3a: Back-project each tag center into 3-D using median-sampled depth
    tags_3d = {}
    for i in range(len(ids)):
        tag_id = ids[i][0]
        tag_corners = corners[i][0]

        u = int(np.mean(tag_corners[:, 0]))
        v = int(np.mean(tag_corners[:, 1]))

        # Median over a 5×5 pixel box for robust single-pixel depth
        box = 5
        y_min = max(0, v - box)
        y_max = min(captured_depth.shape[0], v + box)
        x_min = max(0, u - box)
        x_max = min(captured_depth.shape[1], u + box)
        roi_depth = captured_depth[y_min:y_max, x_min:x_max]
        valid_roi = roi_depth[roi_depth > 0]

        if valid_roi.size > 0:
            depth_m = np.median(valid_roi) * depth_scale
            tag_3d = rs.rs2_deproject_pixel_to_point(
                captured_intrinsics, [u, v], depth_m
            )
            tags_3d[tag_id] = np.array(tag_3d)

            cv2.circle(result_image, (u, v), 5, (255, 0, 0), -1)
            cv2.putText(
                result_image,
                f"ID {tag_id}",
                (u + 10, v),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                2,
            )

    # Step 3b: Strict plane definition — all 3 tags required to prevent plane wobble
    if not all(tag in tags_3d for tag in [0, 1, 2]):
        print(
            "Error: Tags 0, 1, and 2 must all be visible to calculate the reference "
            "plane. Aborting.",
            file=sys.stderr,
        )
        return

    p0 = tags_3d[0]  # Origin of the coordinate system
    p1 = tags_3d[1]  # Defines the X-axis direction
    p2 = tags_3d[2]  # Third point — pins the reference plane

    v1 = p1 - p0
    v2 = p2 - p0

    normal = np.cross(v1, v2)
    normal = normal / np.linalg.norm(normal)
    if normal[2] > 0:
        normal = -normal  # Always point the normal toward the camera

    x_axis = v1 / np.linalg.norm(v1)
    y_axis = np.cross(normal, x_axis)

    # Step 3c: Object detection with safe-zone masking
    d = captured_depth

    # Safe Zone: discard the outer 80-pixel border to suppress stereo edge-noise
    safe_margin = 80
    safe_mask = np.zeros_like(d, dtype=np.uint8)
    cv2.rectangle(
        safe_mask,
        (safe_margin, safe_margin),
        (d.shape[1] - safe_margin, d.shape[0] - safe_margin),
        255,
        -1,
    )

    valid = (d > 0) & (safe_mask == 255)
    d_mm = (d.astype(float) * depth_scale * 1000).astype(np.int32)
    valid_depths = d_mm[valid]

    if valid_depths.size == 0:
        print("Error: No valid depth readings inside the safe zone.", file=sys.stderr)
        return

    # Closest-object threshold: 1st-percentile depth + 20 mm tolerance
    min_dist_mm = np.percentile(valid_depths, 1)
    tolerance_mm = 20
    object_threshold = min_dist_mm + tolerance_mm

    object_mask = (d > 0) & (d_mm <= object_threshold) & (safe_mask == 255)
    mask_uint8 = object_mask.astype(np.uint8) * 255
    contours_obj, _ = cv2.findContours(
        mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours_obj:
        print("Error: No object contour found in the depth image.", file=sys.stderr)
        return

    largest_contour = max(contours_obj, key=cv2.contourArea)
    cv2.drawContours(result_image, [largest_contour], -1, (0, 255, 0), 2)

    M_obj = cv2.moments(largest_contour)
    if M_obj["m00"] == 0:
        print("Error: Degenerate contour (zero area).", file=sys.stderr)
        return

    obj_u = int(M_obj["m10"] / M_obj["m00"])
    obj_v = int(M_obj["m01"] / M_obj["m00"])

    # Step 3d: Robust top-surface depth sampling
    # Use the 5th-percentile depth across the ENTIRE object mask (not just one pixel)
    # to bypass artificially deep readings caused by dark ink or glossy logos.
    obj_depths = d_mm[object_mask]
    if obj_depths.size == 0:
        print("Error: No valid depth pixels inside the object mask.", file=sys.stderr)
        return

    true_top_depth_m = np.percentile(obj_depths, 5) / 1000.0

    obj_3d = np.array(
        rs.rs2_deproject_pixel_to_point(
            captured_intrinsics, [obj_u, obj_v], true_top_depth_m
        )
    )

    cv2.circle(result_image, (obj_u, obj_v), 5, (0, 255, 0), -1)

    # Step 3e: Project onto the tilt-corrected plane axes
    vec_to_obj = obj_3d - p0
    true_x_mm = np.dot(vec_to_obj, x_axis) * 1000
    true_y_mm = np.dot(vec_to_obj, y_axis) * 1000
    true_height_mm = abs(np.dot(vec_to_obj, normal)) * 1000

    # Annotate result_image with coordinate readouts near the centroid
    info_text = [
        f"True X: {true_x_mm:.1f} mm",
        f"True Y: {true_y_mm:.1f} mm",
        f"True Z: {true_height_mm:.1f} mm",
    ]
    y0_text, dy_text = obj_v - 60, 20
    for idx, line in enumerate(info_text):
        yt = y0_text + idx * dy_text
        cv2.putText(
            result_image,
            line,
            (obj_u + 15, yt),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

    # Semi-transparent green overlay over the detected object pixels
    overlay = result_image.copy()
    overlay[object_mask] = (0, 255, 0)
    cv2.addWeighted(overlay, 0.3, result_image, 0.7, 0, result_image)

    # ------------------------------------------------------------------
    # STAGE 4 — Rotation Angle Relative to Tag 0→Tag 1 Axis
    #           (from daiertek_pose_orthogonal.py)
    # ------------------------------------------------------------------

    # Step 4a: Reference axis angle (CCW positive) from Tag 0 → Tag 1 pixel vector
    if ref_centers is not None:
        ref_vec = ref_centers[1] - ref_centers[0]
        ref_axis_angle = np.degrees(np.arctan2(-ref_vec[1], ref_vec[0]))
    else:
        ref_axis_angle = 0.0  # Fallback: camera horizontal axis

    # Step 4b: Dark-pixel anchor mask at full image resolution, restricted to ROI
    full_mask = np.zeros((img_h_full, img_w_full), dtype=np.uint8)
    gray_crop = cv2.cvtColor(img[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
    _, dark_crop = cv2.threshold(gray_crop, 90, 255, cv2.THRESH_BINARY_INV)
    full_mask[y : y + h, x : x + w] = dark_crop

    # Step 4c: Erase all AprilTag regions globally to prevent angle skew
    for corner_group in corners:
        tx, ty, tw, th = cv2.boundingRect(corner_group[0].astype(np.int32))
        tag_erase_pad = 25
        cv2.rectangle(
            full_mask,
            (max(0, tx - tag_erase_pad), max(0, ty - tag_erase_pad)),
            (
                min(img_w_full, tx + tw + tag_erase_pad),
                min(img_h_full, ty + th + tag_erase_pad),
            ),
            0,
            -1,
        )

    # Step 4d: Rough blobification — merge the box body and wire stubs into one mass
    short_edge = min(w, h)
    close_kernel = max(10, int(short_edge * 0.04))
    ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
    blob_mask = cv2.morphologyEx(full_mask, cv2.MORPH_CLOSE, ck, iterations=2)

    # Step 4e: Phantom mask — a massive 40% circular erosion annihilates wire tails
    # strictly in memory so the minAreaRect angle is derived from the box body only.
    open_kernel = max(35, int(short_edge * 0.40))
    ok = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
    phantom_mask = cv2.morphologyEx(blob_mask, cv2.MORPH_OPEN, ok, iterations=1)

    contours_ph, _ = cv2.findContours(
        phantom_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours_ph:
        print(
            "Error: Phantom mask produced no contours — cannot compute rotation angle.",
            file=sys.stderr,
        )
        return
    largest_cnt = max(contours_ph, key=cv2.contourArea)

    rect_rough = cv2.minAreaRect(largest_cnt)
    (cx, cy), (rw, rh), _ = rect_rough
    box_rough = np.rint(cv2.boxPoints(rect_rough)).astype(int)

    # Step 4f: Clipping detection — warn if any body corner falls outside the ROI
    roi_x1, roi_y1, roi_x2, roi_y2 = x, y, x + w, y + h
    clipped_corners = [
        corner
        for corner in box_rough
        if corner[0] < roi_x1
        or corner[0] > roi_x2
        or corner[1] < roi_y1
        or corner[1] > roi_y2
    ]
    if clipped_corners:
        print(
            f"[WARNING] Rectangular component body is partially OUTSIDE the AprilTag ROI! "
            f"({len(clipped_corners)}/4 corners out of bounds) — angle and crop may be inaccurate.",
            file=sys.stderr,
        )

    v_unit = longest_edge_unit_vector(box_rough)
    angle_deg, v_dir_img = directed_angle_from_plus_x(v_unit)

    # rot_angle: passed to warpAffine to physically flatten the image
    rot_angle = np.degrees(np.arctan2(v_unit[1], v_unit[0]))

    # true_angle: CCW-positive angle of the component's long axis (image convention)
    true_angle = np.degrees(np.arctan2(-v_unit[1], v_unit[0]))

    # Step 4g: Global upright rotation — flatten both the photo and the blob mask
    M_rot = cv2.getRotationMatrix2D((cx, cy), rot_angle, 1.0)
    img_flat = cv2.warpAffine(
        img, M_rot, (img_w_full, img_h_full), flags=cv2.INTER_CUBIC
    )
    mask_flat = cv2.warpAffine(
        blob_mask, M_rot, (img_w_full, img_h_full), flags=cv2.INTER_NEAREST
    )

    # Step 4h: Orthogonal pole morphology — the industrial slicer.
    # With the component now lying flat, X-pole kills vertical protrusions (mounting tabs);
    # Y-pole kills horizontal protrusions (the thick braided wire loom).
    L = int(max(rw, rh))
    H = int(min(rw, rh))

    pole_x_len = max(20, int(L * 0.40))
    pole_x = cv2.getStructuringElement(cv2.MORPH_RECT, (pole_x_len, 1))
    clean_flat = cv2.morphologyEx(mask_flat, cv2.MORPH_OPEN, pole_x)

    pole_y_len = max(20, int(H * 0.40))
    pole_y = cv2.getStructuringElement(cv2.MORPH_RECT, (1, pole_y_len))
    clean_flat = cv2.morphologyEx(clean_flat, cv2.MORPH_OPEN, pole_y)

    # Step 4i: Pure rectangular harvest via boundingRect on the surviving contour
    clean_contours, _ = cv2.findContours(
        clean_flat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not clean_contours:
        print(
            "Error: Orthogonal slicer wiped all contours — no clean crop region found.",
            file=sys.stderr,
        )
        return
    final_cnt = max(clean_contours, key=cv2.contourArea)

    # boundingRect on the geometrically-flat survivor snaps to the last millimeter
    # of physical plastic — no rotation artifact, no wire bleed.
    fx, fy, fw, fh = cv2.boundingRect(final_cnt)
    horizontal_crop = img_flat[fy : fy + fh, fx : fx + fw]
    if horizontal_crop.size == 0:
        print("Error: Crop region is empty.", file=sys.stderr)
        return

    # Step 4j: Immutable Pigment Failsafe — orientation tracking via fuse color centroid.
    # Saturated (vivid) pixels belong to the colored fuses, which are always on a fixed end.
    # If their centroid is on the wrong side, the crop is upside-down → flip 180° + correct angle.
    hsv_crop = cv2.cvtColor(horizontal_crop, cv2.COLOR_BGR2HSV)
    sat_channel = hsv_crop[:, :, 1]

    # Threshold: keep only highly saturated (vibrant) pixels — the fuse molecules
    _, saturated_raw = cv2.threshold(sat_channel, 120, 255, cv2.THRESH_BINARY)

    # Evaporate weak reflective noise from flat plastic surfaces under ambient room lighting
    speckle_eraser = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    saturated_mask = cv2.morphologyEx(saturated_raw, cv2.MORPH_OPEN, speckle_eraser)

    flipped_180 = False  # Tracks whether the pigment failsafe rotated the crop
    M_sat = cv2.moments(saturated_mask)
    if M_sat["m00"] > 0:
        sat_cx = M_sat["m10"] / M_sat["m00"]
        if sat_cx > (fw / 2):
            # Fuse color mass is on the right half — component is facing backward
            horizontal_crop = cv2.rotate(horizontal_crop, cv2.ROTATE_180)
            flipped_180 = True

            # Offset angle by 180° to track the re-orientation
            true_angle = (true_angle + 180.0) % 360

            if verbose:
                print(
                    "[FIX LOGIC] Reoriented 180deg upside-down frame based strictly on "
                    "immutable Fuse Color pigments."
                )

            # Rebuild saturation debug data on the now-correct orientation
            hsv_crop = cv2.cvtColor(horizontal_crop, cv2.COLOR_BGR2HSV)
            sat_channel = hsv_crop[:, :, 1]
            _, saturated_raw = cv2.threshold(sat_channel, 120, 255, cv2.THRESH_BINARY)
            saturated_mask = cv2.morphologyEx(
                saturated_raw, cv2.MORPH_OPEN, speckle_eraser
            )

    # Step 4k: Compute the rotation angle relative to the Tag 0→1 reference axis
    relative_angle = true_angle - ref_axis_angle

    # Normalize into [0, 360) — always expressed as CCW rotation
    relative_angle = relative_angle % 360

    # Step 4l: Extract the depth crop using the exact same transforms as the colour crop.
    # captured_depth (z16 raw) → float32 mm → rotated → sliced → optionally flipped.
    depth_mm = captured_depth.astype(np.float32) * depth_scale * 1000.0
    depth_flat = cv2.warpAffine(
        depth_mm, M_rot, (img_w_full, img_h_full), flags=cv2.INTER_NEAREST
    )
    depth_crop = depth_flat[fy : fy + fh, fx : fx + fw]
    if flipped_180:
        depth_crop = cv2.rotate(depth_crop, cv2.ROTATE_180)

    # ------------------------------------------------------------------
    # STAGE 5 — Final Output
    # ------------------------------------------------------------------

    print(f"Centroid X: {true_x_mm:.2f} mm")
    print(f"Centroid Y: {true_y_mm:.2f} mm")
    print(f"Centroid Z: {true_height_mm:.2f} mm")
    print(f"Rotation about Z (R): {relative_angle:.2f} degrees")

    # ------------------------------------------------------------------
    # STAGE 6 — Debug Windows & Display
    # ------------------------------------------------------------------

    if debug_windows:
        # Angle visualizer: reference axis (cyan) + component long axis (green arrow)
        vis = img.copy()

        if ref_centers is not None:
            t0 = tuple(ref_centers[0].astype(int))
            t1 = tuple(ref_centers[1].astype(int))
            ref_vec_norm = ref_centers[1] - ref_centers[0]
            ref_len = float(np.linalg.norm(ref_vec_norm))
            if ref_len > 1e-6:
                ref_dir = ref_vec_norm / ref_len
                ext = 600
                pt_start = (
                    int(ref_centers[0][0] - ref_dir[0] * ext),
                    int(ref_centers[0][1] - ref_dir[1] * ext),
                )
                pt_end = (
                    int(ref_centers[1][0] + ref_dir[0] * ext),
                    int(ref_centers[1][1] + ref_dir[1] * ext),
                )
                cv2.line(vis, pt_start, pt_end, (255, 220, 0), 2, cv2.LINE_AA)
            cv2.circle(vis, t0, 8, (0, 255, 255), -1)
            cv2.circle(vis, t1, 8, (0, 200, 255), -1)
            cv2.putText(
                vis,
                "Tag 0",
                (t0[0] + 10, t0[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                vis,
                "Tag 1",
                (t1[0] + 10, t1[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 200, 255),
                2,
            )

        # Component long axis: arrowhead points toward the fuse side
        comp_cx, comp_cy = int(cx), int(cy)
        ext = 300
        true_angle_rad = np.radians(true_angle)
        fuse_dir = np.array([np.cos(true_angle_rad), -np.sin(true_angle_rad)])
        anti_fuse_pt = (
            int(comp_cx - fuse_dir[0] * ext),
            int(comp_cy - fuse_dir[1] * ext),
        )
        fuse_pt = (
            int(comp_cx + fuse_dir[0] * ext),
            int(comp_cy + fuse_dir[1] * ext),
        )
        cv2.arrowedLine(
            vis, anti_fuse_pt, fuse_pt, (0, 255, 80), 2, cv2.LINE_AA, tipLength=0.08
        )
        cv2.circle(vis, (comp_cx, comp_cy), 6, (0, 255, 80), -1)

        # Text overlay: computed relative angle
        label = f"Angle vs Tag0->1 axis: {relative_angle:.2f} deg (CCW)"
        cv2.putText(
            vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 3
        )
        cv2.putText(
            vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 30, 200), 2
        )

        cv2.imshow("Angle Visualizer  [Tag Axis = Cyan | Component Axis = Green]", vis)

        # Depth result window: tag annotations + object contour + 3D coordinate text
        cv2.imshow("Depth Result  [3D Centroid + Object Mask]", result_image)

    if preview_cropped:
        cv2.imshow("Precision Sliced Relay Box", horizontal_crop)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    metadata = {
        "x_mm": round(float(true_x_mm), 2),
        "y_mm": round(float(true_y_mm), 2),
        "z_mm": round(float(true_height_mm), 2),
        "angle_deg": round(float(relative_angle), 2),
        "crop_w_px": int(fw),
        "crop_h_px": int(fh),
    }
    saved_paths = save_capture_assets(
        horizontal_crop,
        depth_crop,
        metadata,
        verbose=verbose,
    )

    return {
        **saved_paths,
        **metadata,
        "original_image_path": original_image_path,
    }


def run_pipeline(
    debug_windows=False, verbose=False, save_og=False, preview_cropped=False
):
    """Preserve the existing manual preview -> keyboard capture -> analysis flow."""
    session = open_preview_session(verbose=verbose)
    captured_frame = None

    try:
        captured_frame = wait_for_manual_capture(session, verbose=verbose)
    finally:
        close_preview_session(session)

    if captured_frame is None:
        print("No frame captured. Exiting.")
        return

    return analyze_captured_frame(
        captured_frame,
        debug_windows=debug_windows,
        verbose=verbose,
        save_og=save_og,
        preview_cropped=preview_cropped,
    )


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Compute tilt-corrected 3D centroid (X, Y, Z) and CCW rotation angle (R) "
            "of a component using a RealSense depth+color camera and AprilTags 0, 1, 2."
        )
    )
    ap.add_argument(
        "--debug-windows",
        action="store_true",
        help=(
            "Show angle visualizer (Tag 0->1 reference axis + component axis overlay) "
            "and the depth result image (3D centroid + object mask)."
        ),
    )
    ap.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show detailed status logs in addition to the final measurements.",
    )
    ap.add_argument(
        "--save-og",
        action="store_true",
        help="Prompt to save the original captured RGB image to the original_captures folder.",
    )
    ap.add_argument(
        "--preview-cropped",
        action="store_true",
        help="Show the cropped horizontal image and wait for a key press before continuing.",
    )
    args = ap.parse_args()

    result = run_pipeline(
        debug_windows=args.debug_windows,
        verbose=args.verbose,
        save_og=args.save_og,
        preview_cropped=args.preview_cropped,
    )
    if result is not None and args.verbose:
        print(f"Saved cropped image: {result['crop_path']}")
        if result["original_image_path"] is not None:
            print(f"Saved original image: {result['original_image_path']}")


if __name__ == "__main__":
    main()
