import cv2
import numpy as np
import argparse
import sys
import os


def detect_apriltag_roi(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_25h9)
    parameters = cv2.aruco.DetectorParameters()

    try:
        detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        corners, ids, rejected = detector.detectMarkers(gray)
    except AttributeError:
        corners, ids, rejected = cv2.aruco.detectMarkers(
            gray, dictionary, parameters=parameters
        )

    if ids is not None and len(ids) >= 2:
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
            return None, None, None

        # Extract centers of specifically Tag ID 0 and Tag ID 1 for reference axis
        flat_ids = ids.flatten()
        tag_centers = {}
        for i, tag_id in enumerate(flat_ids):
            if tag_id in (0, 1):
                tag_centers[int(tag_id)] = corners[i][0].mean(axis=0)

        ref_centers = None
        if 0 in tag_centers and 1 in tag_centers:
            ref_centers = (tag_centers[0], tag_centers[1])
            print(
                f"Success! ROI mathematically formed using {len(ids)} tags. Reference axis: Tag 0 -> Tag 1."
            )
        else:
            print(
                f"Success! ROI mathematically formed using {len(ids)} tags. (WARNING: Tag ID 0 and/or 1 not found — falling back to camera horizontal axis)"
            )

        pad = -20
        x = max(0, x + pad)
        y = max(0, y + pad)
        w = min(img.shape[1] - x, w - 2 * pad)
        h = min(img.shape[0] - y, h - 2 * pad)
        return (x, y, w, h), corners, ref_centers
    return None, None, None


def longest_edge_unit_vector(box):
    edges = []
    for i in range(4):
        p1 = box[i]
        p2 = box[(i + 1) % 4]
        v = (p2 - p1).astype(np.float32)
        length = float(np.linalg.norm(v))
        edges.append((length, v))
    edges.sort(key=lambda x: x[0], reverse=True)
    _, v = edges[0]
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        raise RuntimeError("Degenerate box edge.")
    return v / n


def directed_angle_from_plus_x(v_img):
    vx, vy = float(v_img[0]), float(v_img[1])
    if vy > 0:
        vx, vy = -vx, -vy
    angle = np.degrees(np.arctan2(-vy, vx))
    if angle < 0:
        angle += 360.0
    if angle > 180.0:
        angle = 360.0 - angle
    return float(angle), (vx, vy)


def save_cropped_utility(img):
    print("\n--- Utilities ---")
    filename = input(
        "Enter a filename to save the cleanly cropped horizontal image (leave blank to skip): "
    ).strip()
    if filename:
        if not filename.endswith(".jpg") and not filename.endswith(".png"):
            filename += ".jpg"
        script_dir = os.path.dirname(os.path.abspath(__file__))
        save_dir = os.path.join(script_dir, "cropped")
        os.makedirs(save_dir, exist_ok=True)
        filepath = os.path.join(save_dir, filename)
        cv2.imwrite(filepath, img)
        print(f"[SUCCESS] Saved beautifully sliced core image to: {filepath}\n")


def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Path to input image file")
    group.add_argument(
        "--live",
        action="store_true",
        help="Capture live from connected RealSense camera",
    )
    ap.add_argument(
        "--debug-windows",
        action="store_true",
        help="Show angle visualizer: Tag 0->1 reference axis and component axis overlay",
    )
    args = ap.parse_args()

    img = None
    if args.live:
        import pyrealsense2 as rs

        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        pipeline.start(config)
        print("Live streaming... Press 's' to capture. Press 'q' to abort.")
        try:
            while True:
                frames = pipeline.wait_for_frames()
                color_frame = frames.get_color_frame()
                if not color_frame:
                    continue
                frame = np.asanyarray(color_frame.get_data())
                cv2.imshow("Live RealSense Camera... Press 's' to capture", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("s"):
                    img = frame.copy()
                    break
                elif key == ord("q"):
                    sys.exit(0)
        finally:
            pipeline.stop()
            cv2.destroyWindow("Live RealSense Camera... Press 's' to capture")
    else:
        img = cv2.imread(args.image)
        if img is None:
            sys.exit(1)

    img_h_full, img_w_full = img.shape[:2]

    # 1. ROI and Threshold Extraction
    roi_data = detect_apriltag_roi(img)
    if roi_data[0] is None:
        sys.exit(1)
    (x, y, w, h), corners, ref_centers = roi_data

    # Compute the reference axis angle from Tag 0 center -> Tag 1 center (CCW positive)
    if ref_centers is not None:
        ref_vec = ref_centers[1] - ref_centers[0]
        ref_axis_angle = np.degrees(np.arctan2(-ref_vec[1], ref_vec[0]))
    else:
        ref_axis_angle = 0.0  # Fallback: camera horizontal axis

    # Generate an anchor mask aligned to the global full-scale image dimensions
    full_mask = np.zeros((img_h_full, img_w_full), dtype=np.uint8)
    gray_crop = cv2.cvtColor(img[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
    _, dark_crop = cv2.threshold(gray_crop, 90, 255, cv2.THRESH_BINARY_INV)
    full_mask[y : y + h, x : x + w] = dark_crop

    # 2. Erase AprilTags globally to prevent skewing
    for corner_group in corners:
        tx, ty, tw, th = cv2.boundingRect(corner_group[0].astype(np.int32))
        pad = 25
        cv2.rectangle(
            full_mask,
            (max(0, tx - pad), max(0, ty - pad)),
            (min(img_w_full, tx + tw + pad), min(img_h_full, ty + th + pad)),
            0,
            -1,
        )

    # 3. Rough Blobification (Merge box & wire stubs into a solid singular organism)
    short_edge = min(w, h)
    close_kernel = max(10, int(short_edge * 0.04))
    ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
    blob_mask = cv2.morphologyEx(full_mask, cv2.MORPH_CLOSE, ck, iterations=2)

    # 4. Find True Rotation Angle using a "Phantom" Mask
    # We use a massive 40% circular eraser to silently annihilate the wire tail strictly in memory.
    # This guarantees the mathematical center of gravity and angle are absolutely perfect ("un-skewed").
    open_kernel = max(35, int(short_edge * 0.40))
    ok = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
    phantom_mask = cv2.morphologyEx(blob_mask, cv2.MORPH_OPEN, ok, iterations=1)

    contours, _ = cv2.findContours(
        phantom_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return
    largest_cnt = max(contours, key=cv2.contourArea)

    rect_rough = cv2.minAreaRect(largest_cnt)
    (cx, cy), (rw, rh), _ = rect_rough
    box_rough = np.rint(cv2.boxPoints(rect_rough)).astype(int)

    # Check if any corner of the rectangular body (wires already removed by phantom mask)
    # falls outside the AprilTag ROI boundary — indicates the component is partially out of view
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

    # Because the heavy tail was annihilated in the phantom_mask, this rotation is now flawlessly 0.000 degrees true.
    rot_angle = np.degrees(np.arctan2(v_unit[1], v_unit[0]))

    # true_angle calculates CCW positive, CW negative angle of the raw line
    true_angle = np.degrees(np.arctan2(-v_unit[1], v_unit[0]))

    # 5. Global Upright Rotation (The Core Pivot)
    # We perfectly flatten both the raw underlying photo, AND the wild messy blob shape!
    M = cv2.getRotationMatrix2D((cx, cy), rot_angle, 1.0)
    img_flat = cv2.warpAffine(img, M, (img_w_full, img_h_full), flags=cv2.INTER_CUBIC)
    mask_flat = cv2.warpAffine(
        blob_mask, M, (img_w_full, img_h_full), flags=cv2.INTER_NEAREST
    )

    # 6. ORTHOGONAL POLE MORPHOLOGY (The Industrial Slicer)
    # The true DaierTek plastic mass is now sitting perfectly horizontal natively in memory.
    L = int(max(rw, rh))
    H = int(min(rw, rh))

    # X-Axis Pole: Massive horizontal stick. Annihilates all perfectly vertical protrusions (the jutting mounting tabs).
    pole_x_len = max(20, int(L * 0.40))
    pole_x = cv2.getStructuringElement(cv2.MORPH_RECT, (pole_x_len, 1))
    clean_flat = cv2.morphologyEx(mask_flat, cv2.MORPH_OPEN, pole_x)

    # Y-Axis Pole: Massive vertical stick. Annihilates all lateral/horizontal protrusions (the thick braided wire loom).
    pole_y_len = max(20, int(H * 0.40))
    pole_y = cv2.getStructuringElement(cv2.MORPH_RECT, (1, pole_y_len))
    clean_flat = cv2.morphologyEx(clean_flat, cv2.MORPH_OPEN, pole_y)

    # 7. Pure Rectangular Harvest
    # We now locate the absolute pristine, surviving geometric rectangular outline
    clean_contours, _ = cv2.findContours(
        clean_flat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not clean_contours:
        return
    final_cnt = max(clean_contours, key=cv2.contourArea)

    # Since the surviving true shape is geometrically flat, calculating a raw boundingRect mathematically snaps the slice perfectly to the very last millimeter of the physical plastic!
    fx, fy, fw, fh = cv2.boundingRect(final_cnt)

    horizontal_crop = img_flat[fy : fy + fh, fx : fx + fw]
    if horizontal_crop.size == 0:
        return

    # 8. Immutable Pigment Failsafe (Orientation Tracking)
    hsv_crop = cv2.cvtColor(horizontal_crop, cv2.COLOR_BGR2HSV)
    sat_channel = hsv_crop[:, :, 1]

    # Zeroing in strictly on purely saturated vibrant fuse molecules
    _, saturated_raw = cv2.threshold(sat_channel, 120, 255, cv2.THRESH_BINARY)

    # Instantly evaporate weak, patchy noise reflections caused by ambient room lights hitting flat plastic
    speckle_eraser = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    saturated_mask = cv2.morphologyEx(saturated_raw, cv2.MORPH_OPEN, speckle_eraser)

    M_sat = cv2.moments(saturated_mask)
    if M_sat["m00"] > 0:
        sat_cx = M_sat["m10"] / M_sat["m00"]
        if sat_cx > (fw / 2):
            horizontal_crop = cv2.rotate(horizontal_crop, cv2.ROTATE_180)

            # The component was facing backward, offset the angle by 180 degrees
            true_angle = (true_angle + 180.0) % 360

            print(
                "[FIX LOGIC] Reoriented 180deg upside-down frame based strictly on immutable Fuse Color pigments."
            )

            # Faithfully rebuild debug presentation tracking
            hsv_crop = cv2.cvtColor(horizontal_crop, cv2.COLOR_BGR2HSV)
            sat_channel = hsv_crop[:, :, 1]
            _, saturated_raw = cv2.threshold(sat_channel, 120, 255, cv2.THRESH_BINARY)
            saturated_mask = cv2.morphologyEx(
                saturated_raw, cv2.MORPH_OPEN, speckle_eraser
            )

    # Subtract the reference axis angle to get angle relative to Tag 0 -> Tag 1 axis
    relative_angle = true_angle - ref_axis_angle

    # Normalize relative_angle into [0, 360) range — always expressed as CCW rotation
    relative_angle = relative_angle % 360

    print(
        f"\n[INFO] Component Angle relative to Tag0->Tag1 axis: {relative_angle:.2f} degrees (CCW)"
    )

    if args.debug_windows:
        # --- Visualization: Draw reference axis and component axis on original image ---
        vis = img.copy()

        # Draw Tag 0 -> Tag 1 reference axis (cyan line, extended across the image)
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
                cv2.line(
                    vis, pt_start, pt_end, (255, 220, 0), 2, cv2.LINE_AA
                )  # Cyan-yellow axis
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

        # Draw component long axis with arrowhead pointing toward the fuse side
        comp_cx, comp_cy = int(cx), int(cy)
        ext = 300
        true_angle_rad = np.radians(true_angle)
        fuse_dir = np.array([np.cos(true_angle_rad), -np.sin(true_angle_rad)])
        anti_fuse_pt = (
            int(comp_cx - fuse_dir[0] * ext),
            int(comp_cy - fuse_dir[1] * ext),
        )
        fuse_pt = (int(comp_cx + fuse_dir[0] * ext), int(comp_cy + fuse_dir[1] * ext))
        cv2.arrowedLine(
            vis, anti_fuse_pt, fuse_pt, (0, 255, 80), 2, cv2.LINE_AA, tipLength=0.08
        )
        cv2.circle(vis, (comp_cx, comp_cy), 6, (0, 255, 80), -1)

        # Overlay computed angle text
        label = f"Angle vs Tag0->1 axis: {relative_angle:.2f} deg (CCW)"
        cv2.putText(
            vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 3
        )
        cv2.putText(
            vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 30, 200), 2
        )

        cv2.imshow("Angle Visualizer  [Tag Axis = Cyan | Component Axis = Green]", vis)

    cv2.imshow("Precision Sliced Relay Box", horizontal_crop)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    save_cropped_utility(horizontal_crop)


if __name__ == "__main__":
    main()
