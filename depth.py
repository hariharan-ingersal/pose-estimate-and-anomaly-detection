# Find the center, then height relative to base plane of the tag even if there are tilts

import pyrealsense2 as rs
import numpy as np
import cv2

# --- CONFIGURATION ---
# Rotate the FINAL preview window only (0, 90, 180, -90).
# Do NOT rotate the raw depth arrays before math!
DISPLAY_ROTATION = 0
# ---------------------

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)

profile = pipeline.start(config)
align = rs.align(rs.stream.color)

depth_sensor = profile.get_device().first_depth_sensor()
if depth_sensor.supports(rs.option.visual_preset):
    print("Applying 'High Density' preset...")
    depth_sensor.set_option(rs.option.visual_preset, 4)

# Initialize Temporal Filter to eliminate Z-axis noise
temporal_filter = rs.temporal_filter()

depth_scale = depth_sensor.get_depth_scale()

print("Press S to capture into NumPy arrays, Q to quit")

captured_depth = None
captured_color = None
captured_intrinsics = None
started = True

try:
    while True:
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)

        depth_frame = frames.get_depth_frame()
        # Apply the filter to smooth the depth data
        depth_frame = temporal_filter.process(depth_frame)

        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            continue

        depth = np.asanyarray(depth_frame.get_data())
        color = np.asanyarray(color_frame.get_data())

        # Show live preview
        depth_vis = cv2.applyColorMap(
            cv2.convertScaleAbs(depth, alpha=0.03), cv2.COLORMAP_JET
        )

        preview_color = color.copy()
        if DISPLAY_ROTATION == 90:
            preview_color = cv2.rotate(preview_color, cv2.ROTATE_90_CLOCKWISE)
        elif DISPLAY_ROTATION == 180:
            preview_color = cv2.rotate(preview_color, cv2.ROTATE_180)
        elif DISPLAY_ROTATION == -90:
            preview_color = cv2.rotate(preview_color, cv2.ROTATE_90_COUNTERCLOCKWISE)

        cv2.imshow("Live Preview", preview_color)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            # Capture RAW, UNROTATED arrays for accurate 3D math
            captured_depth = depth.copy()
            captured_color = color.copy()
            captured_intrinsics = (
                depth_frame.profile.as_video_stream_profile().intrinsics
            )

            print("Frame and intrinsics captured into memory")
            pipeline.stop()
            started = False
            cv2.destroyAllWindows()
            break
        elif key == ord("q"):
            break
finally:
    if started:
        pipeline.stop()
    cv2.destroyAllWindows()

# ==========================================
# POST-PROCESSING: FIND TAGS & OBJECT WITH TILT CORRECTION
# ==========================================

if captured_depth is not None and captured_color is not None:
    result_image = captured_color.copy()
    gray = cv2.cvtColor(result_image, cv2.COLOR_BGR2GRAY)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_25h9)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    corners, ids, rejected = detector.detectMarkers(gray)

    tags_3d = {}

    # 1. Get 3D coordinates for all visible tags
    if ids is not None:
        for i in range(len(ids)):
            tag_id = ids[i][0]
            tag_corners = corners[i][0]

            u = int(np.mean(tag_corners[:, 0]))
            v = int(np.mean(tag_corners[:, 1]))

            # Median sampling for robust tag depth
            box = 5
            y_min, y_max = max(0, v - box), min(captured_depth.shape[0], v + box)
            x_min, x_max = max(0, u - box), min(captured_depth.shape[1], u + box)
            roi = captured_depth[y_min:y_max, x_min:x_max]
            valid_roi = roi[roi > 0]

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

    # 2. STRICT Plane Definition: Require Tag 0, 1, and 2 to prevent plane wobble
    if all(tag in tags_3d for tag in [0, 1, 2]):
        p0 = tags_3d[0]  # Origin
        p1 = tags_3d[1]  # Defines X Axis direction
        p2 = tags_3d[2]  # Used with p1 to define the flat plane

        v1 = p1 - p0
        v2 = p2 - p0

        normal = np.cross(v1, v2)
        normal = normal / np.linalg.norm(normal)
        if normal[2] > 0:
            normal = -normal  # Ensure normal points toward camera

        x_axis = v1 / np.linalg.norm(v1)
        y_axis = np.cross(normal, x_axis)

        # 3. FIND THE OBJECT (With Safe Zone Masking)
        d = captured_depth

        # Safe Zone: Ignore the outer 80 pixels to prevent stereo edge-noise
        safe_margin = 80
        safe_mask = np.zeros_like(d, dtype=np.uint8)
        cv2.rectangle(
            safe_mask,
            (safe_margin, safe_margin),
            (d.shape[1] - safe_margin, d.shape[0] - safe_margin),
            255,
            -1,
        )

        # Only evaluate depths inside the safe zone
        valid = (d > 0) & (safe_mask == 255)
        d_mm = (d.astype(float) * depth_scale * 1000).astype(np.int32)
        valid_depths = d_mm[valid]

        if valid_depths.size > 0:
            min_dist_mm = np.percentile(valid_depths, 1)
            tolerance_mm = 20
            object_threshold = min_dist_mm + tolerance_mm

            object_mask = (d > 0) & (d_mm <= object_threshold) & (safe_mask == 255)
            mask_uint8 = object_mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(
                mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                cv2.drawContours(result_image, [largest_contour], -1, (0, 255, 0), 2)

                M = cv2.moments(largest_contour)
                if M["m00"] != 0:
                    obj_u = int(M["m10"] / M["m00"])
                    obj_v = int(M["m01"] / M["m00"])

                    # --- FIX: ROBUST TOP SURFACE SAMPLING ---
                    # Extract all valid depth pixels that belong to the detected object
                    obj_depths = d_mm[object_mask]

                    if obj_depths.size > 0:
                        # Use the 5th percentile to find the true top of the box.
                        # This bypasses deep readings caused by dark ink or glossy logos.
                        true_top_depth_m = np.percentile(obj_depths, 5) / 1000.0

                        obj_3d = np.array(
                            rs.rs2_deproject_pixel_to_point(
                                captured_intrinsics, [obj_u, obj_v], true_top_depth_m
                            )
                        )

                        cv2.circle(result_image, (obj_u, obj_v), 5, (0, 255, 0), -1)

                        # --- 4. CALCULATE TRUE MATH ---
                        vec_to_obj = obj_3d - p0
                        true_height_mm = abs(np.dot(vec_to_obj, normal)) * 1000
                        true_x_mm = np.dot(vec_to_obj, x_axis) * 1000
                        true_y_mm = np.dot(vec_to_obj, y_axis) * 1000

                        print(f"\n--- Tilt-Corrected Output ---")
                        print(f"X (Distance along Table X-Axis): {true_x_mm:.2f} mm")
                        print(f"Y (Distance along Table Y-Axis): {true_y_mm:.2f} mm")
                        print(
                            f"Z (True Perpendicular Height):   {true_height_mm:.2f} mm"
                        )

                        info_text = [
                            f"True X: {true_x_mm:.1f} mm",
                            f"True Y: {true_y_mm:.1f} mm",
                            f"True Height: {true_height_mm:.1f} mm",
                        ]

                        y0, dy = obj_v - 60, 20
                        for i, line in enumerate(info_text):
                            y = y0 + i * dy
                            cv2.putText(
                                result_image,
                                line,
                                (obj_u + 15, y),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 255, 255),
                                2,
                            )

            overlay = result_image.copy()
            overlay[object_mask] = (0, 255, 0)
            cv2.addWeighted(overlay, 0.3, result_image, 0.7, 0, result_image)

            # cv2.imshow("Tilt-Corrected Coordinates", result_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        print(
            "Error: Need exact tags 0, 1, and 2 visible to calculate the plane correction."
        )
else:
    print("No frame captured.")
