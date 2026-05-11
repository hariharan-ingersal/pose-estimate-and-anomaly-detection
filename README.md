# 3D Pose Estimation Meets Generative AI for Robotic Inspection

This project combines:

- 3D pose estimation from an Intel RealSense depth camera
- AprilTag-based reference alignment
- component crop extraction and measurement
- rule-based slot comparison against a golden reference
- OpenAI-based anomaly description
- optional wake-word-driven voice control

## Folder Overview

- `voice_inspection_assistant.py`: Main entry point. Runs the voice-driven inspection flow, opens the live camera preview after wake-word detection, captures a frame on confirmation, runs anomaly analysis, and reports changed slots.
- `compare_defect_golden.py`: Compares a captured crop against the golden reference and reports changed fuse and relay slots.
- `utils/slot_capture.py`: Utility for manually defining slot bounding boxes on a golden reference image.
- `assets/`: Reference data used by the OpenAI and comparison stages.

## Assets

The `assets/` folder currently contains:

- `GPT_INSTRUCTION.md`
- `golden_image.jpg`
- `fuse_annotation_map.png`
- `relay_annotation_map.png`
- `golden.jpg`
- `golden_slots.json`
- `golden_depth.npy`

These files are used by `anomaly_inspection_pipeline.py` and the golden-reference comparison flow.

## Installation

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

Note: `pyrealsense2` may require separate Intel RealSense SDK or platform-specific setup depending on your system and Python version.

## Typical Workflow

Run `voice_inspection_assistant.py` as the standard project entry point for end-to-end inspection:

```bash
python voice_inspection_assistant.py
```

### Main Entry Point Arguments

| Argument                    | Description                                                       |
| --------------------------- | ----------------------------------------------------------------- |
| `--command-timeout <float>` | Set how long to wait for spoken confirmation after preview opens. |
| `--capture-delay <float>`   | Delay between spoken confirmation and frame capture.              |
| `--diff-json`               | Print the slot-comparison result as JSON.                         |
| `--diff-preview`            | Suppress the comparison preview window.                           |
| `--no-speech`               | Print prompts without text-to-speech audio.                       |
| `-v`, `--verbose`           | Enable detailed wake-word and command logs.                       |

## Development and Debugging

The following scripts can be run separately during development or debugging:

- `pose_capture_pipeline.py`: Captures and processes a component image from the RealSense camera, estimates pose, and saves the cropped inspection output.
- `anomaly_inspection_pipeline.py`: Runs the post-capture OpenAI inspection and golden-reference comparison flow.

### Run `pose_capture_pipeline.py`

```bash
python pose_capture_pipeline.py
```

| Argument            | Description                                                                      |
| ------------------- | -------------------------------------------------------------------------------- |
| `--debug-windows`   | Show debug visualization windows for tag axis, component axis, and depth result. |
| `-v`, `--verbose`   | Print detailed capture and processing logs.                                      |
| `--save-og`         | Prompt to save the original captured RGB image.                                  |
| `--preview-cropped` | Show the final cropped image and wait for a key press before continuing.         |

### Run `anomaly_inspection_pipeline.py`

```bash
python anomaly_inspection_pipeline.py
```

| Argument          | Description                                                        |
| ----------------- | ------------------------------------------------------------------ |
| `-v`, `--verbose` | Print detailed logs from the capture and OpenAI inspection stages. |
| `--diff-json`     | Print the `compare_defect_golden` result as JSON.                  |
| `--diff-preview`  | Suppress the diff preview window from `compare_defect_golden`.     |

## Notes

- `pose_capture_pipeline.py` writes captured crops to a `cropped_captures/` directory when the pipeline runs.
- Runtime-generated capture folders are created when the scripts execute.
