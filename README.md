# 3D Pose Estimation Meets Generative AI for Robotic Inspection

This repository contains the implementation for the master's project **"3D Pose Estimation Meets Generative AI for Robotic Inspection."** The system combines RGB-D pose estimation, AprilTag-based spatial referencing, golden-reference comparison, and vision-language-model-based defect reasoning for relay-box inspection.

## Project Summary

The pipeline performs the following tasks:

1. Capture aligned RGB and depth data from an Intel RealSense D405 camera.
2. Detect AprilTags to define a reference frame and estimate object pose.
3. Segment, reorient, and crop the relay/fuse box into a normalized inspection view.
4. Compare the crop against a golden reference using both RGB and depth cues.
5. Send the normalized crop and reference assets to an OpenAI model for slot-level anomaly reasoning.
6. Return pose values together with human-readable inspection output.

## Repository Structure

- `pose_capture_pipeline.py`  
  Captures RGB-D data, estimates pose, normalizes the relay-box orientation, and saves the cropped inspection image.

- `anomaly_inspection_pipeline.py`  
  Runs the post-capture inspection pipeline, including OpenAI-based slot assessment and golden-reference comparison.

- `compare_defect_golden.py`  
  Performs traditional comparison against the golden reference using image alignment, slot-level analysis, and RGB/depth features.

- `voice_inspection_assistant.py`  
  Optional voice-driven interface for hands-free inspection.

- `utils/slot_capture.py`  
  Utility for manually defining fuse and relay slot bounding boxes on the golden reference image.

- `assets/`  
  Reference images, annotation maps, slot definitions, prompt instructions, and golden depth data used by the inspection pipeline.

## Reference Assets

The `assets/` folder contains the fixed references used by the pipeline:

| File | Purpose |
| --- | --- |
| `GPT_INSTRUCTION.md` | Prompt instructions for the OpenAI inspection stage |
| `golden_image.jpg` | Golden RGB reference used in the OpenAI inspection stage |
| `fuse_annotation_map.png` | Fuse-slot map for the OpenAI inspection stage |
| `relay_annotation_map.png` | Relay-slot map for the OpenAI inspection stage |
| `golden.jpg` | Golden RGB reference used by the traditional comparison stage |
| `golden_depth.npy` | Golden depth reference paired with `golden.jpg` |
| `golden_slots.json` | Manually defined fuse and relay slot bounding boxes |

## Requirements

- Windows machine
- Python environment with the packages listed in `requirements.txt`
- Intel RealSense D405 camera and compatible RealSense runtime
- OpenAI API key for the VLM inspection stage

Install dependencies with:

```bash
pip install -r requirements.txt
```

Note: `pyrealsense2` may require Intel RealSense SDK or platform-specific setup depending on the local Python environment.

## Environment Variables

Set the required OpenAI API key before running the OpenAI inspection stage:

```bash
OPENAI_API_KEY=your_api_key_here
```

The voice assistant can also use these optional environment variables:

```bash
VOSK_MODEL_PATH=path_to_local_vosk_model
WAKEWORD_MODEL_PATH=path_to_wakeword_model
WAKEWORD_LABEL=hey jarvis
```

## Recommended Usage

The simplest way to understand the project is to run the pipeline in two stages:

### 1. Capture and Normalize the Relay Box

```bash
python pose_capture_pipeline.py
```

Useful options:

- `--debug-windows`  
  Show intermediate debug windows for pose and segmentation output.

- `--preview-cropped`  
  Show the normalized crop before continuing.

- `--save-og`  
  Save the original captured RGB image.

- `-v`, `--verbose`  
  Print detailed capture and processing logs.

### 2. Run Semantic Inspection and Golden-Reference Comparison

```bash
python anomaly_inspection_pipeline.py
```

Useful options:

- `--diff-json`  
  Print the golden-reference comparison result as JSON.

- `--diff-preview`  
  Suppress the comparison preview window.

- `-v`, `--verbose`  
  Print detailed inspection logs.

## Optional Voice-Controlled Workflow

For end-to-end hands-free use, run:

```bash
python voice_inspection_assistant.py
```

Useful options:

- `--command-timeout <float>`  
  Set how long the assistant waits for spoken confirmation.

- `--capture-delay <float>`  
  Delay between spoken confirmation and frame capture.

- `--no-speech`  
  Disable text-to-speech output.

- `--diff-json`  
  Print the comparison result as JSON.

- `--diff-preview`  
  Suppress the comparison preview window.

- `-v`, `--verbose`  
  Enable detailed wake-word and command logs.

Note: the voice workflow depends on `openwakeword`, `vosk`, and `sounddevice`. A local Vosk model may need to be downloaded separately.

## Development Notes

- The project uses a golden-reference workflow rather than a large labeled training dataset.
- The traditional comparison stage uses both RGB and depth references for slot-level checks.
- Runtime-generated capture folders and cropped outputs are created when the scripts execute.

## Submission Note

This repository is intended to accompany the written master's project report as the implementation archive referenced in Appendix A.
