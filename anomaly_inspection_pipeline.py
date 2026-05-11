import argparse
import base64
import hashlib
import json
import os
import sys
import threading
from functools import lru_cache

from openai import OpenAI

try:
    from .compare_defect_golden import run_difference_check
    from .pose_capture_pipeline import run_pipeline as run_camera_pipeline
except ImportError:
    from compare_defect_golden import run_difference_check
    from pose_capture_pipeline import run_pipeline as run_camera_pipeline


ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

INSTRUCTION_PATH = os.path.join(ASSETS_DIR, "GPT_INSTRUCTION.md")
GOLDEN_IMAGE_PATH = os.path.join(ASSETS_DIR, "golden_image.jpg")
FUSE_MAP_PATH = os.path.join(ASSETS_DIR, "fuse_annotation_map.png")
RELAY_MAP_PATH = os.path.join(ASSETS_DIR, "relay_annotation_map.png")
DIFF_GOLDEN_PATH = os.path.join(ASSETS_DIR, "golden.jpg")
DIFF_SLOTS_PATH = os.path.join(ASSETS_DIR, "golden_slots.json")

MODEL_NAME = "gpt-5.4"
IMAGE_DETAIL = "high"
FUSE_SLOT_NAMES = tuple(f"Fuse Slot {idx}" for idx in range(1, 7))
RELAY_SLOT_NAMES = tuple(f"Relay Slot {idx}" for idx in range(1, 7))
FUSE_COLOR_BY_SLOT = {
    "Fuse Slot 1": "Green",
    "Fuse Slot 2": "White",
    "Fuse Slot 3": "Yellow",
    "Fuse Slot 4": "Blue",
    "Fuse Slot 5": "Red",
    "Fuse Slot 6": "Orange",
}
OBSERVED_FUSE_VALUES = tuple(FUSE_COLOR_BY_SLOT.values()) + ("Missing", "Unclear")

REFERENCE_IMAGES = (
    ("Reference 1: Golden image.", GOLDEN_IMAGE_PATH),
    ("Reference 2: Fuse annotation map.", FUSE_MAP_PATH),
    ("Reference 3: Relay annotation map.", RELAY_MAP_PATH),
)


def read_text_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def image_data_url(path):
    ext = os.path.splitext(path)[1].lower()
    mime_type = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime_type};base64,{encode_image(path)}"


def require_file(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required file not found: {path}")


@lru_cache(maxsize=1)
def get_instructions():
    return read_text_file(INSTRUCTION_PATH).strip()


@lru_cache(maxsize=1)
def get_output_schema():
    return {
        "type": "json_schema",
        "name": "daiertek_fuse_box_summary",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "overall_result": {
                    "type": "string",
                    "enum": ["anomaly_detected", "no_anomaly_detected"],
                },
                "confidence_percent": {"type": "integer"},
                "fuse_slots": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "slot": {"type": "string", "enum": list(FUSE_SLOT_NAMES)},
                            "expected_color": {
                                "type": "string",
                                "enum": list(FUSE_COLOR_BY_SLOT.values()),
                            },
                            "observed": {
                                "type": "string",
                                "enum": list(OBSERVED_FUSE_VALUES),
                            },
                            "status": {
                                "type": "string",
                                "enum": ["ok", "wrong_color", "missing", "unclear"],
                            },
                        },
                        "required": ["slot", "expected_color", "observed", "status"],
                        "additionalProperties": False,
                    },
                },
                "relay_slots": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "slot": {"type": "string", "enum": list(RELAY_SLOT_NAMES)},
                            "status": {
                                "type": "string",
                                "enum": ["present", "missing", "unclear"],
                            },
                        },
                        "required": ["slot", "status"],
                        "additionalProperties": False,
                    },
                },
                "final_text": {"type": "string"},
            },
            "required": [
                "overall_result",
                "confidence_percent",
                "fuse_slots",
                "relay_slots",
                "final_text",
            ],
            "additionalProperties": False,
        },
    }


@lru_cache(maxsize=1)
def get_prompt_cache_key():
    digest = hashlib.sha256()
    digest.update(MODEL_NAME.encode("utf-8"))
    digest.update(get_instructions().encode("utf-8"))
    digest.update(json.dumps(get_output_schema(), sort_keys=True).encode("utf-8"))

    for _, image_path in REFERENCE_IMAGES:
        with open(image_path, "rb") as f:
            digest.update(f.read())

    return f"daiertek-anomaly:{digest.hexdigest()[:16]}"


@lru_cache(maxsize=1)
def get_static_user_content():
    content = [
        {
            "type": "input_text",
            "text": (
                "Inspect the test image for anomalies using the references "
                "in this order: golden image, fuse annotation map, relay annotation map."
            ),
        },
        {
            "type": "input_text",
            "text": (
                "Return structured JSON with all 12 slot assessments and a final_text "
                "summary. The final_text must be derived from the structured slot results."
            ),
        },
    ]

    for label, image_path in REFERENCE_IMAGES:
        content.extend(
            [
                {"type": "input_text", "text": label},
                {
                    "type": "input_image",
                    "image_url": image_data_url(image_path),
                    "detail": IMAGE_DETAIL,
                },
            ]
        )

    return tuple(content)


def get_cached_tokens(response):
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None

    prompt_tokens = getattr(usage, "prompt_tokens", None)
    if prompt_tokens is None:
        prompt_tokens = getattr(usage, "input_tokens", None)

    prompt_token_details = getattr(usage, "prompt_tokens_details", None)
    if prompt_token_details is None:
        prompt_token_details = getattr(usage, "input_tokens_details", None)

    cached_tokens = None
    if prompt_token_details is not None:
        cached_tokens = getattr(prompt_token_details, "cached_tokens", None)

    return cached_tokens, prompt_tokens


def show_loading_status(stop_event, message="Inspecting"):
    frames = (".  ", ".. ", "...")
    index = 0
    while not stop_event.is_set():
        sys.stdout.write(f"\r{message}{frames[index % len(frames)]}")
        sys.stdout.flush()
        index += 1
        stop_event.wait(0.4)

    sys.stdout.write("\r" + " " * (len(message) + 3) + "\r")
    sys.stdout.flush()


def request_anomaly_check(crop_path, verbose=False):
    for path in (
        INSTRUCTION_PATH,
        GOLDEN_IMAGE_PATH,
        FUSE_MAP_PATH,
        RELAY_MAP_PATH,
        crop_path,
    ):
        require_file(path)

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

    client = OpenAI(api_key=api_key)
    user_content = list(get_static_user_content())
    user_content.extend(
        [
            {"type": "input_text", "text": "Test image to inspect."},
            {
                "type": "input_image",
                "image_url": image_data_url(crop_path),
                "detail": IMAGE_DETAIL,
            },
        ]
    )

    if verbose:
        print(f"Using model: {MODEL_NAME}")
        print(f"Sending cropped image to OpenAI: {crop_path}")
        print(f"Prompt cache key: {get_prompt_cache_key()}")

    stop_event = None
    spinner_thread = None
    if not verbose:
        stop_event = threading.Event()
        spinner_thread = threading.Thread(
            target=show_loading_status,
            args=(stop_event,),
            daemon=True,
        )
        spinner_thread.start()

    try:
        response = client.responses.create(
            model=MODEL_NAME,
            input=[
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "input_text",
                            "text": get_instructions(),
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": user_content,
                },
            ],
            text={"format": get_output_schema()},
            extra_body={"prompt_cache_key": get_prompt_cache_key()},
        )
    finally:
        if stop_event is not None:
            stop_event.set()
        if spinner_thread is not None:
            spinner_thread.join()

    if verbose:
        cached_tokens, prompt_tokens = get_cached_tokens(response)
        if cached_tokens is not None:
            print(
                f"Prompt cache result: {cached_tokens} cached tokens"
                + (
                    f" out of {prompt_tokens} prompt tokens."
                    if prompt_tokens is not None
                    else "."
                )
            )

    try:
        return json.loads(response.output_text)["final_text"].strip()
    except (json.JSONDecodeError, KeyError, TypeError):
        return response.output_text.strip()


def run_post_capture_pipeline(
    capture_result,
    verbose=False,
    diff_json=False,
    diff_preview=False,
):
    """
    Run the OpenAI anomaly check and golden-image difference check for an
    already-captured component result from pose_capture_pipeline.py.
    """
    if capture_result is None:
        return None

    if verbose:
        print(f"Cropped image path: {capture_result['crop_path']}")

    anomaly_result = request_anomaly_check(
        capture_result["crop_path"],
        verbose=verbose,
    )
    print(anomaly_result)
    run_difference_check(
        capture_result["crop_path"],
        golden_path=DIFF_GOLDEN_PATH,
        slots_path=DIFF_SLOTS_PATH,
        as_json=diff_json,
        no_preview=diff_preview,
    )

    return {
        **capture_result,
        "anomaly_result": anomaly_result,
    }


def run_inspection_pipeline(
    verbose=False,
    diff_json=False,
    diff_preview=False,
):
    """
    Preserve the current one-shot behavior: capture via pose_capture_pipeline.py, then run
    anomaly and difference inspection on the saved crop.
    """
    capture_result = run_camera_pipeline(verbose=verbose)
    if capture_result is None:
        return None

    return run_post_capture_pipeline(
        capture_result,
        verbose=verbose,
        diff_json=diff_json,
        diff_preview=diff_preview,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run the camera pipeline and send the saved cropped image to OpenAI."
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show detailed status logs from the capture and API pipeline.",
    )
    parser.add_argument(
        "--diff-json",
        action="store_true",
        help="Print the compare_defect_golden result as JSON.",
    )
    parser.add_argument(
        "--diff-preview",
        action="store_true",
        help="Pass through to compare_defect_golden --no-preview and suppress the diff preview window.",
    )
    args = parser.parse_args()

    result = run_inspection_pipeline(
        verbose=args.verbose,
        diff_json=args.diff_json,
        diff_preview=args.diff_preview,
    )
    if result is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
