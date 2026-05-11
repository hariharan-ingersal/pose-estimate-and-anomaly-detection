import argparse
import json
import os
import queue
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from xml.sax.saxutils import escape as xml_escape

try:
    from .compare_defect_golden import compare_to_golden, emit_compare_result
    from .pose_capture_pipeline import (
        analyze_captured_frame,
        capture_current_frame,
        close_preview_session,
        open_preview_session,
        update_preview_frame,
    )
    from .anomaly_inspection_pipeline import (
        DIFF_GOLDEN_PATH,
        DIFF_SLOTS_PATH,
        request_anomaly_check,
    )
except ImportError:
    from compare_defect_golden import compare_to_golden, emit_compare_result
    from pose_capture_pipeline import (
        analyze_captured_frame,
        capture_current_frame,
        close_preview_session,
        open_preview_session,
        update_preview_frame,
    )
    from anomaly_inspection_pipeline import (
        DIFF_GOLDEN_PATH,
        DIFF_SLOTS_PATH,
        request_anomaly_check,
    )


CONFIRM_PHRASES = (
    "confirm",
    "start analysis",
    "start analysing this object",
    "start analyzing this object",
    "start inspection",
    "go ahead",
    "proceed",
)
CANCEL_PHRASES = (
    "cancel",
    "stop",
    "never mind",
    "not now",
)
QUIT_PHRASES = (
    "quit",
    "exit",
    "close assistant",
    "shutdown",
)
DEFAULT_WAKEWORD_LABEL = "hey jarvis"
DEFAULT_WAKE_PROMPT = (
    "I have opened camera preview. Place component in camera field of view "
    "and say confirm when ready."
)


def normalize_text(text):
    """Lowercase and remove punctuation so Vosk text is easier to match."""
    lowered = text.lower().strip()
    alnum_only = re.sub(r"[^a-z0-9\s]+", " ", lowered)
    return " ".join(alnum_only.split())


def classify_command(text):
    """Map recognized speech into the supported assistant commands."""
    normalized = normalize_text(text)
    if not normalized:
        return "unknown"

    for phrase in CONFIRM_PHRASES:
        if normalize_text(phrase) in normalized:
            return "confirm"
    for phrase in CANCEL_PHRASES:
        if normalize_text(phrase) in normalized:
            return "cancel"
    for phrase in QUIT_PHRASES:
        if normalize_text(phrase) in normalized:
            return "quit"
    return "unknown"


def extract_recognized_text(result_json, field_name):
    try:
        payload = json.loads(result_json)
    except json.JSONDecodeError:
        return ""
    return payload.get(field_name, "")


def build_post_analysis_announcements(anomaly_result, preview_will_open):
    """Build the assistant speech sequence after analysis completes."""
    messages = ["Analysis complete."]
    anomaly_result = str(anomaly_result).strip()
    if anomaly_result:
        messages.append(anomaly_result)
    if preview_will_open:
        messages.append("Defect marked preview is open.")
    return messages


def drain_queue(audio_queue):
    while True:
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            return


def build_speech_ssml(text, lead_in_ms=250):
    escaped_text = xml_escape(text)
    return (
        "<speak version='1.0' xml:lang='en-US'>"
        f"<break time='{int(lead_in_ms)}ms'/>"
        f"{escaped_text}"
        "</speak>"
    )


def speak_text(text, enabled=True, echo=True):
    """Speak feedback through Windows SAPI and always mirror it to stdout."""
    if echo:
        print(text)
    if not enabled:
        return

    escaped_ssml = (
        build_speech_ssml(text).replace("'", "''").replace("(", "").replace(")", "")
    )
    command = [
        "powershell",
        "-NoProfile",
        "-Command",
        (
            "Add-Type -AssemblyName System.Speech; "
            "$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$voice.SpeakSsml('{escaped_ssml}')"
        ),
    ]
    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def require_voice_dependencies():
    missing = []
    try:
        import sounddevice as sd
    except ImportError:
        sd = None
        missing.append("sounddevice")

    try:
        import openwakeword
        from openwakeword.model import Model as WakeWordModel
    except ImportError:
        openwakeword = None
        WakeWordModel = None
        missing.append("openwakeword")

    try:
        from vosk import KaldiRecognizer, Model as VoskModel, SetLogLevel
    except ImportError:
        KaldiRecognizer = None
        VoskModel = None
        SetLogLevel = None
        missing.append("vosk")

    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            "Missing voice dependencies in the project venv: "
            f"{joined}. Install them with "
            "`./venv/Scripts/pip.exe install openwakeword vosk sounddevice`."
        )

    SetLogLevel(-1)
    return SimpleNamespace(
        sd=sd,
        openwakeword=openwakeword,
        WakeWordModel=WakeWordModel,
        VoskModel=VoskModel,
        KaldiRecognizer=KaldiRecognizer,
    )


@dataclass
class AssistantConfig:
    verbose: bool = False
    speak_enabled: bool = True
    wakeword_model_path: str | None = None
    wakeword_label: str = DEFAULT_WAKEWORD_LABEL
    wake_threshold: float = 0.65
    wakeword_consecutive_hits: int = 2
    wakeword_startup_grace_s: float = 1.0
    wakeword_cooldown_s: float = 2.0
    diagnostic_seconds: float | None = None
    vosk_model_path: str | None = None
    device: str | int | None = None
    sample_rate: int = 16000
    blocksize: int = 1280
    command_timeout_s: float = 20.0
    capture_delay_s: float = 0.5
    diff_json: bool = False
    diff_preview: bool = False


@dataclass
class WakeWordGate:
    threshold: float
    consecutive_hits: int
    startup_grace_s: float
    cooldown_s: float
    hit_count: int = 0
    last_trigger_time: float = float("-inf")

    def update(self, score, now_s):
        if now_s < self.startup_grace_s:
            self.hit_count = 0
            return False

        if now_s - self.last_trigger_time < self.cooldown_s:
            self.hit_count = 0
            return False

        if score >= self.threshold:
            self.hit_count += 1
        else:
            self.hit_count = 0

        if self.hit_count >= self.consecutive_hits:
            self.hit_count = 0
            self.last_trigger_time = now_s
            return True

        return False


@dataclass
class WakeWordDiagnostics:
    threshold: float
    samples: int = 0
    above_threshold_samples: int = 0
    max_score: float = 0.0
    current_streak: int = 0
    max_streak: int = 0
    completed_streaks: list[int] | None = None
    trigger_count: int = 0

    def __post_init__(self):
        if self.completed_streaks is None:
            self.completed_streaks = []

    def observe(self, score):
        self.samples += 1
        self.max_score = max(self.max_score, float(score))

        if score >= self.threshold:
            self.above_threshold_samples += 1
            self.current_streak += 1
            self.max_streak = max(self.max_streak, self.current_streak)
        else:
            self._flush_streak()

    def record_trigger(self):
        self.trigger_count += 1

    def summary(self):
        self._flush_streak()
        return {
            "samples": self.samples,
            "threshold": self.threshold,
            "above_threshold_samples": self.above_threshold_samples,
            "max_score": round(self.max_score, 3),
            "max_streak": self.max_streak,
            "completed_streaks": list(self.completed_streaks),
            "trigger_count": self.trigger_count,
        }

    def format_report(self):
        summary = self.summary()
        streak_text = (
            ", ".join(str(length) for length in summary["completed_streaks"])
            if summary["completed_streaks"]
            else "none"
        )
        lines = [
            "Wake-word diagnostic summary",
            f"Threshold: {summary['threshold']:.2f}",
            f"Samples observed: {summary['samples']}",
            f"Samples above threshold: {summary['above_threshold_samples']}",
            f"Max score: {summary['max_score']:.3f}",
            f"Max consecutive hits: {summary['max_streak']}",
            f"Completed streaks: {streak_text}",
            f"Gate trigger count: {summary['trigger_count']}",
        ]
        return "\n".join(lines)

    def _flush_streak(self):
        if self.current_streak > 0:
            self.completed_streaks.append(self.current_streak)
            self.current_streak = 0


class VoiceAssistant:
    def __init__(self, config):
        self.config = config
        self.deps = require_voice_dependencies()
        self.audio_queue = queue.Queue()
        self.audio_stream = None
        self.preview_session = None
        self.command_deadline = None
        self.command_recognizer = None
        self.running = True
        self.state = "idle"
        self.started_at = time.monotonic()

        self.wakeword_model = None
        self.wakeword_key = None
        self.vosk_model = None
        self.wakeword_gate = WakeWordGate(
            threshold=self.config.wake_threshold,
            consecutive_hits=self.config.wakeword_consecutive_hits,
            startup_grace_s=self.config.wakeword_startup_grace_s,
            cooldown_s=self.config.wakeword_cooldown_s,
        )
        self.diagnostics = None
        if self.config.diagnostic_seconds is not None:
            self.diagnostics = WakeWordDiagnostics(threshold=self.config.wake_threshold)

    def setup(self):
        self.wakeword_model, self.wakeword_key = self._build_wakeword_model()
        self.vosk_model = self._build_vosk_model()

    def run(self):
        self.setup()

        with self.deps.sd.RawInputStream(
            samplerate=self.config.sample_rate,
            blocksize=self.config.blocksize,
            device=self.config.device,
            dtype="int16",
            channels=1,
            callback=self._audio_callback,
        ) as stream:
            self.audio_stream = stream
            self._pause_audio_stream()
            speak_text(
                (
                    "Wake-word diagnostics ready. Listening."
                    if self.diagnostics is not None
                    else "Voice assistant ready. Listening."
                ),
                enabled=self.config.speak_enabled,
            )
            drain_queue(self.audio_queue)
            self._resume_audio_stream()

            try:
                while self.running:
                    self._pump_preview()
                    self._handle_command_timeout()
                    self._handle_diagnostic_timeout()

                    try:
                        audio_chunk = self.audio_queue.get(timeout=0.05)
                    except queue.Empty:
                        continue

                    if self.state == "idle":
                        self._handle_idle_audio(audio_chunk)
                    elif self.state == "awaiting_confirmation":
                        self._handle_confirmation_audio(audio_chunk)
            except KeyboardInterrupt:
                if self.diagnostics is not None:
                    print()
                    print(self.diagnostics.format_report())
                raise

    def _audio_callback(self, indata, frames, callback_time, status):
        if status and self.config.verbose:
            print(status, file=sys.stderr)
        self.audio_queue.put(bytes(indata))

    def _build_wakeword_model(self):
        wakeword_model_path = self.config.wakeword_model_path
        if wakeword_model_path:
            model = self.deps.WakeWordModel(
                wakeword_models=[wakeword_model_path],
                inference_framework="onnx",
            )
            keys = list(model.models.keys())
            if not keys:
                raise RuntimeError(
                    f"No wake-word models loaded from {wakeword_model_path}."
                )
            return model, keys[0]

        self.deps.openwakeword.utils.download_models()
        model = self.deps.WakeWordModel(inference_framework="onnx")
        available = {normalize_text(name): name for name in model.models.keys()}
        desired = normalize_text(self.config.wakeword_label)
        if desired not in available:
            options = ", ".join(sorted(model.models.keys()))
            raise RuntimeError(
                "Configured wake-word label is not available in the built-in "
                f"openWakeWord models. Requested: {self.config.wakeword_label}. "
                f"Available: {options}. To use 'hey bot', provide a custom "
                "wake-word model with --wakeword-model-path."
            )
        return model, available[desired]

    def _build_vosk_model(self):
        if self.config.vosk_model_path:
            return self.deps.VoskModel(self.config.vosk_model_path)

        try:
            return self.deps.VoskModel(lang="en-us")
        except Exception as exc:
            raise RuntimeError(
                "Could not initialize the default Vosk English model. "
                "Download a local Vosk model and pass --vosk-model-path."
            ) from exc

    def _create_command_recognizer(self):
        grammar = json.dumps(list(CONFIRM_PHRASES + CANCEL_PHRASES + QUIT_PHRASES))
        try:
            return self.deps.KaldiRecognizer(
                self.vosk_model,
                self.config.sample_rate,
                grammar,
            )
        except TypeError:
            recognizer = self.deps.KaldiRecognizer(
                self.vosk_model,
                self.config.sample_rate,
            )
            if hasattr(recognizer, "SetGrammar"):
                recognizer.SetGrammar(grammar)
            return recognizer

    def _handle_idle_audio(self, audio_chunk):
        audio_frame = self._audio_bytes_to_frame(audio_chunk)
        prediction = self.wakeword_model.predict(audio_frame)
        score = float(prediction.get(self.wakeword_key, 0.0))
        if self.diagnostics is not None:
            self.diagnostics.observe(score)

        if self.config.verbose:
            print(f"[wakeword] {self.wakeword_key}: {score:.3f}")

        now_s = time.monotonic() - self.started_at
        if self.wakeword_gate.update(score, now_s):
            if self.diagnostics is not None:
                self.diagnostics.record_trigger()
                if self.config.verbose:
                    print("[wakeword] gate trigger detected")
            else:
                self._enter_preview_mode()

    def _handle_confirmation_audio(self, audio_chunk):
        if self.command_recognizer is None:
            return

        if self.command_recognizer.AcceptWaveform(audio_chunk):
            text = extract_recognized_text(
                self.command_recognizer.Result(),
                "text",
            )
        else:
            text = extract_recognized_text(
                self.command_recognizer.PartialResult(),
                "partial",
            )

        command = classify_command(text)
        if self.config.verbose and text:
            print(f"[command] {text!r} -> {command}")

        if command == "confirm":
            self._capture_and_analyze()
        elif command == "cancel":
            self._cancel_preview("Preview cancelled. Returning to idle listening.")
        elif command == "quit":
            self._cancel_preview("Shutting down voice assistant.")
            self.running = False

    def _enter_preview_mode(self):
        self._pause_audio_stream()
        self.preview_session = open_preview_session(verbose=self.config.verbose)
        self.command_recognizer = self._create_command_recognizer()
        self.command_deadline = None

        try:
            for _ in range(3):
                update_preview_frame(self.preview_session, show_preview=True)
                self._preview_keypress()

            speak_text(DEFAULT_WAKE_PROMPT, enabled=self.config.speak_enabled)
        finally:
            drain_queue(self.audio_queue)
            self.command_deadline = time.monotonic() + self.config.command_timeout_s
            self.state = "awaiting_confirmation"
            self._resume_audio_stream()

    def _capture_and_analyze(self):
        self._pause_audio_stream()
        self.command_deadline = None

        try:
            speak_text(
                "Confirmed. Capturing frame and starting analysis.",
                enabled=self.config.speak_enabled,
            )
            captured_frame = capture_current_frame(
                self.preview_session,
                delay_s=self.config.capture_delay_s,
                show_preview=True,
            )
            close_preview_session(self.preview_session)
            self.preview_session = None

            capture_result = analyze_captured_frame(
                captured_frame,
                verbose=self.config.verbose,
            )
            if capture_result is None:
                speak_text(
                    "Analysis could not be completed. Please adjust the component and try again.",
                    enabled=self.config.speak_enabled,
                )
                return

            anomaly_result = request_anomaly_check(
                capture_result["crop_path"],
                verbose=self.config.verbose,
            )
            print(anomaly_result)

            diff_result = compare_to_golden(
                DIFF_GOLDEN_PATH,
                capture_result["crop_path"],
                slots_path=DIFF_SLOTS_PATH,
            )
            preview_will_open = (
                bool(diff_result["changed_slots"]) and not self.config.diff_preview
            )

            for message in build_post_analysis_announcements(
                anomaly_result,
                preview_will_open=preview_will_open,
            ):
                speak_text(
                    message,
                    enabled=self.config.speak_enabled,
                    echo=(message != anomaly_result),
                )

            emit_compare_result(
                diff_result,
                as_json=self.config.diff_json,
                no_preview=self.config.diff_preview,
            )
        finally:
            self._reset_wakeword_state()
            drain_queue(self.audio_queue)
            self.command_recognizer = None
            self.state = "idle"
            if self.running:
                self._resume_audio_stream()

    def _cancel_preview(self, message):
        self._pause_audio_stream()
        speak_text(message, enabled=self.config.speak_enabled)
        if self.preview_session is not None:
            close_preview_session(self.preview_session)
            self.preview_session = None
        self._reset_wakeword_state()
        drain_queue(self.audio_queue)
        self.command_recognizer = None
        self.command_deadline = None
        self.state = "idle"
        if self.running:
            self._resume_audio_stream()

    def _handle_command_timeout(self):
        if self.state != "awaiting_confirmation" or self.command_deadline is None:
            return
        if time.monotonic() < self.command_deadline:
            return
        self._cancel_preview("Confirmation timed out. Returning to idle listening.")

    def _handle_diagnostic_timeout(self):
        if self.diagnostics is None or self.config.diagnostic_seconds is None:
            return
        elapsed = time.monotonic() - self.started_at
        if elapsed < self.config.diagnostic_seconds:
            return
        print(self.diagnostics.format_report())
        self.running = False

    def _pump_preview(self):
        if self.preview_session is None:
            return
        update_preview_frame(self.preview_session, show_preview=True)
        key = self._preview_keypress()
        if key in (ord("q"), 27):
            self._cancel_preview("Preview cancelled. Returning to idle listening.")

    def _preview_keypress(self):
        try:
            import cv2
        except ImportError:
            return -1
        return cv2.waitKey(1) & 0xFF

    def _pause_audio_stream(self):
        if self.audio_stream is not None and self.audio_stream.active:
            self.audio_stream.stop()

    def _resume_audio_stream(self):
        if self.audio_stream is not None and not self.audio_stream.active:
            self.audio_stream.start()

    def _reset_wakeword_state(self):
        if self.wakeword_model is not None and hasattr(self.wakeword_model, "reset"):
            self.wakeword_model.reset()
        self.wakeword_gate.hit_count = 0

    @staticmethod
    def _audio_bytes_to_frame(audio_chunk):
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("numpy is required for voice audio processing.") from exc
        return np.frombuffer(audio_chunk, dtype=np.int16)


def list_audio_devices():
    deps = require_voice_dependencies()
    print(deps.sd.query_devices())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Wake-word-driven voice assistant for the Final inspection pipeline."
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List audio input devices and exit.",
    )
    parser.add_argument(
        "--device",
        type=str,
        help="Audio input device ID or substring accepted by sounddevice.",
    )
    parser.add_argument(
        "--wakeword-model-path",
        type=str,
        default=os.environ.get("WAKEWORD_MODEL_PATH"),
        help="Path to a custom openWakeWord model. Required for an exact 'hey bot' wake word.",
    )
    parser.add_argument(
        "--wakeword-label",
        type=str,
        default=os.environ.get("WAKEWORD_LABEL", DEFAULT_WAKEWORD_LABEL),
        help="Wake-word label to monitor when using the built-in openWakeWord models.",
    )
    parser.add_argument(
        "--wake-threshold",
        type=float,
        default=0.65,
        help="Wake-word score threshold.",
    )
    parser.add_argument(
        "--diagnostic-seconds",
        type=float,
        default=None,
        help=(
            "Run wake-word diagnostics only for N seconds, print a score summary, "
            "and never open preview."
        ),
    )
    parser.add_argument(
        "--vosk-model-path",
        type=str,
        default=os.environ.get("VOSK_MODEL_PATH"),
        help="Path to a local Vosk model. If omitted, the default English model is attempted.",
    )
    parser.add_argument(
        "--command-timeout",
        type=float,
        default=20.0,
        help="Seconds to wait for confirmation after the preview opens.",
    )
    parser.add_argument(
        "--capture-delay",
        type=float,
        default=0.5,
        help="Delay between spoken confirmation and frame capture.",
    )
    parser.add_argument(
        "--diff-json",
        action="store_true",
        help="Pass through to compare_defect_golden JSON output.",
    )
    parser.add_argument(
        "--diff-preview",
        action="store_true",
        help="Pass through to compare_defect_golden preview suppression.",
    )
    parser.add_argument(
        "--no-speech",
        action="store_true",
        help="Print assistant prompts without speaking them aloud.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show detailed wake-word and command logs.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.list_devices:
        list_audio_devices()
        return

    config = AssistantConfig(
        verbose=args.verbose,
        speak_enabled=not args.no_speech,
        wakeword_model_path=args.wakeword_model_path,
        wakeword_label=args.wakeword_label,
        wake_threshold=args.wake_threshold,
        diagnostic_seconds=args.diagnostic_seconds,
        vosk_model_path=args.vosk_model_path,
        device=args.device,
        command_timeout_s=args.command_timeout,
        capture_delay_s=args.capture_delay,
        diff_json=args.diff_json,
        diff_preview=args.diff_preview,
    )
    VoiceAssistant(config).run()


if __name__ == "__main__":
    main()
