"""Quick test: generate one edited image via Gemini before running the full batch."""

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from google import genai
from PIL import Image

ROOT = Path(__file__).resolve().parent


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s | %(levelname)-8s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    root.addHandler(handler)


def pick_input_image(inp: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise SystemExit(f"Input image not found: {explicit}")
        return explicit

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    images = sorted(
        (p for p in inp.iterdir() if p.is_file() and p.suffix.lower() in exts),
        key=lambda p: p.name.lower(),
    )
    if not images:
        raise SystemExit(f"No images in {inp}. Add a test image or pass --input.")
    return images[0]


def generate_edited_image(
    src: Path,
    dst: Path,
    *,
    prompt: str,
    client: genai.Client,
    model: str,
    max_retries: int,
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    delay = 2

    for attempt in range(1, max_retries + 1):
        try:
            logging.info("Calling Gemini (%s) attempt %d/%d", model, attempt, max_retries)
            t0 = time.perf_counter()

            with Image.open(src) as img:
                logging.info("Source: %s (%dx%d %s)", src.name, img.width, img.height, img.mode)
                resp = client.models.generate_content(
                    model=model,
                    contents=[prompt, img],
                    config={
                        "response_modalities": ["IMAGE"],
                        "service_tier": "flex",
                    },
                )

            candidates = getattr(resp, "candidates", None) or []
            if not candidates:
                raise RuntimeError("No candidates in API response")

            for part in candidates[0].content.parts:
                if getattr(part, "inline_data", None):
                    dst.write_bytes(part.inline_data.data)
                    elapsed = time.perf_counter() - t0
                    size_kb = dst.stat().st_size / 1024
                    logging.info("Saved:  %s (%.1f KB, %.1fs)", dst, size_kb, elapsed)
                    return dst

            raise RuntimeError("No image returned in response parts")
        except Exception as e:
            logging.warning("Attempt %d/%d failed: %s", attempt, max_retries, e)
            logging.debug("Traceback", exc_info=True)
            if attempt < max_retries:
                logging.info("Waiting %.0fs before retry", delay)
                time.sleep(delay)
                delay *= 2

    raise RuntimeError(f"Failed to generate image after {max_retries} attempts")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test Gemini image edit on a single file.",
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        help="Source image path (default: first image in input/)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output image path (default: output/test_<timestamp>_<name>)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    args = parser.parse_args()

    setup_logging(args.verbose)
    log = logging.getLogger(__name__)

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    prompt = (ROOT / "prompt.txt").read_text(encoding="utf-8")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        log.error("GEMINI_API_KEY environment variable is not set")
        raise SystemExit(1)

    inp_dir = ROOT / cfg["input_dir"]
    out_dir = ROOT / cfg["output_dir"]
    src = pick_input_image(inp_dir, args.input)

    if args.output is not None:
        dst = args.output if args.output.is_absolute() else ROOT / args.output
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dst = out_dir / f"test_{stamp}_{src.stem}{src.suffix}"

    log.info("=" * 50)
    log.info("Test edit")
    log.info("Model:  %s", cfg["model"])
    log.info("Input:  %s", src)
    log.info("Output: %s", dst)
    log.info("Prompt: %d chars from prompt.txt", len(prompt))
    log.info("=" * 50)

    client = genai.Client(api_key=api_key)
    result = generate_edited_image(
        src,
        dst,
        prompt=prompt,
        client=client,
        model=cfg["model"],
        max_retries=cfg["max_retries"],
    )

    log.info("Test passed — open %s to verify the edit", result.resolve())


if __name__ == "__main__":
    main()
