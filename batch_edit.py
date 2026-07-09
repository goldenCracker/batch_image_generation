import argparse
import logging
import os
import sys
import threading
import time
from pathlib import Path

import yaml
from concurrent.futures import ThreadPoolExecutor, as_completed
from google import genai
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s | %(levelname)-8s | %(threadName)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    for handler in (
        logging.FileHandler(ROOT / "batch_edit.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ):
        handler.setLevel(level)
        handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
        root.addHandler(handler)


def load_originals(inp: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    return sorted(
        (p for p in inp.iterdir() if p.is_file() and p.suffix.lower() in exts),
        key=lambda p: p.name.lower(),
    )


def build_jobs(inp: Path, out: Path, total: int) -> tuple[list[tuple[Path, Path]], list[Path]]:
    originals = load_originals(inp)
    if not originals:
        raise SystemExit(f"No images found in {inp}")

    jobs: list[tuple[Path, Path]] = []
    for i in range(total):
        src = originals[i % len(originals)]
        cycle = i // len(originals) + 1
        dst = out / f"{i + 1:05d}_c{cycle:02d}_{src.stem}{src.suffix}"
        jobs.append((dst, src))
    return jobs, originals


def edit(
    dst: Path,
    src: Path,
    *,
    prompt: str,
    client: genai.Client,
    model: str,
    max_retries: int,
    stats: dict,
    lock: threading.Lock,
) -> str:
    if dst.exists():
        with lock:
            stats["skipped"] += 1
        logging.info("SKIP  %s <- %s (output already exists)", dst.name, src.name)
        return "skipped"

    delay = 2
    for attempt in range(1, max_retries + 1):
        try:
            t0 = time.perf_counter()
            with Image.open(src) as img:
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
                    with lock:
                        stats["success"] += 1
                    logging.info(
                        "OK    %s <- %s (%.1fs, attempt %d/%d)",
                        dst.name,
                        src.name,
                        elapsed,
                        attempt,
                        max_retries,
                    )
                    return "success"

            raise RuntimeError("No image returned in response parts")
        except Exception as e:
            logging.warning(
                "RETRY %s <- %s attempt %d/%d: %s",
                dst.name,
                src.name,
                attempt,
                max_retries,
                e,
            )
            logging.debug("Retry traceback for %s", dst.name, exc_info=True)
            if attempt < max_retries:
                logging.info("Waiting %.0fs before retry for %s", delay, dst.name)
                time.sleep(delay)
                delay *= 2

    with lock:
        stats["failed"] += 1
    logging.error("FAIL  %s <- %s after %d attempts", dst.name, src.name, max_retries)
    return "failed"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-edit images with Gemini, cycling originals to reach a target count.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging (full tracebacks on retries)",
    )
    parser.add_argument(
        "-n",
        "--total",
        type=int,
        help="Total images to generate (overrides config total_outputs)",
    )
    args = parser.parse_args()

    setup_logging(args.verbose)
    log = logging.getLogger(__name__)

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    prompt = (ROOT / "prompt.txt").read_text(encoding="utf-8")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        log.error("GEMINI_API_KEY environment variable is not set")
        raise SystemExit(1)

    inp = ROOT / cfg["input_dir"]
    out = ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)

    total = args.total if args.total is not None else cfg.get("total_outputs", 500)
    workers = cfg["workers"]
    max_retries = cfg["max_retries"]
    model = cfg["model"]

    jobs, originals = build_jobs(inp, out, total)
    cycles = (total + len(originals) - 1) // len(originals)

    log.info("=" * 60)
    log.info("Batch edit started")
    log.info("Model:           %s", model)
    log.info("Input dir:       %s", inp)
    log.info("Output dir:      %s", out)
    log.info("Original images: %d", len(originals))
    log.info("Target outputs:  %d", total)
    log.info("Cycles:          %d (round-robin over originals)", cycles)
    log.info("Workers:         %d", workers)
    log.info("Max retries:     %d", max_retries)
    log.info("=" * 60)

    client = genai.Client(api_key=api_key)
    stats = {"success": 0, "skipped": 0, "failed": 0}
    lock = threading.Lock()
    t_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [
            ex.submit(
                edit,
                dst,
                src,
                prompt=prompt,
                client=client,
                model=model,
                max_retries=max_retries,
                stats=stats,
                lock=lock,
            )
            for dst, src in jobs
        ]
        with tqdm(total=len(futures), desc="Generating", unit="img") as bar:
            for fut in as_completed(futures):
                fut.result()
                bar.update(1)
                bar.set_postfix(ok=stats["success"], skip=stats["skipped"], fail=stats["failed"])

    elapsed = time.perf_counter() - t_start
    done = stats["success"] + stats["skipped"]

    log.info("=" * 60)
    log.info("Batch edit finished in %.1fs (%.1f min)", elapsed, elapsed / 60)
    log.info("Succeeded: %d", stats["success"])
    log.info("Skipped:   %d (already on disk)", stats["skipped"])
    log.info("Failed:    %d", stats["failed"])
    log.info("Completed: %d / %d target", done, total)
    if stats["failed"]:
        log.warning("%d image(s) failed — search log for FAIL entries", stats["failed"])
    log.info("=" * 60)

    if stats["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
