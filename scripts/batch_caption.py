""" CLI Script for build image captioning.

Usage

    python scripts/batch_caption.py --input examples/ --output results.csv
    python scripts/batch_caption.py --input examples/sample_batch.csv --model blip
    batch_caption --input examples/ --output results.csv # if installed as a package

"""

from __future__ import annotations

# Read command-line arguments
import argparse
import csv
import sys
# Read command-line arguments
import time
from pathlib import Path

# This line adds the src folder to Python's search path so imports work.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from image_captioning.config import settings
from image_captioning.model import BLIPCaptioner
from image_captioning.utils import get_logger

logger = get_logger(__name__)

IMAGE_EXTENSIONS = { ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".gif"}

# ___________________________ Helpers ______________________________________________________
def collect_image_paths(source: Path) -> list[Path]:
    """ Collect image paths from a dirctory or a CSV file"""

    if source.is_dir():
        paths = sorted(
            p for p in source.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        logger.info("Found %d images in %s", len(paths), source)
        return paths
    
    if source.suffix.lower() == ".csv":
        paths = []
        with source.open(newline="") as f:
            reader = csv.reader(f)
            next(reader,None) # skipping the CSV header row safely 
            for row in reader:
                if row:
                    p = Path(row[0].strip())
                    if p.exists():
                        paths.append(p)
                    else:
                        logger.warning("Path not found, skipping: %s",p)
        logger.info("Loded %d paths from CSV", len(paths))
        return paths
    
    raise ValueError(f"--input must be a directory or .csv file, got: {source}")


def write_results(results: list[dict], output: Path) -> None:
    """ write captioning resutls to a CSV file"""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "caption", "elapsed_s"])
        writer.writeheader()
        writer.writerows(results)
    logger.info("Results saved to %s", output)


# ___________________________ CLI ______________________________________________________

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """ Reads command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Batch-caption images using BLIP or BLIP-2.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=Path,
        help="Directory of images of CSV with image paths in the first column." 
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("results.csv"),
        help="Output CSV path"
    )

    parser.add_argument(
        "--model",
        "-m",
        choices=["blip", "blip2"],
        default=settings.model_name,
        help="Captioning model to use."
    )

    parser.add_argument(
        "--device",
        "-d",
        default=None,
        help="For a device ('cuda', 'mps', 'cpu'). Auto-detected if omitted."
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=settings.max_new_tokens,
        help="Maximum tokens to generate."
    )

    parser.add_argument(
        "--num-beams",
        type=int,
        default=settings.num_beams,
        help="Beam serch width."
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    settings.max_new_tokens = args.max_tokens
    settings.num_beams = args.num_beams

    # Load captioners
    logger.info("Loading mode: %s", args.model)
    captioner = BLIPCaptioner(device=args.device) if args.model == "blip" else BLIPCaptioner(device=args.device)
    captioner.load_model()

    # Collect images
    image_paths = collect_image_paths(args.input)
    if not image_paths:
        logger.error("No images found in %s", args.input)
        sys.exit(1)

    # Caption
    results: list[dict] = []
    for idx,path in enumerate(image_paths, start=1):
        logger.info("[%d/%d] Captioning: %s", idx, len(image_paths), path.name)
        # Measure processing time
        t0 = time.perf_counter()
        try:
            caption = captioner.caption_from_path(path)
            elapsed = round(time.perf_counter() - t0, 3)
            results.append({"image_path": str(path), "caption": caption, "elapsed_s":elapsed})
            logger.info(" -> %s (%.3fs)",caption,elapsed)
        except Exception as e:
            logger.error(" x Failed: %s", e)
            results.append({"image_path": str(path), "caption": f"ERROR: {e}", "elapsed_s":0})
    
    write_results(results, args.output)
    logger.info("Done. %d/%d captions writter.", sum(1 for r in results if not r["caption"].startswith("ERROR")), len(results))


if __name__ == "__main__":
    main()




