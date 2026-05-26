import argparse
import csv
import io
import subprocess
from pathlib import Path


DEFAULT_DATASET = "mateohervas/dcsass-dataset"


def run_kaggle_command(args: list[str]) -> str:
    result = subprocess.run(
        args,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout


def list_dataset_files(dataset: str, page_size: int = 200) -> list[dict]:
    files = []
    page_token = None

    while True:
        cmd = ["kaggle", "datasets", "files", dataset, "-v", "--page-size", str(page_size)]
        if page_token:
            cmd.extend(["--page-token", page_token])

        output = run_kaggle_command(cmd)
        page_token, page_rows = parse_files_csv(output)
        files.extend(page_rows)

        if not page_token:
            break

    return files


def parse_files_csv(output: str) -> tuple[str | None, list[dict]]:
    lines = [line.strip("\r") for line in output.splitlines() if line.strip()]
    page_token = None
    if lines and lines[0].startswith("Next Page Token = "):
        page_token = lines[0].split("=", 1)[1].strip()
        lines = lines[1:]

    if not lines:
        return page_token, []

    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    rows = [row for row in reader if row.get("name")]
    return page_token, rows


def filter_subset(files: list[dict], class_name: str) -> list[dict]:
    marker = f"/{class_name}/"
    return [row for row in files if marker in row["name"]]


def download_files(dataset: str, files: list[dict], output_dir: Path, force: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(files, start=1):
        name = row["name"]
        print(f"[{index}/{len(files)}] Downloading {name}")
        cmd = [
            "kaggle",
            "datasets",
            "download",
            dataset,
            "-f",
            name,
            "-p",
            str(output_dir),
        ]
        if force:
            cmd.append("-o")
        run_kaggle_command(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a class-specific subset from the Kaggle DCSASS dataset."
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=f"Kaggle dataset slug. Default: {DEFAULT_DATASET}",
    )
    parser.add_argument(
        "--class-name",
        default="Shoplifting",
        help="Class folder to download from DCSASS. Default: Shoplifting",
    )
    parser.add_argument(
        "--output-dir",
        default="data/dcsass/raw/shoplifting",
        help="Directory to store downloaded files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of files to download after filtering.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List matching files without downloading them.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if local files already exist.",
    )
    args = parser.parse_args()

    print(f"[INFO] Listing files from {args.dataset}")
    files = list_dataset_files(args.dataset)
    subset = filter_subset(files, args.class_name)

    if args.limit is not None:
        subset = subset[: args.limit]

    print(f"[INFO] Found {len(subset)} file(s) for class '{args.class_name}'")
    for row in subset[:10]:
        print(f"  - {row['name']}")
    if len(subset) > 10:
        print(f"  ... and {len(subset) - 10} more")

    if args.dry_run:
        return

    if not subset:
        print("[WARN] No files matched the requested class.")
        return

    download_files(
        dataset=args.dataset,
        files=subset,
        output_dir=Path(args.output_dir),
        force=args.force,
    )
    print(f"[INFO] Download complete: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
