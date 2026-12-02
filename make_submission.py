"""Build the two ZIP archives for the MPHY0058 Moodle submission."""

import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile


NOTEBOOK = Path("heart_rate_analysis.ipynb")
REPORT = Path("report/MPHY0058_Group_Report.pdf")
SENSOR_DATA = Path("data/heart_beat_signal.csv")
VIDEO = Path("data/video_of_finger.MOV")
DATA_ARCHIVE = "data_figures_results.zip"
SUBMISSION_ARCHIVE = "MPHY0058_Group_Submission.zip"


def check_notebook_names(notebook: Path) -> None:
    """Look for the group and member placeholders in the notebook title cell."""
    try:
        contents = json.loads(notebook.read_text(encoding="utf-8-sig"))
        title = next(
            (
                "".join(cell["source"])
                for cell in contents["cells"]
                if cell["cell_type"] == "markdown"
            ),
            "",
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Could not read {notebook.name} as a Jupyter notebook.") from error

    members = re.search(
        r"^\*\*Members(?: \([^)]*\))?:\*\*[ \t]*(.*)$",
        title,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    placeholders = re.search(r"\[(?:group number|number|name\s+\d+)\b", title, re.IGNORECASE)
    if not members or not members.group(1).strip(" _*\t") or placeholders:
        print(f"WARNING: Check the group number and member names in {notebook.name}.", file=sys.stderr)


def check_inputs(root: Path) -> list[Path]:
    """Check the required inputs and collect files for the inner archive."""
    missing = [
        path.as_posix()
        for path in (NOTEBOOK, REPORT, SENSOR_DATA)
        if not (root / path).is_file() or (root / path).stat().st_size == 0
    ]
    assets = []
    for folder in ("data", "figures", "results"):
        files = []
        for path in sorted((root / folder).rglob("*")):
            relative = path.relative_to(root)
            if any(part.startswith((".", "~$")) for part in relative.parts):
                continue
            if path.is_file() and path.stat().st_size > 0:
                files.append(relative)
        if not files and folder != "data":
            missing.append(f"{folder}/ (no files)")
        assets.extend(files)

    if missing:
        raise ValueError("Missing or empty submission inputs:\n  " + "\n  ".join(missing))

    check_notebook_names(root / NOTEBOOK)
    if VIDEO not in assets:
        print(
            f"WARNING: {VIDEO.as_posix()} is missing or empty. "
            "Copy the video from Moodle into data/ and rerun to include it.",
            file=sys.stderr,
        )
    return assets


def verify_archive(path: Path) -> None:
    """Read each member and check its ZIP checksum."""
    with ZipFile(path) as archive:
        bad_member = archive.testzip()
    if bad_member is not None:
        raise BadZipFile(f"Integrity check failed for {bad_member} in {path.name}.")


def build_archives(root: Path, assets: list[Path]) -> None:
    """Build and verify both archives before replacing the previous output."""
    dist = root / "dist"
    dist.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dist) as staging:
        data_zip = Path(staging) / DATA_ARCHIVE
        submission_zip = Path(staging) / SUBMISSION_ARCHIVE

        # Keep the data, figures and results paths relative to the project root.
        with ZipFile(data_zip, "w", compression=ZIP_DEFLATED) as archive:
            for path in assets:
                archive.write(root / path, path.as_posix())

        # The Moodle ZIP contains the notebook, the PDF and the inner ZIP.
        with ZipFile(submission_zip, "w", compression=ZIP_DEFLATED) as archive:
            archive.write(root / NOTEBOOK, NOTEBOOK.name)
            archive.write(root / REPORT, REPORT.name)
            archive.write(data_zip, DATA_ARCHIVE, compress_type=ZIP_STORED)

        # Publish the final ZIP last, after both integrity checks pass.
        verify_archive(data_zip)
        verify_archive(submission_zip)
        data_zip.replace(dist / DATA_ARCHIVE)
        submission_zip.replace(dist / SUBMISSION_ARCHIVE)


def main() -> int:
    root = Path(__file__).resolve().parent
    try:
        assets = check_inputs(root)
        build_archives(root, assets)
    except (OSError, ValueError, BadZipFile) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(f"Built and verified dist/{DATA_ARCHIVE}")
    print(f"Built and verified dist/{SUBMISSION_ARCHIVE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
