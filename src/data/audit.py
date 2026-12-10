import argparse
import hashlib
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


SPLIT_FILES = {
    "train": "train.txt",
    "val": "valid.txt",
    "test": "test.txt",
}


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_split_file(path: Path) -> list[tuple[str, int]]:
    entries = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 2:
                raise ValueError(
                    f"{path}:{line_number}: expected '<image> <grade>', got {line.strip()!r}"
                )
            filename, grade_text = parts
            try:
                grade = int(grade_text)
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid grade {grade_text!r}"
                ) from exc
            entries.append((filename, grade))
    return entries


def lesion_types_from_detection(root: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for xml_path in root.rglob("*.xml"):
        try:
            annotation = ET.parse(xml_path).getroot()
        except ET.ParseError as exc:
            print(f"WARNING: could not parse lesion XML {xml_path}: {exc}", file=sys.stderr)
            continue

        stem = xml_path.stem
        filename_node = annotation.find("filename")
        if filename_node is not None and filename_node.text:
            stem = Path(filename_node.text).stem

        types = set()
        for name_node in annotation.findall("./object/name"):
            if name_node.text:
                types.add(name_node.text.strip().upper())
        if types:
            result[stem].update(types)
    return result


def lesion_types_from_segmentation(root: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    label_roots = [
        root / "train" / "label",
        root / "valid" / "segmentation label",
        root / "test" / "label",
    ]
    for label_root in label_roots:
        if not label_root.is_dir():
            continue
        for type_dir in label_root.iterdir():
            if not type_dir.is_dir():
                continue
            lesion_type = type_dir.name.upper()
            for mask_path in type_dir.iterdir():
                if mask_path.is_file():
                    result[mask_path.stem].add(lesion_type)
    return result


def find_image(grading_dir: Path, split: str, filename: str) -> Path:
    candidates = [
        grading_dir / split / filename,
        grading_dir / split / (Path(filename).stem + ".jpg"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    matches = list((grading_dir / split).glob(Path(filename).stem + ".*"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"Could not locate image {filename!r} in {grading_dir / split}"
    )


def build_metadata(project_root: Path) -> pd.DataFrame:
    grading_dir = project_root / "data" / "raw" / "DR_grading"
    detection_dir = project_root / "data" / "raw" / "lesion_detection"
    segmentation_dir = project_root / "data" / "raw" / "lesion_segmentation"

    detection_types = lesion_types_from_detection(detection_dir)
    segmentation_types = lesion_types_from_segmentation(segmentation_dir)

    rows = []
    for split, split_filename in SPLIT_FILES.items():
        split_file = grading_dir / split_filename
        if not split_file.is_file():
            raise FileNotFoundError(f"Official split file not found: {split_file}")

        for filename, grade in parse_split_file(split_file):
            image_path = find_image(grading_dir, split if split != "val" else "valid", filename)
            try:
                with Image.open(image_path) as image:
                    width, height = image.size
            except Exception as exc:
                print(
                    f"WARNING: could not read image {image_path}: {exc}",
                    file=sys.stderr,
                )
                width, height = None, None

            types = sorted(detection_types.get(image_path.stem, set()) |
                           segmentation_types.get(image_path.stem, set()))
            rows.append(
                {
                    "image_path": image_path.relative_to(project_root).as_posix(),
                    "grade": grade,
                    "split": split,
                    "width": width,
                    "height": height,
                    "has_mask": bool(types),
                    "lesion_types": "|".join(types),
                }
            )
    return pd.DataFrame(rows)


def print_distributions(metadata: pd.DataFrame) -> None:
    print("\nClass distribution by split:")
    class_counts = (
        metadata.groupby(["split", "grade"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(["train", "val", "test"], fill_value=0)
    )
    print(class_counts.to_string())

    print("\nImage size distribution:")
    for split in ("train", "val", "test"):
        subset = metadata[(metadata["split"] == split) &
                          metadata["width"].notna() &
                          metadata["height"].notna()]
        if subset.empty:
            print(f"{split}: no readable images")
            continue
        sizes = subset[["width", "height"]].agg(["count", "min", "median", "max"])
        widths = subset["width"]
        heights = subset["height"]
        print(
            f"{split}: images={len(subset)}, "
            f"width median={widths.median():g} (range {widths.min()}-{widths.max()}), "
            f"height median={heights.median():g} "
            f"(range {heights.min()}-{heights.max()})"
        )
        print(sizes.to_string(index=True))


def plot_distributions(metadata: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    class_counts = (
        metadata.groupby(["split", "grade"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(["train", "val", "test"], fill_value=0)
    )
    ax = class_counts.plot(kind="bar", figsize=(10, 6))
    ax.set_title("DDR class distribution per split")
    ax.set_xlabel("Split")
    ax.set_ylabel("Number of images")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Grade")
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=150)
    plt.close()

    readable = metadata[
        metadata["width"].notna() & metadata["height"].notna()
    ].copy()
    readable["aspect_ratio"] = readable["width"] / readable["height"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, split in zip(axes, ("train", "val", "test")):
        subset = readable[readable["split"] == split]
        if subset.empty:
            ax.set_title(f"{split} (no readable images)")
            continue
        ax.scatter(
            subset["width"],
            subset["height"],
            s=8,
            alpha=0.35,
        )
        ax.set_title(split)
        ax.set_xlabel("Width")
        ax.set_ylabel("Height")
    fig.suptitle("DDR image dimensions")
    plt.tight_layout()
    plt.savefig(output_dir / "image_size_distribution.png", dpi=150)
    plt.close()


def find_exact_duplicates(metadata: pd.DataFrame, project_root: Path) -> list[dict]:
    md5_groups: dict[str, list[str]] = defaultdict(list)
    for row in metadata.itertuples(index=False):
        md5_groups[md5_file(project_root / row.image_path)].append(
            f"{row.split}:{row.image_path}"
        )
    return [
        {"md5": md5, "occurrences": occurrences}
        for md5, occurrences in md5_groups.items()
        if len(occurrences) > 1
    ]


def write_exact_duplicate_report(
    output_dir: Path,
    exact_duplicates: list[dict],
) -> None:
    exact_rows = []
    for duplicate in exact_duplicates:
        splits = {item.split(":", 1)[0] for item in duplicate["occurrences"]}
        if len(splits) > 1:
            for occurrence in duplicate["occurrences"]:
                exact_rows.append(
                    {
                        "md5": duplicate["md5"],
                        "split": occurrence.split(":", 1)[0],
                        "image_path": occurrence.split(":", 1)[1],
                        "leakage": True,
                    }
                )
    pd.DataFrame(
        exact_rows,
        columns=["md5", "split", "image_path", "leakage"],
    ).to_csv(output_dir / "exact_duplicate_leakage.csv", index=False)


def build_clean_metadata(
    metadata: pd.DataFrame,
    cross_split_duplicates: list[dict],
    project_root: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_priority = {"val": 1, "train": 2, "test": 3}
    excluded_paths: set[str] = set()
    exclusion_rows = []

    for duplicate in cross_split_duplicates:
        occurrences = []
        for occurrence in duplicate["occurrences"]:
            split, image_path = occurrence.split(":", 1)
            occurrences.append((split, image_path))

        kept_priority = max(split_priority[split] for split, _ in occurrences)
        kept = [
            image_path
            for split, image_path in occurrences
            if split_priority[split] == kept_priority
        ]
        for split, image_path in occurrences:
            if split_priority[split] == kept_priority:
                continue
            excluded_paths.add(image_path)
            exclusion_rows.append(
                {
                    "md5": duplicate["md5"],
                    "excluded_split": split,
                    "excluded_image_path": image_path,
                    "kept_image_path": kept[0],
                    "reason": "cross-split exact duplicate",
                }
            )

    clean_metadata = metadata[
        ~metadata["image_path"].isin(excluded_paths)
    ].copy()
    clean_metadata.to_csv(output_dir / "metadata_clean.csv", index=False)

    exclusions = pd.DataFrame(
        exclusion_rows,
        columns=[
            "md5",
            "excluded_split",
            "excluded_image_path",
            "kept_image_path",
            "reason",
        ],
    )
    exclusions.to_csv(output_dir / "duplicate_exclusions.csv", index=False)
    return clean_metadata, exclusions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build DDR metadata and audit split leakage."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root (default: repository root)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Metadata/report directory (default: data/processed)",
    )
    parser.add_argument(
        "--figures",
        type=Path,
        default=None,
        help="Figure directory (default: reports/figures)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = args.root.resolve()
    output_dir = args.output.resolve() if args.output else (
        project_root / "data" / "processed"
    )
    figure_dir = args.figures.resolve() if args.figures else (
        project_root / "reports" / "figures"
    )

    metadata = build_metadata(project_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(output_dir / "metadata.csv", index=False)

    print_distributions(metadata)
    plot_distributions(metadata, figure_dir)

    exact_duplicates = find_exact_duplicates(metadata, project_root)
    cross_split_exact = [
        duplicate
        for duplicate in exact_duplicates
        if len({item.split(":", 1)[0] for item in duplicate["occurrences"]}) > 1
    ]
    write_exact_duplicate_report(
        output_dir,
        cross_split_exact,
    )
    clean_metadata, exclusions = build_clean_metadata(
        metadata,
        cross_split_exact,
        project_root,
        output_dir,
    )
    if exclusions.shape[0]:
        remaining_duplicates = []
        md5_groups: dict[str, list[str]] = defaultdict(list)
        for row in clean_metadata.itertuples(index=False):
            md5_groups[
                md5_file(project_root / row.image_path)
            ].append(f"{row.split}:{row.image_path}")
        remaining_duplicates = [
            {"md5": md5, "occurrences": occurrences}
            for md5, occurrences in md5_groups.items()
            if len(occurrences) > 1
            and len({item.split(":", 1)[0] for item in occurrences}) > 1
        ]
        if remaining_duplicates:
            raise RuntimeError(
                f"Cleaning left {len(remaining_duplicates)} cross-split MD5 groups"
            )

    print("\nExact duplicate audit:")
    print(f"duplicate groups: {len(exact_duplicates)}")
    print(f"cross-split leakage groups: {len(cross_split_exact)}")
    if cross_split_exact:
        for duplicate in cross_split_exact:
            print(f"MD5 {duplicate['md5']}:")
            for occurrence in duplicate["occurrences"]:
                print(f"  {occurrence}")

    print(f"\nClean metadata: {len(clean_metadata)} of {len(metadata)} images")
    print(f"Excluded cross-split duplicates: {len(exclusions)}")
    print(exclusions[["excluded_split", "excluded_image_path"]].to_string(index=False))
    print(f"\nWrote {output_dir / 'metadata.csv'}")
    print(f"Wrote {output_dir / 'metadata_clean.csv'}")
    print(f"Wrote {output_dir / 'duplicate_exclusions.csv'}")
    print(f"Wrote figures to {figure_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
