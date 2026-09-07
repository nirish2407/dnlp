"""Validate and package only the five official Part-2 test predictions."""

import argparse
import csv
import os
import zipfile


REQUIRED_FILES = {
    "predictions/bert/sst-sentiment-test-output.csv": (
        "Predicted_Sentiment", "data/sst-sentiment-test-student.csv"
    ),
    "predictions/bert/sts-similarity-test-output.csv": (
        "Predicted_Similarity", "data/sts-similarity-test-student.csv"
    ),
    "predictions/bert/quora-paraphrase-test-output.csv": (
        "Predicted_Is_Paraphrase", "data/quora-paraphrase-test-student.csv"
    ),
    "predictions/bart/etpc-paraphrase-detection-test-output.csv": (
        "Predicted_Paraphrase_Types", "data/etpc-paraphrase-detection-test-student.csv"
    ),
    "predictions/bart/etpc-paraphrase-generation-test-output.csv": (
        "Generated_sentence2", "data/etpc-paraphrase-generation-test-student.csv"
    ),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="dnlp_final_project_submission.zip",
        help="output ZIP path; rename it to the required group/tutor filename",
    )
    parser.add_argument(
        "--check_only",
        action="store_true",
        help="validate without writing a ZIP",
    )
    return parser.parse_args()


def read_output_ids(path):
    ids = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        header_line = handle.readline().rstrip("\r\n")
        header = next(csv.reader([header_line]))
        for line_number, line in enumerate(handle, start=2):
            line = line.rstrip("\r\n")
            if not line:
                raise ValueError(f"blank row in {path} at line {line_number}")
            fields = line.split("\t", 1) if "\t" in line else next(csv.reader([line]))
            if len(fields) != 2:
                raise ValueError(f"expected two columns in {path} at line {line_number}")
            ids.append(fields[0].strip().lower())
    return header, ids


def expected_ids(path):
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return [row["id"].strip().lower() for row in csv.DictReader(handle)]


def validate_prediction(path, prediction_column, input_path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    header, output_ids = read_output_ids(path)
    if len(header) != 2 or header[0] != "id" or header[1] != prediction_column:
        raise ValueError(
            f"invalid header in {path}: expected id,{prediction_column}; got {header}"
        )
    source_ids = expected_ids(input_path)
    if len(output_ids) != len(source_ids):
        raise ValueError(
            f"wrong row count in {path}: expected {len(source_ids)}, got {len(output_ids)}"
        )
    if len(set(output_ids)) != len(output_ids):
        raise ValueError(f"duplicate IDs in {path}")
    if set(output_ids) != set(source_ids):
        missing = len(set(source_ids) - set(output_ids))
        extra = len(set(output_ids) - set(source_ids))
        raise ValueError(f"ID mismatch in {path}: {missing} missing, {extra} unexpected")


def main():
    args = parse_args()
    missing = [path for path in REQUIRED_FILES if not os.path.isfile(path)]
    if missing:
        formatted = "\n  - ".join(missing)
        raise SystemExit(f"Cannot create submission; missing:\n  - {formatted}")
    for path, (prediction_column, input_path) in REQUIRED_FILES.items():
        validate_prediction(path, prediction_column, input_path)
    print("Validated all five official test prediction files.")
    if args.check_only:
        return

    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in REQUIRED_FILES:
            archive.write(path, os.path.join(".", path))
    print(f"Submission zip file created: {args.output}")


if __name__ == "__main__":
    main()
