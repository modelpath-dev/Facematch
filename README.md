# Facematch

[![Contributor checks](https://github.com/modelpath-dev/Facematch/actions/workflows/contributor-checks.yml/badge.svg?branch=main)](https://github.com/modelpath-dev/Facematch/actions/workflows/contributor-checks.yml) [![MIT license](https://img.shields.io/badge/license-MIT-287958)](LICENSE) [![Good first issues](https://img.shields.io/github/issues/modelpath-dev/Facematch/good%20first%20issue?label=good%20first%20issues&color=6753c4)](https://github.com/modelpath-dev/Facematch/issues?q=is%3Aissue%20is%3Aopen%20no%3Aassignee%20label%3A%22good%20first%20issue%22) [![GitHub stars for Facematch](https://img.shields.io/github/stars/modelpath-dev/Facematch?style=social)](https://github.com/modelpath-dev/Facematch)

[Try the demo](#try-the-demo) · [Install](#install) · [Find a first issue](https://github.com/modelpath-dev/Facematch/issues?q=is%3Aissue%20is%3Aopen%20no%3Aassignee%20label%3A%22good%20first%20issue%22) · [Contribute](CONTRIBUTING.md) · [Discussions](https://github.com/modelpath-dev/Facematch/discussions)

**Compare faces across photos, PDF pages and images embedded in Excel workbooks.** Give the Python CLI a folder or an S3 manifest. It keeps each person's reference files together and writes one JSON report with a result for each comparison document.

![Facematch groups id.pdf and photo.jpg for the applicant, and record.xlsx and scan.png for the co-applicant. Comparisons stay within each row.](docs/document-pairs.png)

## Try the demo

With Git and Python 3.11, you can see which documents will be compared before installing DeepFace or supplying any personal data.

```sh
git clone https://github.com/modelpath-dev/Facematch.git
cd Facematch
python3 -m examples.folder_demo
```

```text
applicant: id.pdf -> photo.jpg
co-applicant: record.xlsx -> scan.png
```

The [example](examples/folder_demo.py) creates empty files in a temporary directory, runs the real folder reader and removes the directory on exit. It skips a hidden metadata file. No faces are processed. [See how one folder name changes the result](https://github.com/modelpath-dev/Facematch/discussions/6).

> ⭐ **Found this project useful?** [Star Facematch on GitHub](https://github.com/modelpath-dev/Facematch) to help more developers discover it.

## Install

For face comparison, use a Python 3.11 environment and install [Poppler](https://github.com/Belval/pdf2image#how-to-install) for PDF support. On macOS use `brew install poppler`. On Debian or Ubuntu use `sudo apt install poppler-utils`.

From the repository root on macOS or Linux, run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --help
```

The first face comparison can download model weights. Use synthetic data for testing and only process documents you have permission to use. Read [how to handle sensitive files](SECURITY.md) before running a real case.

## Compare local documents

Place the reference and comparison documents under the same role. A typical case looks like this.

```text
documents/
├── applicant/
│   ├── primary/id.pdf
│   └── compare_with/photo.jpg
└── co-applicant/
    ├── primary/record.xlsx
    └── compare_with/scan.png
```

```sh
python main.py --mode folder --input documents --output output.json
```

- Put files directly in `primary/` and `compare_with/`. The reader skips hidden entries and does not descend into subfolders.
- Use `applicant` for the main role and `co-applicant` or `co-applicant-2` for additional people. The report groups roles by name.
- The extractor reads JPEG, PNG, BMP, WebP and TIFF (`.tif`, `.tiff`), renders PDF pages at 300 DPI and reads embedded JPEG or PNG media in `.xlsx` and `.xlsm`. Convert older `.xls` workbooks first.

For documents in S3, follow the [manifest guide](docs/inputs-and-results.md#s3-input) and start from [examples/manifest.json](examples/manifest.json).

## Read the result

Facematch uses RetinaFace for detection and ArcFace for embeddings. For each comparison document it reports the pair of faces with the highest cosine similarity to a reference face in the same role.

| Report field | How to interpret it |
| --- | --- |
| `primary_faces_detected` | Total reference faces available for the role |
| `faces_found` | Faces detected in this comparison document |
| `confidence` | Cosine similarity for the best pair. The score is uncalibrated. |
| `is_match` | Whether the best pair's cosine distance is below the configured threshold |
| `details` | Whether a comparison ran or a face was missing |

Check `details` and face counts before using a score. A missing face can also yield `is_match: false`. Multiple faces on a page can produce an unintended pairing. A score alone cannot establish identity. [See an example report and limitations](docs/inputs-and-results.md#example-report).

## Contribute

You can work on file handling, CLI messages or tests using only the Python standard library.

```sh
python3 -m unittest discover -s tests -v
```

[Choose an unassigned issue](https://github.com/modelpath-dev/Facematch/issues?q=is%3Aissue%20is%3Aopen%20no%3Aassignee%20label%3A%22good%20first%20issue%22), check the latest comments and leave a note before you start. Branch from `stage` and target your PR there. The [contributor guide](CONTRIBUTING.md) maps each part of the pipeline to the code and tests.

[Report a bug](https://github.com/modelpath-dev/Facematch/issues/new/choose) · [Security](SECURITY.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [License and credits](NOTICE.md)
