# Inputs and results

[Run the folder demo](../README.md#try-the-demo) with empty files first. For face comparison, install the [runtime dependencies](../README.md#install) and activate your virtual environment.

## Ordering

Folder mode sorts role folder names, and the filenames inside each document folder, by their original strings. The comparison is case-sensitive and character by character, not numeric, so `Cover.jpg` comes before `page-10.jpg`, which comes before `page-2.jpg`. To get numeric order for a numbered series, pad the numbers to the same width: `page-02.jpg` sorts before `page-10.jpg`.

JSON mode instead preserves the order you supply: mapped people and their documents stay in manifest order within each category. That describes the input readers; the final report groups roles separately.

## S3 input

Before configuring AWS, run this offline check from the repository root with Python 3.11:

```sh
python3 -S -m unittest discover -s tests -p test_json_handler.py -k pairs_primary_and_comparison_docs -v
```

A successful run reports one test and ends with `OK`. The [test](../tests/test_json_handler.py) runs the JSON reader against a temporary copy of the sample using a fake S3 client and checks exactly four download requests: `id.jpg` and `selfie.jpg` for `Applicant`, and `co-applicant-id.jpg` and `co-applicant-selfie.jpg` for `CoApplicant1`. No packages, AWS credentials or photos are needed. Actual downloads and face matching are outside this check.

Copy [the sample manifest](../examples/manifest.json) to a fresh, private working directory **outside the checkout**. Replace the example object URLs with paths you are authorized to read. The sample lists two files for each person: `id.jpg` and `selfie.jpg` for `applicant`, and `co-applicant-id.jpg` and `co-applicant-selfie.jpg` for `co_applicant_1`. Set up AWS credentials through your local AWS configuration. The handler uses `AWS_REGION` and defaults to `ap-south-1`.

```sh
python main.py --mode json --input /path/to/case/manifest.json --output /path/to/case/result.json
```

The manifest uses two arrays.

| Array | What goes in it |
| --- | --- |
| `comparison_matrix` | A `role`, one `primary` class and a list of `compare_with` classes |
| `applicants` | A person `key` and a list of `documents`. Each document has a `document_class`, an S3 `file_path` and an `original_filename`. |

The key `applicant` maps to the role `Applicant`. Only one primary applicant is allowed per report; multiple entries mapping to that role cause the CLI to exit nonzero without creating or overwriting the report. For an additional person, pair `co_applicant_1` with `CoApplicant1` in the matrix. Class names must match the configured strings exactly. A missing or non-array `compare_with` value selects no comparison classes for that role. Unmapped people and unrelated document classes are skipped.

Downloads stay in `dataset/` beside the manifest. The handler reuses an existing file with the same basename within a role and category. Use distinct filenames and a fresh working directory per case. Check the log for skipped or failed downloads.

## Example report

This illustrative fragment shows the shape of one local comparison. All filenames and scores are made up.

```json
{
  "status": "success",
  "applicant": {
    "role": "applicant",
    "primary_faces_detected": 1,
    "comparisons": [
      {
        "document_class": "compare_with",
        "filename": "photo.jpg",
        "file_path": "documents/applicant/compare_with/photo.jpg",
        "faces_found": 1,
        "is_match": true,
        "confidence": 0.72,
        "distance": 0.28,
        "rotation_angle": 0,
        "details": "Comparison complete"
      }
    ]
  },
  "co_applicants": []
}
```

The [analyzer](../src/face_engine/analyzer.py) compares cosine distance with a default threshold of `0.60` using a strict less-than check. Lower thresholds are stricter. The [engine](../src/core/engine.py) rounds the displayed distance and similarity to four decimal places after comparison. It can try rotated inputs.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `Error: No applicants found in documents. Check your role folders.` | The folder passed to `--input` has no role folders in it, so there is nobody to process and no report is written. This is what an empty folder produces. Create `documents/applicant/primary/` and `documents/applicant/compare_with/`, put synthetic test files in them, then run `python main.py --mode folder --input documents --output output.json` from the Python 3.11 environment in the README. Remove private paths and credentials from any log you share. |
| The report has no applicant | Confirm the role directory is named `applicant` or check the exact matrix role for JSON input. |
| No comparison rows | Check `compare_with/`, document class names and any skipped downloads. |
| `Skipping document because the cache entry is a directory.` | In JSON mode a folder occupies the expected cached file location, for example `dataset/applicant/primary/blocked.jpg/` beside the manifest. The reader skips that document and continues with other documents. The message omits the private path. Retry from a fresh, private working directory per case as described in [S3 input](#s3-input); no need to delete the existing folder. |
| No reference face | Verify the page is legible and the referenced files were extracted. The default minimum face size is 30 pixels. |
| `Error extracting from Excel` in the console and `No human faces detected` in a comparison row | A damaged workbook is one possible cause: extraction can yield no images, so a row with no faces does not necessarily mean a usable image was scanned. Later documents can still be processed. Check the console, open or re-export a valid `.xlsx` or `.xlsm` containing an embedded JPEG or PNG, and retry. Keep personal documents and paths private. The [offline regression test](../tests/test_document_extractor_excel.py) checks extraction and recovery without a face model. |
| Missing PDF pages or `Error extracting from PDF` in the console | For a **comparison PDF**, conversion that fails before page one can report `details: No human faces detected`, `faces_found: 0` and `is_match: false`. If page one supplied one face but saving page two fails, the report instead has `details: Error processing document`, `faces_found: 1` and `is_match: false`. Faces collected from a partial document are not matched, and the engine can continue to later comparisons. Check that the PDF opens, Poppler is installed and `pdftoppm` is on the path, and extracted pages can be written. See the [offline PDF tests](../tests/test_document_extractor_pdf.py) and [comparison error tests](../tests/test_engine_comparison_errors.py). |
| Critical error during processing | Check stderr. The CLI exits nonzero without writing a report or changing an existing one. |
| Fewer results than expected in a successful report | Check each role and document for skipped inputs or comparison failures. |

### Folder names and report roles

In folder mode, the [folder reader](../src/input_handlers/folder_handler.py) yields every non-hidden top-level directory using its folder name as the role. The [CLI](../main.py) then lowercases that role name and only includes folders named `applicant` (placed in `applicant`) or containing `applicant` with another suffix/prefix such as `co-applicant` or `coapplicant1` (placed in `co_applicants`). Any other folder name — for example `customer/` — still appears in the reader output, but is dropped when building the JSON report.

Example layout using fictional filenames:

```text
documents/
  applicant/
    primary/id.jpg
    compare_with/photo.jpg
  co-applicant/
    primary/co-id.jpg
    compare_with/co-photo.jpg
```

Depending on which top-level folders exist under `documents/`:

| Folders present | Result |
| --- | --- |
| `customer/` only | Exits nonzero with `Error: No applicant or co-applicant roles found in documents. Check that folder or role names use "applicant" or "co-applicant".` and leaves any existing output report unchanged. |
| `applicant/` and `customer/` | Exits `0` and writes a report containing `applicant`, while omitting `customer`. |
| `co-applicant/` only | Exits `0` and writes a successful report with `"applicant": null` and the entry inside `co_applicants`. |

Rename folders like `customer/` to `applicant/` or `co-applicant/` (or another name containing `applicant`, such as `co-applicant-1/`) so they appear in the report.

Keep working files and reports private. [Storage and cleanup](../SECURITY.md).
