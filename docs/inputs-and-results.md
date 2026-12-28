# Inputs and results

[Run the folder demo](../README.md#try-the-demo) with empty files first. For face comparison, install the [runtime dependencies](../README.md#install) and activate your virtual environment.

## Ordering

Folder mode sorts role folder names, and the filenames inside each document folder, by their original strings. The comparison is case-sensitive and character by character, not numeric, so `Cover.jpg` comes before `page-10.jpg`, which comes before `page-2.jpg`. To get numeric order for a numbered series, pad the numbers to the same width: `page-02.jpg` sorts before `page-10.jpg`.

JSON mode instead preserves the order you supply: mapped people and their documents stay in manifest order within each category. That describes the input readers; the final report groups roles separately.

## S3 input

Copy [the sample manifest](../examples/manifest.json) to a fresh, private working directory **outside the checkout**. Replace the example object URLs with paths you are authorized to read. The sample lists two files for each person: `id.jpg` and `selfie.jpg` for `applicant`, and `co-applicant-id.jpg` and `co-applicant-selfie.jpg` for `co_applicant_1`. Set up AWS credentials through your local AWS configuration. The handler uses `AWS_REGION` and defaults to `ap-south-1`.

```sh
python main.py --mode json --input /path/to/case/manifest.json --output /path/to/case/result.json
```

The manifest uses two arrays.

| Array | What goes in it |
| --- | --- |
| `comparison_matrix` | A `role`, one `primary` class and a list of `compare_with` classes |
| `applicants` | A person `key` and a list of `documents`. Each document has a `document_class`, an S3 `file_path` and an `original_filename`. |

The key `applicant` maps to the role `Applicant`. For an additional person, pair `co_applicant_1` with `CoApplicant1` in the matrix. Class names must match the configured strings exactly. Unmapped people and unrelated document classes are skipped.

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
| No reference face | Verify the page is legible and the referenced files were extracted. The default minimum face size is 30 pixels. |
| Missing PDF pages | Check that Poppler is installed and `pdftoppm` is on the path. |
| Critical error during processing | Check stderr. The CLI exits nonzero without writing a report or changing an existing one. |
| Fewer results than expected in a successful report | Check each role and document for skipped inputs or comparison failures. |

Keep working files and reports private. [Storage and cleanup](../SECURITY.md).
