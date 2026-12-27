# Facematch FAQ

Short answers to common questions. For the full details, see the [README](../README.md) and the [inputs and results guide](inputs-and-results.md).

## How do I set Facematch up?

Use a Python 3.11 environment, as the README describes. From the repository root on macOS or Linux, run:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --help
```

For PDF support you also need Poppler. The README explains how to install it on each system.

## How do I run a first check?

If you just want to see which documents will be paired up, run the folder demo:

```sh
python3 -m examples.folder_demo
```

It prints filename pairs such as `applicant: id.pdf -> photo.jpg`. It processes no faces and produces no report.

For a real comparison, point the CLI at a folder laid out as the README describes:

```sh
python main.py --mode folder --input documents --output output.json
```

Both `--mode` and `--input` are required, so running `python main.py` on its own exits with a message asking for them. There is no `--threshold` option.

## How do I read the result?

The JSON report gives a result for each comparison document. The fields to check are `is_match`, `confidence`, `details`, `faces_found` and `primary_faces_detected`. There are no separate verdict labels. See the [example report](inputs-and-results.md#example-report) for the full shape.

Check `details` and the face counts before you use a score. A missing face can also produce `is_match: false`, so `false` on its own does not tell you what happened.

## My result says `is_match: false`. Did the comparison fail, or was a face missing?

Look at `details` first:

- `No human faces detected` means no faces were returned for the comparison document. Check `faces_found`, which will be `0`, and also check that the file could be read, as an unreadable file can end up with this same message.
- `No primary face available for comparison` means the reference side had no face to compare against. Check `primary_faces_detected` for the role.
- `Comparison failed (unknown error)` means something went wrong while processing, rather than a face simply being absent.
- `Comparison complete` means the comparison ran. Only then does `is_match: false` mean the best pair did not pass the configured threshold.

In the missing face and failure cases, `is_match` is `false` and `confidence` is `0.0`, so the score alone cannot tell them apart.

## Is a match proof of identity?

No. The `confidence` score is an uncalibrated cosine similarity, and a score alone cannot establish identity. Treat the report as one input to a human decision, not as the decision itself.

## What should I include if I ask for help?

Follow [SUPPORT.md](../SUPPORT.md). Share sanitised logs and synthetic examples only, with private paths and credentials removed. Please do not attach real documents or photos.
