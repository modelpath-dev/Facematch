# Facematch FAQ

## What does Facematch do?

Facematch is a Python command line tool that compares faces across photos, PDFs and Excel files. It uses DeepFace, ArcFace and OpenCV, reads a local folder or an S3 manifest, and writes a JSON report for each case.

## What do I need before I start?

You need Python 3.10 or newer. Clone the repository, then install the dependencies with `pip install -r requirements.txt`.

## How do I run a first check?

Run the bundled example first:

```bash
python main.py --input examples --output output.json
```

Then open `output.json` and check the verdict and confidence values before you use your own files.

## What do the verdicts mean?

A `match` verdict means the compared faces passed the configured threshold. A `review` verdict means the result needs a human check. A `mismatch` verdict means the faces did not pass the threshold. See [Inputs and results](inputs-and-results.md) for the full output format.

## Can I change how strict the matching is?

Yes. Use the `--threshold` option to set a stricter or looser cut off, then rerun the same case and compare the JSON reports. Keep the threshold you used with the report so the result can be reproduced.

## Can Facematch read files from S3?

Yes. Facematch can read an S3 manifest as well as a local folder. Check the README for the manifest format and make sure the credentials you use can read the listed objects.

## Is a match proof of identity?

No. Facematch is a screening aid, not proof of identity. A person should review `review` results and any result that will affect a real decision.

## What should I include in a bug report?

Include your Python version, the command you ran, the exit code, the full error message and a small example that reproduces the problem. Remove personal photos and identity documents before you share anything. For support routes, see [SUPPORT.md](../SUPPORT.md).
