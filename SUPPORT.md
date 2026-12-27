# Support

Thanks for using Facematch. If you need help, please check the documentation first and use empty files or synthetic fixtures when describing a problem.

## Before opening an issue

1. Read the setup and usage sections in `README.md`, the guides in the `docs` folder, and the [troubleshooting table](docs/inputs-and-results.md#troubleshooting) in the input guide.
2. Confirm that Python 3.11 or newer is installed, following the setup in the README, and that dependencies were installed in a virtual environment.
3. If PDF input fails, check that Poppler is installed and available on your `PATH`.
4. Run the demo with `python3 -S -m examples.folder_demo`. It creates temporary empty files, so there is no demo folder to browse. If the demo works, compare your input folders, manifest and file formats with the demo.
5. Search the existing issues to see whether the problem has already been reported.

## Opening an issue

Please include:

- The Facematch version or commit you ran.
- A short summary of the problem and what you expected to happen.
- Steps to reproduce it, using empty files or synthetic fixtures only.
- The exact command you ran, with private paths, bucket names and credentials removed.
- Your operating system, Python version, and whether you used local folders or an S3 manifest.
- Relevant error messages or log output, with secrets and personal data removed.

Please do not upload real identity documents, private photos, biometric data or other sensitive files to a public issue. Use empty files or synthetic fixtures only in public reports.

## Security problems

Do not report security vulnerabilities in a public issue. Follow the guidance in `SECURITY.md` instead.
