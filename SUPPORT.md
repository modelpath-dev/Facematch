# Support

Thanks for using Facematch. If you need help, please check the documentation first and use synthetic or consented example files when describing a problem.

## Before opening an issue

1. Read the setup, usage, and troubleshooting sections in `README.md`, plus the guides in the `docs` folder.
2. Confirm that Python 3.10 or newer is installed and that dependencies were installed in a virtual environment.
3. If PDF input fails, check that Poppler is installed and available on your `PATH`.
4. Try the demo data in `examples/demo`. If the demo works, compare your input folders, manifest, and file formats with the demo.
5. Search the existing issues to see whether the problem has already been reported.

## Opening an issue

Please include:

- A short summary of the problem and what you expected to happen.
- Steps to reproduce it, using synthetic or consented example files where possible.
- The exact command you ran, with private paths, bucket names, and credentials removed.
- Your operating system, Python version, and whether you used local folders or an S3 manifest.
- Relevant error messages or log output, with secrets and personal data removed.

Please do not upload real identity documents, private photos, biometric data, or other sensitive files to a public issue.

## Security problems

Do not report security vulnerabilities in a public issue. Follow the guidance in `SECURITY.md` instead.
