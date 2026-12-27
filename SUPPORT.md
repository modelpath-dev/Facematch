# Support

Facematch is maintained by volunteers. GitHub issues are the best place for reproducible bugs, documentation questions and feature requests.

## Before opening an issue

1. Check the [README](README.md) and [inputs and results guide](docs/inputs-and-results.md).
2. Try the folder demo, which needs no documents or faces:

   ```sh
   python3 -S -m examples.folder_demo
   ```

3. Search existing issues for the same message or behaviour.

## What to include

A useful report includes:

- The Facematch version or commit you ran.
- Your operating system and Python version.
- Whether the input was a local folder, a JSON manifest or S3 objects.
- The command you ran, with private paths and credentials removed.
- The complete error message or sanitised output, with secrets removed.
- The smallest synthetic fixture or input description that reproduces the problem.
- What you expected and what happened instead.

Do not attach real identity documents, face photographs, access tokens, signed URLs or other private material. Use synthetic fixtures and invented filenames.

## Security problems

Please do not open a public issue for a vulnerability. Use GitHub's “Private vulnerability reporting” feature for this repository, as described in [SECURITY.md](SECURITY.md). If that option is unavailable, open an issue asking for a private contact route, without including exploit details or private data.

## Pull requests

Read [CONTRIBUTING.md](CONTRIBUTING.md) before contributing. Open pull requests against `stage`, not `main`.

Support is best effort. There is no service level agreement, and maintainers may close reports that cannot be reproduced without private material.
