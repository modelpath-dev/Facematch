# Contributing to Facematch

Pick an [unassigned starter issue](https://github.com/modelpath-dev/Facematch/issues?q=is%3Aissue%20is%3Aopen%20no%3Aassignee%20label%3A%22good%20first%20issue%22) and leave a comment before starting. Check the latest replies in case someone just picked it up.

## Run the tests

Fork the repository. In a clone of your fork, start from the project's `stage` branch.

```sh
git remote add upstream https://github.com/modelpath-dev/Facematch.git
git fetch upstream
git switch -c my-fix upstream/stage
python3 -m unittest discover -s tests -v
```

If you already have an `upstream` remote, skip the first command. The tests use the Python standard library. CI runs them on Python 3.11.

The folder tests create empty files in a temporary directory. They exercise document routing without DeepFace, TensorFlow, AWS credentials or photos. For a new case, see `tests/test_folder_handler.py`.

Use synthetic fixtures. Keep real faces, identity documents, embeddings, private storage paths and credentials out of commits, screenshots and issues.

## Open a pull request

Target `stage`. Describe what you saw and how you tested the change. For a bug fix, include a test that fails before the fix. Maintainers promote reviewed changes from `stage` to `main` in a separate PR.
