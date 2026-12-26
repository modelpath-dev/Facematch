# Contributing to Facematch

[Unassigned first issues](https://github.com/modelpath-dev/Facematch/issues?q=is%3Aissue%20is%3Aopen%20no%3Aassignee%20label%3A%22good%20first%20issue%22) · [More ways to help](https://github.com/modelpath-dev/Facematch/issues?q=is%3Aissue%20is%3Aopen%20no%3Aassignee%20label%3A%22help%20wanted%22) · [Ask a question](https://github.com/modelpath-dev/Facematch/discussions)

You can run the Python tests on a CPU with only Python 3.11. You won't need photos, AWS credentials or DeepFace.

If you’ve found Facematch useful, you can also [star the repository](https://github.com/modelpath-dev/Facematch) to help others find it.

## Pick a task

Read the issue and the most recent comments. Leave a short note describing what you plan to check. If someone already has a fix in progress, offer a test case or pick another issue.

A useful contribution can be as small as a folder layout that reproduces a skipped document or a clearer setup instruction. For a larger change, discuss the behavior first.

## Start from stage

[Fork the repository](https://github.com/modelpath-dev/Facematch/fork). In the commands below, replace `YOUR_USERNAME` with your GitHub login. This also works if your fork only copied `main`.

```sh
git clone https://github.com/YOUR_USERNAME/Facematch.git
cd Facematch
git remote add upstream https://github.com/modelpath-dev/Facematch.git
git fetch upstream stage
git switch -c my-fix upstream/stage
python3 -m examples.folder_demo
python3 -m unittest discover -s tests -v
```

If you already have a clone, check `git remote -v` and reuse your existing upstream remote.

## Where to start

| Change | Source | First check |
| --- | --- | --- |
| CLI arguments | [main.py](main.py) | [CLI path tests](tests/test_cli_input_validation.py) and [help test](tests/test_cli_help.py) |
| Role and document routing | [Folder reader](src/input_handlers/folder_handler.py) | [Folder tests](tests/test_folder_handler.py) |
| S3 manifest | [JSON reader](src/input_handlers/json_handler.py) | [Sample manifest](examples/manifest.json) with a fake S3 client |
| Report fields | [Verification engine](src/core/engine.py) | [Example result](docs/inputs-and-results.md#example-report) |

For a CLI change, try `python3 -S main.py --help` to catch accidental imports of third-party packages. For folder tests use `tempfile.TemporaryDirectory` and `Path.touch()`. Full comparison requires the [runtime setup](README.md#install).

## Open your pull request

1. Keep the change focused. For a bug, add a test that fails before the fix and passes afterwards.
2. Run the tests above, update any affected example and inspect `git diff` and `git status` for private files.
3. Commit your changes and push your branch with `git push -u origin my-fix`.
4. On GitHub choose **Facematch → stage** as the base. Link the issue, summarize the result and list what you tested. Maintainers promote reviewed changes to `main` separately.

Use empty files, invented names and synthetic fixtures. Omit real faces, IDs, embeddings, storage paths, S3 URLs and credentials. Submit only work you can share under the [MIT license](LICENSE). See the [code of conduct](CODE_OF_CONDUCT.md) and [private reporting instructions](SECURITY.md).
