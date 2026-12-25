# Security and privacy

[Report a vulnerability privately on GitHub](https://github.com/modelpath-dev/Facematch/security/advisories/new). Include the affected commit, your operating system, the impact and minimal steps using synthetic data. Keep sensitive details out of public issues and discussions.

For ordinary setup problems and incorrect results, [file a bug](https://github.com/modelpath-dev/Facematch/issues/new/choose). Use empty files, invented names and synthetic fixtures. Omit real faces, IDs, embeddings, storage paths, S3 URLs and credentials.

## Handling documents

- Use authorized inputs on a private machine. Keep working directories, reports, logs and credentials outside the checkout. The report can contain filenames, paths and similarity values.
- JSON mode downloads S3 objects to `dataset/` beside the manifest. Use read access limited to the required objects and a fresh directory per case.
- Extracted PDF pages and workbook media can remain in `face_verification_extracts` under the operating system's temporary directory. On macOS or Linux, set `TMPDIR` to a private per-run directory before starting. Review and remove your own temporary files, downloads and reports according to your retention requirements.
- Review scores and failed extractions with a human. Do not rely on a face match alone to establish someone's identity or eligibility.
