import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import src.input_handlers as handlers


class WritingFakeS3Client:
    """Records download requests and writes the S3 key to the destination path."""

    def __init__(self):
        self.downloads = []

    def download_file(self, bucket, key, local_path) -> None:
        self.downloads.append((bucket, key))
        Path(local_path).write_text(key, encoding="utf-8")


class JsonCacheIsolationTest(unittest.TestCase):
    def test_same_filename_cache_is_isolated_by_role_and_category(self):
        repo_root = Path(__file__).resolve().parents[1]
        sample = json.loads(
            (repo_root / "examples" / "manifest.json").read_text(encoding="utf-8")
        )
        manifest = {
            "comparison_matrix": sample["comparison_matrix"],
            "applicants": [
                {
                    "key": "applicant",
                    "documents": [
                        {
                            "file_path": "s3://example-bucket/a/blocked.jpg",
                            "document_class": "id",
                            "original_filename": "blocked.jpg",
                        },
                        {
                            "file_path": "s3://example-bucket/a/id.jpg",
                            "document_class": "id",
                            "original_filename": "id.jpg",
                        },
                        {
                            "file_path": "s3://example-bucket/a/selfie/id.jpg",
                            "document_class": "selfie",
                            "original_filename": "id.jpg",
                        },
                    ],
                },
                {
                    "key": "co_applicant_1",
                    "documents": [
                        {
                            "file_path": "s3://example-bucket/b/id.jpg",
                            "document_class": "id",
                            "original_filename": "id.jpg",
                        },
                    ],
                },
            ],
        }

        fake_client = WritingFakeS3Client()
        boto3_mock = Mock()
        boto3_mock.client.return_value = fake_client

        handler_module = "src.input_handlers.json_handler"
        previous_module = sys.modules.pop(handler_module, None)
        try:
            with TemporaryDirectory() as root, patch.dict(
                sys.modules, {"boto3": boto3_mock, "dotenv": Mock()}
            ), patch.object(handlers, "json_handler", None, create=True):
                from src.input_handlers.json_handler import JsonInputHandler

                root_path = Path(root)
                manifest_path = root_path / "manifest.json"
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

                dataset_dir = root_path / "dataset"
                cached_path = dataset_dir / "applicant" / "primary" / "id.jpg"
                cached_path.parent.mkdir(parents=True, exist_ok=True)
                cached_path.write_text("cached", encoding="utf-8")
                blocked_dir = cached_path.parent / "blocked.jpg"
                blocked_dir.mkdir()

                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    people = {
                        person.role: person
                        for person in JsonInputHandler(str(manifest_path)).get_applicants()
                    }

                self.assertIn(
                    "Skipping document because the cache entry is a directory.",
                    stdout.getvalue(),
                )
                self.assertNotIn("blocked.jpg", stdout.getvalue())

                self.assertTrue(
                    blocked_dir.is_dir(),
                    "Expected directory at blocked cache path to remain intact.",
                )

                self.assertEqual(
                    sorted(people),
                    ["Applicant", "CoApplicant1"],
                    "Expected exactly Applicant and CoApplicant1 roles.",
                )

                applicant = people["Applicant"]
                co_applicant = people["CoApplicant1"]
                self.assertEqual(
                    len(applicant.primary_docs),
                    1,
                    "Expected exactly one Applicant primary document.",
                )
                self.assertEqual(
                    len(applicant.comparison_docs),
                    1,
                    "Expected exactly one Applicant comparison document.",
                )
                self.assertEqual(
                    len(co_applicant.primary_docs),
                    1,
                    "Expected exactly one CoApplicant1 primary document.",
                )
                self.assertEqual(
                    co_applicant.comparison_docs,
                    [],
                    "Expected no CoApplicant1 comparison documents.",
                )

                expected_applicant_primary = dataset_dir / "applicant" / "primary" / "id.jpg"
                expected_applicant_compare = dataset_dir / "applicant" / "compare_with" / "id.jpg"
                expected_co_applicant_primary = dataset_dir / "coapplicant1" / "primary" / "id.jpg"

                actual_applicant_primary = Path(applicant.primary_docs[0].file_path)
                actual_applicant_compare = Path(applicant.comparison_docs[0].file_path)
                actual_co_applicant_primary = Path(co_applicant.primary_docs[0].file_path)

                actual_paths = [
                    actual_applicant_primary,
                    actual_applicant_compare,
                    actual_co_applicant_primary,
                ]
                self.assertEqual(
                    len(set(actual_paths)),
                    3,
                    "All three document cache paths must be distinct.",
                )
                self.assertEqual(actual_applicant_primary, expected_applicant_primary)
                self.assertEqual(actual_applicant_compare, expected_applicant_compare)
                self.assertEqual(actual_co_applicant_primary, expected_co_applicant_primary)

                self.assertEqual(
                    [
                        applicant.primary_docs[0].original_filename,
                        applicant.comparison_docs[0].original_filename,
                        co_applicant.primary_docs[0].original_filename,
                    ],
                    ["id.jpg", "id.jpg", "id.jpg"],
                )
                self.assertEqual(
                    [
                        applicant.primary_docs[0].doc_class,
                        applicant.comparison_docs[0].doc_class,
                        co_applicant.primary_docs[0].doc_class,
                    ],
                    ["id", "selfie", "id"],
                )

                self.assertEqual(
                    actual_applicant_primary.read_text(encoding="utf-8"),
                    "cached",
                    "Pre-existing cached file must not be overwritten.",
                )
                self.assertEqual(
                    actual_applicant_compare.read_text(encoding="utf-8"),
                    "a/selfie/id.jpg",
                    "Applicant comparison file should contain its downloaded S3 key.",
                )
                self.assertEqual(
                    actual_co_applicant_primary.read_text(encoding="utf-8"),
                    "b/id.jpg",
                    "CoApplicant1 primary file should contain its downloaded S3 key.",
                )
        finally:
            sys.modules.pop(handler_module, None)
            if previous_module is not None:
                sys.modules[handler_module] = previous_module

        self.assertEqual(
            fake_client.downloads,
            [
                ("example-bucket", "a/selfie/id.jpg"),
                ("example-bucket", "b/id.jpg"),
            ],
            "Only the two uncached objects should be downloaded from example-bucket.",
        )


if __name__ == "__main__":
    unittest.main()
