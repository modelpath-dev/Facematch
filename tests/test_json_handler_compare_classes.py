import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import src.input_handlers as handlers


class FakeS3Client:
    """Records download requests instead of contacting S3."""

    def __init__(self):
        self.downloads = []

    def download_file(self, bucket, key, local_path) -> None:
        self.downloads.append((bucket, key))
        return None


class CompareWithClassesTest(unittest.TestCase):
    def test_non_string_compare_with_members_are_skipped(self):
        sample_path = Path(__file__).resolve().parents[1] / "examples" / "manifest.json"
        sample_before = sample_path.read_bytes()
        manifest = json.loads(sample_before)
        # A nested list and a nested object sit beside a valid class name.
        manifest["comparison_matrix"][0]["compare_with"] = [["id"], "selfie"]
        manifest["comparison_matrix"][1]["compare_with"] = [{"name": "id"}, "selfie"]

        fake_client = FakeS3Client()
        boto3_mock = Mock()
        boto3_mock.client.return_value = fake_client

        handler_module = "src.input_handlers.json_handler"
        previous_module = sys.modules.pop(handler_module, None)
        try:
            with TemporaryDirectory() as root, patch.dict(
                sys.modules, {"boto3": boto3_mock, "dotenv": Mock()}
            ), patch.object(handlers, "json_handler", None, create=True):
                from src.input_handlers.json_handler import JsonInputHandler

                case_path = Path(root) / "case.json"
                case_path.write_text(json.dumps(manifest), encoding="utf-8")
                with contextlib.redirect_stdout(io.StringIO()):
                    people = {
                        person.role: person
                        for person in JsonInputHandler(str(case_path)).get_applicants()
                    }
        finally:
            sys.modules.pop(handler_module, None)
            if previous_module is not None:
                sys.modules[handler_module] = previous_module

        self.assertEqual(sorted(people), ["Applicant", "CoApplicant1"])
        applicant = people["Applicant"]
        self.assertEqual(
            [doc.original_filename for doc in applicant.primary_docs], ["id.jpg"]
        )
        self.assertEqual(
            [doc.original_filename for doc in applicant.comparison_docs],
            ["selfie.jpg"],
        )
        co_applicant = people["CoApplicant1"]
        self.assertEqual(
            [doc.original_filename for doc in co_applicant.primary_docs],
            ["co-applicant-id.jpg"],
        )
        self.assertEqual(
            [doc.original_filename for doc in co_applicant.comparison_docs],
            ["co-applicant-selfie.jpg"],
        )
        self.assertEqual(
            fake_client.downloads,
            [
                ("example-bucket", "demo/id.jpg"),
                ("example-bucket", "demo/selfie.jpg"),
                ("example-bucket", "demo/co-applicant-id.jpg"),
                ("example-bucket", "demo/co-applicant-selfie.jpg"),
            ],
        )
        self.assertEqual(sample_path.read_bytes(), sample_before)


if __name__ == "__main__":
    unittest.main()
