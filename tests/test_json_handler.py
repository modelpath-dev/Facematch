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


class JsonInputHandlerTest(unittest.TestCase):
    def test_get_applicants_pairs_primary_and_comparison_docs(self):
        repo_root = Path(__file__).resolve().parents[1]
        manifest = json.loads(
            (repo_root / "examples" / "manifest.json").read_text(encoding="utf-8")
        )
        # A malformed S3 URL should be skipped without stopping the reader.
        manifest["applicants"][0]["documents"].insert(0, {
                "document_class": "id",
            "file_path": "s3://[example-bucket/demo/bad-marker.jpg",
            "original_filename": "bad-marker.jpg",
        })
        # Non-object comparison_matrix entries should be skipped without stopping the reader.
        manifest["comparison_matrix"].insert(1, None)
        manifest["comparison_matrix"].insert(2, "invalid")
        # Non-object document entries should be skipped without stopping the reader.
        manifest["applicants"][0]["documents"].insert(1, None)
        manifest["applicants"][0]["documents"].insert(2, "invalid-doc-entry")
        manifest["applicants"][0]["documents"].insert(
            0,
            {
                "document_class": ["selfie"],
                "file_path": "s3://example-bucket/demo/skip-list.jpg",
                "original_filename": "skip-list.jpg",
            },
        )
        manifest["applicants"][1]["documents"].insert(
            0,
            {
                "document_class": {"name": "id"},
                "file_path": "s3://example-bucket/demo/skip-dict.jpg",
                "original_filename": "skip-dict.jpg",
            },
        )
        # Non-S3 URLs and paths with an empty bucket or no filename should be skipped, not downloaded.
        manifest["applicants"][0]["documents"].insert(
            0,
            {
                "document_class": "id",
                "file_path": "https://example.invalid/demo/skip.jpg",
                "original_filename": "skip.jpg",
            },
        )
        manifest["applicants"][0]["documents"].insert(
            0,
            {
                "document_class": "id",
                "file_path": "s3:///demo/extra.jpg",
                "original_filename": "extra.jpg",
            },
        )
        manifest["applicants"][0]["documents"].extend(
            [
                {
                    "file_path": "s3://example-bucket/private-marker-xyz/",
                    "document_class": "id",
                    "original_filename": "",
                },
                {
                    "file_path": "s3://example-bucket",
                    "document_class": "selfie",
                    "original_filename": "",
                },
            ]
        )
        # An unrelated document class should be skipped by the reader.
        manifest["applicants"][0]["documents"].append(
            {
                "file_path": "s3://example-bucket/demo/note.txt",
                "document_class": "note",
                "original_filename": "note.txt",
            }
        )

        fake_client = FakeS3Client()
        boto3_mock = Mock()
        boto3_mock.client.return_value = fake_client

        # Keep the imports inside the mock context so the test runs with
        # python3 -S and needs no boto3, dotenv, credentials or network.
        # Restore any previously imported handler module afterwards so
        # other tests are not left with the mocked dependencies.
        handler_module = "src.input_handlers.json_handler"
        previous_module = sys.modules.pop(handler_module, None)
        try:
            with TemporaryDirectory() as root, patch.dict(
                sys.modules, {"boto3": boto3_mock, "dotenv": Mock()}
            ), patch.object(handlers, "json_handler", None, create=True):
                from src.input_handlers.json_handler import JsonInputHandler

                case_path = Path(root) / "case.json"
                case_path.write_text(json.dumps(manifest), encoding="utf-8")

                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    people = {
                        person.role: person
                        for person in JsonInputHandler(str(case_path)).get_applicants()
                    }
        finally:
            sys.modules.pop(handler_module, None)
            if previous_module is not None:
                sys.modules[handler_module] = previous_module

        # The skip message must not leak the manifest path.
        self.assertIn("Skipping document with non-S3 URL.", output.getvalue())
        self.assertNotIn("skip.jpg", output.getvalue())
        self.assertIn("Skipping document with no bucket.", output.getvalue())
        self.assertNotIn("extra.jpg", output.getvalue())
        self.assertIn("Skipping document with no filename.", output.getvalue())
        self.assertNotIn("private-marker-xyz", output.getvalue())
        self.assertIn("Skipping document with malformed S3 URL.", output.getvalue())
        self.assertNotIn("bad-marker", output.getvalue())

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

        # Only the four expected files are requested; the note is skipped.
        self.assertEqual(
            fake_client.downloads,
            [
                ("example-bucket", "demo/id.jpg"),
                ("example-bucket", "demo/selfie.jpg"),
                ("example-bucket", "demo/co-applicant-id.jpg"),
                ("example-bucket", "demo/co-applicant-selfie.jpg"),
            ],
        )


    def test_get_applicants_continues_after_one_s3_download_failure(self):
        repo_root = Path(__file__).resolve().parents[1]
        manifest = json.loads(
            (repo_root / "examples" / "manifest.json").read_text(encoding="utf-8")
        )

        class FailingFakeS3Client(FakeS3Client):
            def download_file(self, bucket, key, local_path) -> None:
                super().download_file(bucket, key, local_path)
                if key == "demo/id.jpg":
                    raise OSError("simulated S3 download failure")

        fake_client = FailingFakeS3Client()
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
        self.assertEqual(applicant.primary_docs, [])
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

    def test_get_applicants_skips_list_file_path(self):
        self._assert_skips_non_string_file_path(["s3://example-bucket/demo/id.jpg"])

    def test_get_applicants_skips_object_file_path(self):
        self._assert_skips_non_string_file_path({"url": "s3://example-bucket/demo/id.jpg"})

    def _assert_skips_non_string_file_path(self, file_path):
        sample_path = Path(__file__).resolve().parents[1] / "examples" / "manifest.json"
        manifest = json.loads(sample_path.read_text(encoding="utf-8"))
        manifest["applicants"][0]["documents"][0]["file_path"] = file_path

        fake_client = FakeS3Client()
        boto3_mock = Mock()
        boto3_mock.client.return_value = fake_client
        with TemporaryDirectory() as root, patch.dict(
            sys.modules, {"boto3": boto3_mock, "dotenv": Mock()}
        ), patch.object(handlers, "json_handler", None, create=True):
            sys.modules.pop("src.input_handlers.json_handler", None)
            from src.input_handlers.json_handler import JsonInputHandler

            case_path = Path(root) / "case.json"
            case_path.write_text(json.dumps(manifest), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                people = list(JsonInputHandler(str(case_path)).get_applicants())

        self.assertEqual(
            [(p.role, len(p.primary_docs), len(p.comparison_docs)) for p in people],
            [("Applicant", 0, 1), ("CoApplicant1", 1, 1)],
        )
        self.assertEqual(
            fake_client.downloads,
            [
                ("example-bucket", "demo/selfie.jpg"),
                ("example-bucket", "demo/co-applicant-id.jpg"),
                ("example-bucket", "demo/co-applicant-selfie.jpg"),
            ],
        )

    def test_get_applicants_preserves_manifest_order(self):
        repo_root = Path(__file__).resolve().parents[1]
        manifest = json.loads(
            (repo_root / "examples" / "manifest.json").read_text(encoding="utf-8")
        )
        manifest["applicants"].reverse()
        documents = manifest["applicants"][1]["documents"]
        for name, category in (("z-id.jpg", "id"), ("z-selfie.jpg", "selfie")):
            documents.insert(0, {
                "file_path": f"s3://example-bucket/demo/{name}",
                "document_class": category,
                "original_filename": name,
            })

        with TemporaryDirectory() as root, patch.dict(
            sys.modules, {"boto3": Mock(), "dotenv": Mock()}
        ), patch.object(handlers, "json_handler", None, create=True):
            sys.modules.pop("src.input_handlers.json_handler", None)
            from src.input_handlers.json_handler import JsonInputHandler

            case_path = Path(root) / "case.json"
            case_path.write_text(json.dumps(manifest), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                people = list(JsonInputHandler(str(case_path)).get_applicants())

        self.assertEqual([p.role for p in people], ["CoApplicant1", "Applicant"])
        self.assertEqual(
            [d.original_filename for d in people[1].primary_docs], ["z-id.jpg", "id.jpg"]
        )
        self.assertEqual(
            [d.original_filename for d in people[1].comparison_docs],
            ["z-selfie.jpg", "selfie.jpg"],
        )

    def test_get_applicants_matches_person_keys_case_insensitively(self):
        repo_root = Path(__file__).resolve().parents[1]
        manifest = json.loads(
            (repo_root / "examples" / "manifest.json").read_text(encoding="utf-8")
        )
        manifest["applicants"][0]["key"] = "APPLICANT"
        manifest["applicants"][1]["key"] = "CO_APPLICANT_1"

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


    def test_get_applicants_maps_co_applicant_number_with_suffix(self):
        repo_root = Path(__file__).resolve().parents[1]
        manifest = json.loads(
            (repo_root / "examples" / "manifest.json").read_text(encoding="utf-8")
        )
        manifest["comparison_matrix"][1]["role"] = "CoApplicant2"
        manifest["applicants"][1]["key"] = "co_applicant_2_name"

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

        self.assertEqual(sorted(people), ["Applicant", "CoApplicant2"])

        applicant = people["Applicant"]
        self.assertEqual(
            [doc.original_filename for doc in applicant.primary_docs], ["id.jpg"]
        )
        self.assertEqual(
            [doc.original_filename for doc in applicant.comparison_docs],
            ["selfie.jpg"],
        )

        co_applicant = people["CoApplicant2"]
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

    def test_get_applicants_skips_non_string_person_keys(self):
        repo_root = Path(__file__).resolve().parents[1]
        sample_path = repo_root / "examples" / "manifest.json"
        sample_before = sample_path.read_bytes()
        sample = json.loads(sample_before.decode("utf-8"))
        manifest = {
            "comparison_matrix": sample["comparison_matrix"],
            "applicants": [
                {
                    "key": None,
                    "documents": [
                        {
                            "file_path": "s3://example-bucket/demo/null-id.jpg",
                            "document_class": "id",
                            "original_filename": "null-id.jpg",
                        }
                    ],
                },
                {
                    "key": 123,
                    "documents": [
                        {
                            "file_path": "s3://example-bucket/demo/numeric-id.jpg",
                            "document_class": "id",
                            "original_filename": "numeric-id.jpg",
                        }
                    ],
                },
                sample["applicants"][1],
            ],
        }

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
                    people = list(
                        JsonInputHandler(str(case_path)).get_applicants()
                    )
        finally:
            sys.modules.pop(handler_module, None)
            if previous_module is not None:
                sys.modules[handler_module] = previous_module

        self.assertEqual([person.role for person in people], ["CoApplicant1"])
        co_applicant = people[0]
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
                ("example-bucket", "demo/co-applicant-id.jpg"),
                ("example-bucket", "demo/co-applicant-selfie.jpg"),
            ],
        )
        self.assertEqual(sample_path.read_bytes(), sample_before)


    def test_get_applicants_skips_non_object_entries(self):
        repo_root = Path(__file__).resolve().parents[1]
        sample_path = repo_root / "examples" / "manifest.json"
        sample_before = sample_path.read_bytes()
        sample = json.loads(sample_before.decode("utf-8"))
        for placeholder in (None, 123, "placeholder", []):
            with self.subTest(placeholder=placeholder):
                manifest = {
                    "comparison_matrix": sample["comparison_matrix"],
                    "applicants": [
                        sample["applicants"][0],
                        placeholder,
                        sample["applicants"][1],
                    ],
                }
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
                            people = list(JsonInputHandler(str(case_path)).get_applicants())
                finally:
                    sys.modules.pop(handler_module, None)
                    if previous_module is not None:
                        sys.modules[handler_module] = previous_module

                self.assertEqual([person.role for person in people], ["Applicant", "CoApplicant1"])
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

    def test_non_list_documents_skips_first_person_and_reads_co_applicant(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        sample_path = repo_root / "examples" / "manifest.json"
        sample = json.loads(sample_path.read_text(encoding="utf-8"))
        for bad_documents in (None, 42):
            with self.subTest(bad_documents=bad_documents):
                first_person = dict(sample["applicants"][0], documents=bad_documents)
                co_applicant = dict(sample["applicants"][1])
                manifest = {
                    "comparison_matrix": sample["comparison_matrix"],
                    "applicants": [first_person, co_applicant],
                }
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
                            people = list(JsonInputHandler(str(case_path)).get_applicants())
                finally:
                    sys.modules.pop(handler_module, None)
                    if previous_module is not None:
                        sys.modules[handler_module] = previous_module

                self.assertEqual([person.role for person in people], ["Applicant", "CoApplicant1"])
                self.assertEqual(people[0].primary_docs, [])
                self.assertEqual(people[0].comparison_docs, [])
                self.assertEqual(len(people[1].primary_docs), 1)
                self.assertEqual(len(people[1].comparison_docs), 1)
                self.assertEqual(
                    fake_client.downloads,
                    [
                        ("example-bucket", "demo/co-applicant-id.jpg"),
                        ("example-bucket", "demo/co-applicant-selfie.jpg"),
                    ],
                )

    def test_get_applicants_skips_non_object_comparison_matrix_entries(self):
        repo_root = Path(__file__).resolve().parents[1]
        sample_path = repo_root / "examples" / "manifest.json"
        sample_before = sample_path.read_bytes()
        sample = json.loads(sample_before.decode("utf-8"))
        for placeholder in (None, 123, "invalid", []):
            with self.subTest(placeholder=placeholder):
                manifest = {
                    "comparison_matrix": [
                        placeholder,
                        sample["comparison_matrix"][0],
                        placeholder,
                        sample["comparison_matrix"][1],
                    ],
                    "applicants": sample["applicants"],
                }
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
                            people = list(JsonInputHandler(str(case_path)).get_applicants())
                finally:
                    sys.modules.pop(handler_module, None)
                    if previous_module is not None:
                        sys.modules[handler_module] = previous_module

                self.assertEqual([person.role for person in people], ["Applicant", "CoApplicant1"])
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

    def test_get_applicants_skips_comparison_rules_with_non_string_role(self):
        repo_root = Path(__file__).resolve().parents[1]
        sample_path = repo_root / "examples" / "manifest.json"
        sample_before = sample_path.read_bytes()
        sample = json.loads(sample_before.decode("utf-8"))
        cases = {
            "missing": {"primary": "id", "compare_with": ["selfie"]},
            "null": {"role": None, "primary": "id", "compare_with": ["selfie"]},
            "list": {"role": ["Applicant"], "primary": "id", "compare_with": ["selfie"]},
            "object": {
                "role": {"name": "Applicant"},
                "primary": "id",
                "compare_with": ["selfie"],
            },
        }
        for label, rule in cases.items():
            with self.subTest(role=label):
                manifest = {
                    "comparison_matrix": [rule, *sample["comparison_matrix"]],
                    "applicants": [
                        {"key": "unknown", "documents": []},
                        *sample["applicants"],
                    ],
                }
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
                            people = list(
                                JsonInputHandler(str(case_path)).get_applicants()
                            )
                finally:
                    sys.modules.pop(handler_module, None)
                    if previous_module is not None:
                        sys.modules[handler_module] = previous_module

                self.assertEqual([person.role for person in people], ["Applicant", "CoApplicant1"])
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

    def test_get_applicants_treats_non_list_compare_with_as_missing(self):
        repo_root = Path(__file__).resolve().parents[1]
        sample_path = repo_root / "examples" / "manifest.json"
        sample_before = sample_path.read_bytes()
        for invalid_compare_with in (None, "selfie", 42, False, {"s": True}):
            with self.subTest(compare_with=invalid_compare_with):
                manifest = json.loads(sample_before)
                manifest["comparison_matrix"][0]["compare_with"] = invalid_compare_with
                # A string value must not be interpreted as a set of characters.
                manifest["applicants"][0]["documents"].append(
                    {
                        "file_path": "s3://example-bucket/demo/unrelated.jpg",
                        "document_class": "s",
                        "original_filename": "unrelated.jpg",
                    }
                )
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
                            people = list(JsonInputHandler(str(case_path)).get_applicants())
                finally:
                    sys.modules.pop(handler_module, None)
                    if previous_module is not None:
                        sys.modules[handler_module] = previous_module

                self.assertEqual(
                    [(p.role, len(p.primary_docs), len(p.comparison_docs)) for p in people],
                    [("Applicant", 1, 0), ("CoApplicant1", 1, 1)],
                )
                self.assertEqual(
                    fake_client.downloads,
                    [
                        ("example-bucket", "demo/id.jpg"),
                        ("example-bucket", "demo/co-applicant-id.jpg"),
                        ("example-bucket", "demo/co-applicant-selfie.jpg"),
                    ],
                )
        self.assertEqual(sample_path.read_bytes(), sample_before)

    def test_non_list_comparison_matrix_still_raises_json_input_error(self):
        handler_module = "src.input_handlers.json_handler"
        previous_module = sys.modules.pop(handler_module, None)
        try:
            with TemporaryDirectory() as root, patch.dict(
                sys.modules, {"boto3": Mock(), "dotenv": Mock()}
            ), patch.object(handlers, "json_handler", None, create=True):
                from src.input_handlers.json_handler import JsonInputError, JsonInputHandler

                case_path = Path(root) / "case.json"
                case_path.write_text(
                    json.dumps({"comparison_matrix": None, "applicants": []}),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(JsonInputError, "comparison_matrix must be an array"):
                    JsonInputHandler(str(case_path))
        finally:
            sys.modules.pop(handler_module, None)
            if previous_module is not None:
                sys.modules[handler_module] = previous_module


if __name__ == "__main__":
    unittest.main()
