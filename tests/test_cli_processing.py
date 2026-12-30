import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import src.input_handlers as handlers
from main import main


class ProcessingTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.folder / "result.json"
        self.engine = Mock()
        self.create_engine = Mock(return_value=self.engine)
        self.boto3 = Mock()
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        self.enterContext(redirect_stdout(self.stdout))
        self.enterContext(redirect_stderr(self.stderr))
        self.enterContext(patch.dict(sys.modules, {
            "src.core.engine": Mock(VerificationEngine=self.create_engine),
        }))
        self.enterContext(patch.object(sys, "argv", [
            "main.py", "--mode", "folder", "--input", str(self.folder),
            "--output", str(self.output),
        ]))
        self.add_role("applicant")

    def add_role(self, role):
        primary = self.folder / role / "primary"
        primary.mkdir(parents=True)
        (primary / "sample.jpg").touch()

    def run_json(self, applicants):
        manifest = self.folder / "case.json"
        manifest.write_text(json.dumps({
            "comparison_matrix": [{"role": "CoApplicant1"}],
            "applicants": applicants,
        }))
        self.run_manifest(manifest)

    def run_manifest(self, manifest):
        with patch.object(handlers, "json_handler", None, create=True), patch.dict(
            sys.modules, {"boto3": self.boto3, "dotenv": Mock()}
        ), patch.object(sys, "argv", [
            "main.py", "--mode", "json", "--input", str(manifest),
            "--output", str(self.output),
        ]):
            sys.modules.pop("src.input_handlers.json_handler", None)
            main()

    def test_utf8_bom_manifest_preserves_input_and_maps_co_applicant(self):
        manifest = self.folder / "case.json"
        manifest.write_text(json.dumps({
            "comparison_matrix": [{"role": "CoApplicant1"}],
            "applicants": [{"key": "co_applicant_1"}],
        }), encoding="utf-8-sig")
        original = manifest.read_bytes()
        self.engine.process_applicant.side_effect = lambda person: {
            "role": person.role, "comparisons": [],
        }

        self.run_manifest(manifest)

        report = json.loads(self.output.read_text())
        self.assertEqual(report["co_applicants"], [{"role": "CoApplicant1", "comparisons": []}])
        self.assertEqual(manifest.read_bytes(), original)

    def test_invalid_json_reports_location_before_processing(self):
        manifest = self.folder / "case.json"
        contents = b'{\n  "applicants": [}\n'
        manifest.write_bytes(contents)
        previous = b'{"previous": true}\n'
        self.output.write_bytes(previous)

        with self.assertRaises(SystemExit) as stopped:
            self.run_manifest(manifest)

        self.assertTrue(stopped.exception.code)
        error = self.stderr.getvalue()
        self.assertIn("Invalid JSON", error)
        self.assertIn("line 2, column 18", error)
        self.assertNotIn("Traceback", error)
        self.assertNotIn("applicants", error)
        self.assertEqual(manifest.read_bytes(), contents)
        self.assertEqual(self.output.read_bytes(), previous)
        self.assertFalse((self.folder / "dataset").exists())
        self.boto3.client.assert_not_called()
        self.create_engine.assert_not_called()

    def test_non_object_json_reports_error_before_processing(self):
        manifest = self.folder / "case.json"
        previous = b'{"previous": true}\n'
        for contents in (b"[]", b"null", b'"private-marker"'):
            with self.subTest(contents=contents):
                self.output.write_bytes(previous)
                manifest.write_bytes(contents)
                error = io.StringIO()

                with redirect_stderr(error), self.assertRaises(SystemExit) as stopped:
                    self.run_manifest(manifest)

                self.assertTrue(stopped.exception.code)
                message = error.getvalue()
                self.assertIn("JSON object", message)
                self.assertNotIn("Traceback", message)
                self.assertNotIn("private-marker", message)
                self.assertNotIn("Traceback", self.stdout.getvalue())
                self.assertNotIn("Processing complete", self.stdout.getvalue())
                self.assertEqual(manifest.read_bytes(), contents)
                self.assertEqual(self.output.read_bytes(), previous)
                self.assertFalse((self.folder / "dataset").exists())
                self.boto3.client.assert_not_called()
                self.create_engine.assert_not_called()

    def test_manifest_array_fields_are_validated_before_processing(self):
        manifest = self.folder / "case.json"
        previous = b'{"previous": true}\n'
        self.output.write_bytes(previous)
        for field in ("applicants", "comparison_matrix"):
            for value in (None, "private-marker"):
                with self.subTest(field=field, value=value):
                    contents = json.dumps({field: value}).encode("utf-8")
                    manifest.write_bytes(contents)
                    error = io.StringIO()
                    with redirect_stderr(error), self.assertRaises(SystemExit) as stopped:
                        self.run_manifest(manifest)
                    self.assertEqual(stopped.exception.code, 1)
                    self.assertIn(f"{field} must be an array", error.getvalue())
                    self.assertNotIn("private-marker", error.getvalue())
                    self.assertEqual(manifest.read_bytes(), contents)
                    self.assertEqual(self.output.read_bytes(), previous)
                    self.assertFalse((self.folder / "dataset").exists())
                    self.boto3.client.assert_not_called()
                    self.create_engine.assert_not_called()

    def test_non_utf8_json_reports_error_before_processing(self):
        manifest = self.folder / "case.json"
        contents = b'{"applicants": "\xff"}'
        previous = b'{"previous": true}\n'
        self.output.write_bytes(previous)
        manifest.write_bytes(contents)

        with self.assertRaises(SystemExit) as stopped:
            self.run_manifest(manifest)

        self.assertTrue(stopped.exception.code)
        message = self.stderr.getvalue()
        self.assertIn("UTF-8", message)
        self.assertNotIn("Traceback", message)
        self.assertNotIn("Processing complete", self.stdout.getvalue())
        self.assertEqual(manifest.read_bytes(), contents)
        self.assertEqual(self.output.read_bytes(), previous)
        self.assertFalse((self.folder / "dataset").exists())
        self.boto3.client.assert_not_called()
        self.create_engine.assert_not_called()

    def test_deeply_nested_json_reports_error_before_processing(self):
        manifest = self.folder / "case.json"
        contents = b"{}"
        previous = b'{"previous": true}\n'
        self.output.write_bytes(previous)
        manifest.write_bytes(contents)

        with patch.object(json, "load", side_effect=RecursionError), \
                self.assertRaises(SystemExit) as stopped:
            self.run_manifest(manifest)

        self.assertTrue(stopped.exception.code)
        message = self.stderr.getvalue()
        self.assertIn("too large or deeply nested", message)
        self.assertNotIn("Traceback", message)
        self.assertNotIn("Processing complete", self.stdout.getvalue())
        self.assertEqual(manifest.read_bytes(), contents)
        self.assertEqual(self.output.read_bytes(), previous)
        self.assertFalse((self.folder / "dataset").exists())
        self.boto3.client.assert_not_called()
        self.create_engine.assert_not_called()

    def assert_no_json_applicants(self, applicants):
        with self.assertRaises(SystemExit) as stopped:
            self.run_json(applicants)
        self.assertTrue(stopped.exception.code)
        self.assertIn("applicant keys", self.stderr.getvalue())
        self.assertIn("comparison_matrix", self.stderr.getvalue())
        self.assertNotIn("Processing complete", self.stdout.getvalue())
        self.engine.process_applicant.assert_not_called()
        self.engine.cleanup.assert_called_once_with()

    def test_empty_json_does_not_create_report(self):
        self.assert_no_json_applicants([])
        self.assertFalse(self.output.exists())

    def test_unmapped_json_applicant_preserves_previous_report(self):
        previous = b'{"previous": true}\r\n'
        self.output.write_bytes(previous)
        self.assert_no_json_applicants([{"key": "unmapped"}])
        self.assertEqual(self.output.read_bytes(), previous)

    def test_json_co_applicant_without_comparisons_gets_report(self):
        self.engine.process_applicant.side_effect = lambda person: {
            "role": person.role, "comparisons": [],
        }
        self.run_json([{"key": "co_applicant_1"}])
        self.assertEqual(json.loads(self.output.read_text()), {
            "status": "success", "applicant": None,
            "co_applicants": [{"role": "CoApplicant1", "comparisons": []}],
        })
        self.engine.cleanup.assert_called_once_with()

    def assert_processing_fails(self):
        with self.assertRaises(SystemExit) as stopped:
            main()
        self.assertTrue(stopped.exception.code)
        self.assertIn("demo failure", self.stderr.getvalue())
        self.assertNotIn("demo failure", self.stdout.getvalue())
        self.assertNotIn("Traceback", self.stderr.getvalue())
        self.assertNotIn("Processing complete", self.stdout.getvalue())
        self.engine.cleanup.assert_called_once_with()

    def test_failure_does_not_create_report(self):
        self.engine.process_applicant.side_effect = RuntimeError("demo failure")
        self.assert_processing_fails()
        self.assertFalse(self.output.exists())

    def test_failure_after_one_result_preserves_previous_report(self):
        self.add_role("co-applicant1")
        self.add_role("co-applicant2")
        previous = b'{"previous": true}\n'
        self.output.write_bytes(previous)
        self.engine.process_applicant.side_effect = [
            {"role": "applicant"}, RuntimeError("demo failure"),
        ]
        self.assert_processing_fails()
        self.assertEqual(self.engine.process_applicant.call_count, 2)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_completed_run_keeps_document_results(self):
        self.add_role("co-applicant1")
        comparisons = [{"details": "Comparison failed (unknown error)"}]
        self.engine.process_applicant.side_effect = lambda person: {
            "role": person.role, "comparisons": comparisons,
        }
        main()
        self.assertEqual(json.loads(self.output.read_text()), {
            "status": "success",
            "applicant": {"role": "applicant", "comparisons": comparisons},
            "co_applicants": [{"role": "co-applicant1", "comparisons": comparisons}],
        })
        self.assertIn("Processing complete", self.stdout.getvalue())
        self.assertEqual(self.stderr.getvalue(), "")
        self.engine.cleanup.assert_called_once_with()

    def test_report_open_denied(self):
        previous = b'{"previous": true}'
        self.output.write_bytes(previous)
        self.engine.process_applicant.return_value = {"role": "applicant", "comparisons": []}
        with patch("main.open", create=True, side_effect=PermissionError("demo")):
            with self.assertRaises(SystemExit) as stopped:
                main()
        self.assertNotEqual(stopped.exception.code, 0)
        self.assertIn("--output", self.stderr.getvalue())
        self.assertNotIn("Traceback", self.stderr.getvalue())
        self.assertNotIn("Processing complete", self.stdout.getvalue())
        self.assertEqual(self.output.read_bytes(), previous)
        self.engine.cleanup.assert_called_once_with()

    def test_report_close_oserror(self):
        class FailingCloseHandle(io.StringIO):
            def __exit__(self, *args):
                raise OSError("disk full on close")

        handle = FailingCloseHandle()
        self.engine.process_applicant.return_value = {"role": "applicant", "comparisons": []}
        with patch("main.open", create=True, return_value=handle):
            with self.assertRaises(SystemExit) as stopped:
                main()
        self.assertNotEqual(stopped.exception.code, 0)
        self.assertIn("--output", self.stderr.getvalue())
        self.assertNotIn("Traceback", self.stderr.getvalue())
        self.assertNotIn("Processing complete", self.stdout.getvalue())
        self.engine.cleanup.assert_called_once_with()

    def test_empty_folder_does_not_create_report(self):
        empty = self.folder / "empty"
        empty.mkdir()
        with patch.object(sys, "argv", [
            "main.py", "--mode", "folder", "--input", str(empty),
            "--output", str(self.output),
        ]):
            with self.assertRaises(SystemExit) as stopped:
                main()
        self.assertTrue(stopped.exception.code)
        self.assertIn("role folders", self.stderr.getvalue())
        self.assertNotIn("Processing complete", self.stdout.getvalue())
        self.assertFalse(self.output.exists())
        self.engine.process_applicant.assert_not_called()
        self.engine.cleanup.assert_called_once_with()

    def test_empty_folder_preserves_previous_report(self):
        empty = self.folder / "empty"
        empty.mkdir()
        previous = b'{"previous": true}\n'
        self.output.write_bytes(previous)
        with patch.object(sys, "argv", [
            "main.py", "--mode", "folder", "--input", str(empty),
            "--output", str(self.output),
        ]):
            with self.assertRaises(SystemExit) as stopped:
                main()
        self.assertTrue(stopped.exception.code)
        self.assertIn("role folders", self.stderr.getvalue())
        self.assertNotIn("Processing complete", self.stdout.getvalue())
        self.assertEqual(self.output.read_bytes(), previous)
        self.engine.process_applicant.assert_not_called()
        self.engine.cleanup.assert_called_once_with()

    def use_unrecognized_role(self):
        (self.folder / "applicant").rename(self.folder / "customer")
        self.engine.process_applicant.side_effect = lambda person: {
            "role": person.role, "comparisons": [],
        }

    def test_unrecognized_role_folder_does_not_create_report(self):
        self.use_unrecognized_role()
        with self.assertRaises(SystemExit) as stopped:
            main()
        self.assertTrue(stopped.exception.code)
        error = self.stderr.getvalue()
        self.assertIn("applicant", error)
        self.assertIn("co-applicant", error)
        self.assertNotIn("Traceback", error)
        self.assertNotIn("Processing complete", self.stdout.getvalue())
        self.assertFalse(self.output.exists())
        self.assertEqual(self.engine.process_applicant.call_count, 1)
        self.engine.cleanup.assert_called_once_with()

    def test_unrecognized_role_folder_preserves_previous_report(self):
        self.use_unrecognized_role()
        previous = b'{"previous": true}\n'
        self.output.write_bytes(previous)
        with self.assertRaises(SystemExit) as stopped:
            main()
        self.assertTrue(stopped.exception.code)
        self.assertIn("co-applicant", self.stderr.getvalue())
        self.assertNotIn("Traceback", self.stderr.getvalue())
        self.assertNotIn("Processing complete", self.stdout.getvalue())
        self.assertEqual(self.output.read_bytes(), previous)
        self.engine.cleanup.assert_called_once_with()

    def test_unrecognized_folder_alongside_applicant_keeps_report(self):
        self.add_role("customer")
        self.engine.process_applicant.side_effect = lambda person: {
            "role": person.role, "comparisons": [],
        }
        main()
        self.assertEqual(json.loads(self.output.read_text()), {
            "status": "success",
            "applicant": {"role": "applicant", "comparisons": []},
            "co_applicants": [],
        })
        self.assertIn("Processing complete", self.stdout.getvalue())
        self.assertEqual(self.stderr.getvalue(), "")
        self.engine.cleanup.assert_called_once_with()

    def test_report_open_denied(self):
        previous = b'{"previous": true}'
        self.output.write_bytes(previous)
        self.engine.process_applicant.return_value = {"role": "applicant", "comparisons": []}
        with patch("main.open", create=True, side_effect=PermissionError("demo")):
            with self.assertRaises(SystemExit) as stopped:
                main()
        self.assertNotEqual(stopped.exception.code, 0)
        self.assertIn("--output", self.stderr.getvalue())
        self.assertNotIn("Traceback", self.stderr.getvalue())
        self.assertNotIn("Processing complete", self.stdout.getvalue())
        self.assertEqual(self.output.read_bytes(), previous)
        self.engine.cleanup.assert_called_once_with()

    def test_report_close_oserror(self):
        class FailingCloseHandle(io.StringIO):
            def __exit__(self, *args):
                raise OSError("disk full on close")

        handle = FailingCloseHandle()
        self.engine.process_applicant.return_value = {"role": "applicant", "comparisons": []}
        with patch("main.open", create=True, return_value=handle):
            with self.assertRaises(SystemExit) as stopped:
                main()
        self.assertNotEqual(stopped.exception.code, 0)
        self.assertIn("--output", self.stderr.getvalue())
        self.assertNotIn("Traceback", self.stderr.getvalue())
        self.assertNotIn("Processing complete", self.stdout.getvalue())
        self.engine.cleanup.assert_called_once_with()

    def test_co_applicant_folder_alone_keeps_report(self):
        (self.folder / "applicant").rename(self.folder / "co-applicant")
        self.engine.process_applicant.side_effect = lambda person: {
            "role": person.role, "comparisons": [],
        }
        main()
        self.assertEqual(json.loads(self.output.read_text()), {
            "status": "success",
            "applicant": None,
            "co_applicants": [{"role": "co-applicant", "comparisons": []}],
        })
        self.assertIn("Processing complete", self.stdout.getvalue())
        self.assertEqual(self.stderr.getvalue(), "")
        self.engine.cleanup.assert_called_once_with()

    def test_report_open_denied(self):
        previous = b'{"previous": true}'
        self.output.write_bytes(previous)
        self.engine.process_applicant.return_value = {"role": "applicant", "comparisons": []}
        with patch("main.open", create=True, side_effect=PermissionError("demo")):
            with self.assertRaises(SystemExit) as stopped:
                main()
        self.assertNotEqual(stopped.exception.code, 0)
        self.assertIn("--output", self.stderr.getvalue())
        self.assertNotIn("Traceback", self.stderr.getvalue())
        self.assertNotIn("Processing complete", self.stdout.getvalue())
        self.assertEqual(self.output.read_bytes(), previous)
        self.engine.cleanup.assert_called_once_with()

    def test_report_close_oserror(self):
        class FailingCloseHandle(io.StringIO):
            def __exit__(self, *args):
                raise OSError("disk full on close")

        handle = FailingCloseHandle()
        self.engine.process_applicant.return_value = {"role": "applicant", "comparisons": []}
        with patch("main.open", create=True, return_value=handle):
            with self.assertRaises(SystemExit) as stopped:
                main()
        self.assertNotEqual(stopped.exception.code, 0)
        self.assertIn("--output", self.stderr.getvalue())
        self.assertNotIn("Traceback", self.stderr.getvalue())
        self.assertNotIn("Processing complete", self.stdout.getvalue())
        self.engine.cleanup.assert_called_once_with()
