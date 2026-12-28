import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class InputValidationTest(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run(
            [sys.executable, "-S", "main.py", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

    def test_folder_mode_rejects_file_input(self):
        result = self._run("--mode", "folder", "--input", "README.md")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("Traceback", result.stdout)
        self.assertIn("directory", (result.stdout + result.stderr).lower())

    def test_json_mode_rejects_directory_input(self):
        result = self._run("--mode", "json", "--input", "tests")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("Traceback", result.stdout)
        self.assertIn("file", (result.stdout + result.stderr).lower())

    def test_output_must_be_a_file_in_both_modes(self):
        for mode, source in (("folder", "tests"), ("json", "examples/manifest.json")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as output:
                result = self._run("--mode", mode, "--input", source, "--output", output)
                message = result.stdout + result.stderr
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--output", message)
                self.assertIn("file", message.lower())
                self.assertNotIn("Traceback", message)
                self.assertEqual(os.listdir(output), [])

    def _json_case(self, folder, output):
        manifest = os.path.join(folder, "case.json")
        content = b'{"applicants": [], "comparison_matrix": []}'
        with open(manifest, "wb") as f:
            f.write(content)
        result = self._run("--mode", "json", "--input", manifest, "--output", output)
        with open(manifest, "rb") as f:
            self.assertEqual(f.read(), content)
        return result

    def test_json_mode_rejects_output_that_is_the_input(self):
        with tempfile.TemporaryDirectory() as folder:
            same = os.path.join(folder, "case.json")
            respelled = os.path.join(folder, "..", os.path.basename(folder), "case.json")
            for output in (same, respelled, os.path.relpath(same, ROOT)):
                with self.subTest(output=output):
                    result = self._json_case(folder, output)
                    message = result.stdout + result.stderr
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("--input and --output", message)
                    self.assertNotIn("Traceback", message)

    def test_json_mode_accepts_a_new_or_separate_output(self):
        with tempfile.TemporaryDirectory() as folder:
            old_report = os.path.join(folder, "old.json")
            with open(old_report, "w") as f:
                f.write("{}")
            for output in (old_report, os.path.join(folder, "new.json")):
                with self.subTest(output=output):
                    result = self._json_case(folder, output)
                    self.assertNotIn("--input and --output", result.stdout + result.stderr)

    def test_missing_output_parent_is_rejected_in_both_modes(self):
        for mode, source in (("folder", "tests"), ("json", "examples/manifest.json")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                parent = os.path.join(folder, "missing")
                output = os.path.join(parent, "report.json")
                result = self._run("--mode", mode, "--input", source, "--output", output)
                message = result.stdout + result.stderr
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--output", message)
                self.assertIn("directory", message.lower())
                self.assertNotIn("Traceback", message)
                self.assertNotIn("ModuleNotFoundError", message)
                self.assertFalse(os.path.exists(parent))

    def test_output_parent_must_be_a_directory(self):
        for mode, source in (("folder", "tests"), ("json", "examples/manifest.json")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                parent = os.path.join(folder, "notes.txt")
                with open(parent, "w") as f:
                    f.write("keep")
                output = os.path.join(parent, "report.json")
                result = self._run("--mode", mode, "--input", source, "--output", output)
                message = result.stdout + result.stderr
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--output", message)
                self.assertIn("directory", message.lower())
                self.assertNotIn("Traceback", message)
                self.assertNotIn("ModuleNotFoundError", message)
                self.assertEqual(os.listdir(folder), ["notes.txt"])
                with open(parent) as f:
                    self.assertEqual(f.read(), "keep")

    def test_valid_output_paths_pass_path_validation(self):
        result = self._run("--mode", "folder", "--input", "tests", "--output", "output.json")
        self.assertNotIn("--output", result.stdout + result.stderr)

        with tempfile.TemporaryDirectory() as folder:
            output = os.path.join(folder, "new.json")
            result = self._run("--mode", "folder", "--input", "tests", "--output", output)
            self.assertNotIn("--output", result.stdout + result.stderr)
            self.assertFalse(os.path.exists(output))

    def test_empty_output_is_rejected_in_both_modes(self):
        for mode, source in (("folder", "tests"), ("json", "examples/manifest.json")):
            for output in ("", "   "):
                with self.subTest(mode=mode, output=output):
                    result = self._run("--mode", mode, "--input", source, "--output", output)
                    message = result.stdout + result.stderr
                    self.assertEqual(result.returncode, 2, message)
                    self.assertIn("--output must not be empty", result.stderr)
                    self.assertNotIn("Traceback", message)
                    self.assertNotIn("ModuleNotFoundError", message)

    def test_missing_paths_still_report_not_found(self):
        missing_file = self._run("--mode", "json", "--input", "nope.json")
        self.assertNotEqual(missing_file.returncode, 0)
        self.assertIn("not found", (missing_file.stdout + missing_file.stderr).lower())
        self.assertNotIn("Traceback", missing_file.stderr)

        missing_dir = self._run("--mode", "folder", "--input", "nope-dir")
        self.assertNotEqual(missing_dir.returncode, 0)
        self.assertIn("not found", (missing_dir.stdout + missing_dir.stderr).lower())
        self.assertNotIn("Traceback", missing_dir.stderr)

    def test_help_still_works(self):
        result = self._run("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--mode", result.stdout)


if __name__ == "__main__":
    unittest.main()
