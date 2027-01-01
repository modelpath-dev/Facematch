import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class HelpWithoutDependencies(unittest.TestCase):
    def test_help_prints_usage_and_exits_0_with_only_stdlib(self):
        # -S keeps site-packages out, so this fails if main.py imports boto3 or DeepFace at load time.
        result = subprocess.run(
            [sys.executable, "-S", "main.py", "--help"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in ("--mode", "--input", "--output"):
            self.assertIn(flag, result.stdout)
        # Collapse argparse line wrapping before checking the --output facts.
        help_text = " ".join(result.stdout.split())
        self.assertIn("default: output.json in the working directory", help_text)
        self.assertIn("parent directory must already exist", help_text)
        self.assertIn("Folder mode: path to the case directory containing role folders", help_text)
        self.assertIn("--input documents finds documents/applicant/primary/", help_text)
        self.assertIn("documents/applicant/compare_with/", help_text)
        self.assertIn("JSON mode: path to a manifest file", help_text)


if __name__ == "__main__":
    unittest.main()
