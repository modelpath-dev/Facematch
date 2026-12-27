import json
import unittest
from pathlib import Path


class ExampleManifestTest(unittest.TestCase):
    def test_example_manifest_includes_co_applicant(self):
        manifest_path = Path(__file__).resolve().parents[1] / "examples" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        keys = [applicant["key"] for applicant in manifest["applicants"]]
        self.assertEqual(keys, ["applicant", "co_applicant_1"])

        roles = [entry["role"] for entry in manifest["comparison_matrix"]]
        self.assertEqual(roles, ["Applicant", "CoApplicant1"])

        for applicant, matrix_row in zip(
            manifest["applicants"], manifest["comparison_matrix"], strict=True
        ):
            classes = [doc["document_class"] for doc in applicant["documents"]]
            self.assertEqual(classes, [matrix_row["primary"], *matrix_row["compare_with"]])


if __name__ == "__main__":
    unittest.main()
