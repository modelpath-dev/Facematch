import json
from pathlib import Path


def test_example_manifest_includes_co_applicant():
    manifest_path = Path(__file__).resolve().parents[1] / "examples" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    keys = [applicant["key"] for applicant in manifest["applicants"]]
    assert keys == ["applicant", "co-applicant"]

    roles = [entry["role"] for entry in manifest["comparison_matrix"]]
    assert roles == ["Applicant", "CoApplicant"]

    for applicant in manifest["applicants"]:
        classes = [doc["document_class"] for doc in applicant["documents"]]
        assert classes == ["id", "selfie"]
