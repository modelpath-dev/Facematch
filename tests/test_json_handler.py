import json
from unittest.mock import patch

from src.input_handlers.json_handler import JsonInputHandler


def test_get_applicants_allows_null_compare_with(tmp_path):
    manifest = {
        "comparison_matrix": [
            {"role": "Applicant", "primary": "selfie", "compare_with": None},
            {"role": "CoApplicant1", "primary": "selfie", "compare_with": ["id_card"]},
        ],
        "applicants": [
            {
                "key": "applicant",
                "documents": [{"document_class": "selfie", "file_path": "s3://bucket/a_selfie.jpg"}],
            },
            {
                "key": "co_applicant_1",
                "documents": [
                    {"document_class": "selfie", "file_path": "s3://bucket/c_selfie.jpg"},
                    {"document_class": "id_card", "file_path": "s3://bucket/c_id.jpg"},
                ],
            },
        ],
    }
    json_path = tmp_path / "manifest.json"
    json_path.write_text(json.dumps(manifest), encoding="utf-8")

    with patch.object(JsonInputHandler, "_init_s3_client", return_value=None), patch.object(
        JsonInputHandler, "_download_file", side_effect=lambda s3_url, role, cat: f"/tmp/{role}_{cat}.jpg"
    ):
        handler = JsonInputHandler(str(json_path))
        applicants = list(handler.get_applicants())

    assert len(applicants) == 2
    assert len(applicants[0].primary_docs) == 1
    assert applicants[0].comparison_docs == []
    assert len(applicants[1].primary_docs) == 1
    assert len(applicants[1].comparison_docs) == 1
