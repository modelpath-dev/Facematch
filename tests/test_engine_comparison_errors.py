import json
import sys
import unittest
from unittest.mock import Mock, patch

from src.core.data_structures import Applicant, Document


class ComparisonProcessingErrorTest(unittest.TestCase):
    def make_engine(self):
        with patch.dict(sys.modules, {
            "src.document_processor.extractor": Mock(),
            "src.face_engine.analyzer": Mock(),
        }):
            from src.core.engine import VerificationEngine
        engine = VerificationEngine()
        engine.extractor = Mock()
        engine.analyzer = Mock()
        return engine

    def test_failed_document_reports_error_and_next_document_still_checked(self):
        engine = self.make_engine()
        engine.extractor.extract_images.side_effect = [RuntimeError("demo failure"), ["page"]]
        engine.analyzer.get_face_embeddings.return_value = []
        docs = [
            Document(name, "compare_with", name)
            for name in ("broken.pdf", "blank.jpg")
        ]

        result = engine.process_applicant(Applicant("applicant", comparison_docs=docs))

        broken, blank = result["comparisons"]
        self.assertFalse(broken["is_match"])
        self.assertIn("Error processing document", broken["details"])
        self.assertNotIn("demo failure", broken["details"])
        self.assertNotIn("demo failure", json.dumps(result))
        self.assertFalse(blank["is_match"])
        self.assertEqual(blank["details"], "No human faces detected")

    def test_partial_faces_from_a_failed_document_are_not_matched(self):
        engine = self.make_engine()

        def broken_pages():
            yield "partial-page"
            raise RuntimeError("corrupt page 2")

        engine.extractor.extract_images.side_effect = [["primary-page"], broken_pages()]
        primary_face = {"embedding": [1.0, 0.0]}
        partial_face = {"embedding": [1.0, 0.0], "rotation_angle": 0}
        engine.analyzer.get_face_embeddings.side_effect = [
            [primary_face], [partial_face],
        ]
        docs = [Document("broken.pdf", "compare_with", "broken.pdf")]

        result = engine.process_applicant(Applicant(
            "applicant",
            primary_docs=[Document("primary.pdf", "primary", "primary.pdf")],
            comparison_docs=docs,
        ))

        (broken,) = result["comparisons"]
        self.assertFalse(broken["is_match"])
        self.assertEqual(broken["details"], "Error processing document")
        self.assertNotIn("corrupt page 2", json.dumps(result))
        engine.analyzer.verify_embeddings.assert_not_called()


if __name__ == "__main__":
    unittest.main()
