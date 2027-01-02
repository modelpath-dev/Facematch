import json
import sys
import unittest
from unittest.mock import Mock, patch

from src.core.data_structures import Applicant, Document


class ComparisonProcessingErrorTest(unittest.TestCase):
    def make_engine(self):
        import src.core as core
        with patch.object(core, "engine", None, create=True), patch.dict(sys.modules, {
            "src.document_processor.extractor": Mock(),
            "src.face_engine.analyzer": Mock(),
        }):
            sys.modules.pop("src.core.engine", None)
            from src.core.engine import VerificationEngine
        engine = VerificationEngine()
        engine.extractor = Mock()
        engine.analyzer = Mock()
        return engine

    def test_make_engine_does_not_leak_stubbed_module(self):
        import src.core as core

        old_module = sys.modules.pop("src.core.engine", None)
        had_attr = hasattr(core, "engine")
        old_attr = getattr(core, "engine", None)

        def restore():
            if old_module is None:
                sys.modules.pop("src.core.engine", None)
            else:
                sys.modules["src.core.engine"] = old_module
            if had_attr:
                core.engine = old_attr
            elif hasattr(core, "engine"):
                del core.engine

        self.addCleanup(restore)
        if had_attr:
            del core.engine
        self.make_engine()
        self.assertNotIn("src.core.engine", sys.modules)
        self.assertFalse(hasattr(core, "engine"))

    def test_make_engine_replaces_an_already_loaded_module(self):
        import src.core as core

        old_module = sys.modules.get("src.core.engine")
        had_attr = hasattr(core, "engine")
        old_attr = getattr(core, "engine", None)
        fake_engine_class = Mock()
        sentinel = Mock(VerificationEngine=fake_engine_class)
        sys.modules["src.core.engine"] = sentinel
        core.engine = sentinel

        def restore():
            if old_module is None:
                sys.modules.pop("src.core.engine", None)
            else:
                sys.modules["src.core.engine"] = old_module
            if had_attr:
                core.engine = old_attr
            else:
                del core.engine

        self.addCleanup(restore)
        engine = self.make_engine()
        self.assertIsNot(engine, fake_engine_class.return_value)
        self.assertIs(sys.modules["src.core.engine"], sentinel)
        self.assertIs(core.engine, sentinel)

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

    def test_missing_reference_face_is_distinguished_from_blank_comparison(self):
        engine = self.make_engine()
        engine.extractor.extract_images.side_effect = [["ref"], ["scan"], ["blank"]]
        engine.analyzer.get_face_embeddings.side_effect = [
            [], [{"embedding": "sample"}], [],
        ]
        case = Applicant(
            "applicant",
            [Document("ref", "primary")],
            [Document(name, "compare_with") for name in ("scan", "blank")],
        )

        report = engine.process_applicant(case)

        self.assertEqual(report["primary_faces_detected"], 0)
        scan, blank = report["comparisons"]
        self.assertEqual(
            (scan["faces_found"], scan["is_match"], scan["details"]),
            (1, False, "No primary face available for comparison"),
        )
        self.assertEqual(
            (blank["faces_found"], blank["is_match"], blank["details"]),
            (0, False, "No human faces detected"),
        )
        engine.analyzer.verify_embeddings.assert_not_called()


    def test_incomplete_primary_document_stops_verification(self):
        engine = self.make_engine()

        def broken_primary_pages():
            yield "primary-page-1"
            raise RuntimeError("synthetic failure on page two")

        engine.extractor.extract_images.side_effect = [
            broken_primary_pages(),
            ["comparison-page"],
        ]
        engine.analyzer.get_face_embeddings.side_effect = [
            [{"embedding": [1.0, 0.0]}],
            [{"embedding": [1.0, 0.0], "rotation_angle": 0}],
        ]
        engine.analyzer.verify_embeddings.return_value = {
            "similarity": 0.99,
            "distance": 0.01,
        }
        case = Applicant(
            "applicant",
            primary_docs=[Document("id.pdf", "primary", "id.pdf")],
            comparison_docs=[Document("other.jpg", "compare_with", "other.jpg")],
        )

        with self.assertRaisesRegex(RuntimeError, "synthetic failure on page two"):
            engine.process_applicant(case)

        self.assertEqual(engine.extractor.extract_images.call_count, 1)
        self.assertEqual(engine.analyzer.get_face_embeddings.call_count, 1)
        engine.analyzer.verify_embeddings.assert_not_called()


if __name__ == "__main__":
    unittest.main()
