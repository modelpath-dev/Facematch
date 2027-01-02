import io
import json
import math
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from src.core.data_structures import Applicant, Document

ENGINE_PATH = Path(__file__).resolve().parents[1] / "src" / "core" / "engine.py"


class EngineBestPairTest(unittest.TestCase):
    def test_report_keeps_score_and_rotation_of_best_pair(self):
        scores = {
            ("p", "a"): 0.2,
            ("p", "b"): 0.82,
            ("q", "a"): 0.1,
            ("q", "b"): 0.3,
        }
        checked_pairs = []

        def verify_embeddings(left, right):
            checked_pairs.append((left, right))
            value = scores[left, right]
            return {
                "similarity": value,
                "distance": 1 - value,
                "verified": value > 0.4,
            }

        modules = (
            "src.document_processor.extractor",
            "src.face_engine.analyzer",
        )
        with patch.dict(sys.modules, {name: Mock() for name in modules}):
            engine_cls = runpy.run_path(str(ENGINE_PATH))["VerificationEngine"]

        engine = engine_cls()
        engine.extractor.extract_images.side_effect = lambda name: [name]
        engine.analyzer.get_face_embeddings.side_effect = [
            [{"embedding": "p"}, {"embedding": "q"}],
            [
                {"embedding": "a", "rotation_angle": 0},
                {"embedding": "b", "rotation_angle": 90},
            ],
        ]
        engine.analyzer.verify_embeddings.side_effect = verify_embeddings

        case = Applicant(
            "applicant",
            [Document("ref", "primary")],
            [Document("scan", "compare_with")],
        )
        with redirect_stdout(io.StringIO()):
            report = engine.process_applicant(case)

        self.assertEqual(len(checked_pairs), 4)
        self.assertEqual(set(checked_pairs), set(scores))
        self.assertEqual(report["primary_faces_detected"], 2)
        self.assertEqual(len(report["comparisons"]), 1)

        row = report["comparisons"][0]
        self.assertEqual(row["faces_found"], 2)
        self.assertEqual(row["details"], "Comparison complete")
        self.assertIs(row["is_match"], True)
        self.assertEqual(row["confidence"], 0.82)
        self.assertEqual(row["distance"], 0.18)
        self.assertEqual(row["rotation_angle"], 90)

    def _make_engine(self, primary_faces, comparison_faces, verify_side_effect):
        modules = (
            "src.document_processor.extractor",
            "src.face_engine.analyzer",
        )
        with patch.dict(sys.modules, {name: Mock() for name in modules}):
            engine_cls = runpy.run_path(str(ENGINE_PATH))["VerificationEngine"]

        engine = engine_cls()
        engine.extractor.extract_images.side_effect = lambda name: [name]
        engine.analyzer.get_face_embeddings.side_effect = [
            primary_faces,
            comparison_faces,
        ]
        engine.analyzer.verify_embeddings.side_effect = verify_side_effect
        return engine

    def test_report_preserves_verdict_when_distances_round_to_same_value(self):
        case = Applicant(
            "applicant",
            [Document("ref", "primary")],
            [Document("scan", "compare_with")],
        )
        for distance, similarity, verified in (
            (0.59999, 0.40001, True),
            (0.60001, 0.39999, False),
        ):
            with self.subTest(distance=distance):
                result = {
                    "distance": distance,
                    "similarity": similarity,
                    "verified": verified,
                }
                engine = self._make_engine(
                    [{"embedding": "p"}], [{"embedding": "a"}], [result]
                )
                with redirect_stdout(io.StringIO()):
                    report = engine.process_applicant(case)

                row = report["comparisons"][0]
                self.assertEqual(row["details"], "Comparison complete")
                self.assertEqual(row["distance"], 0.6)
                self.assertEqual(row["confidence"], 0.4)
                self.assertIs(row["is_match"], verified)

    def test_report_accepts_negative_one_similarity(self):
        engine = self._make_engine(
            [{"embedding": "p"}],
            [{"embedding": "a", "rotation_angle": 90}],
            [
                {
                    "similarity": -1.0,
                    "distance": 2.0,
                    "verified": False,
                }
            ],
        )

        case = Applicant(
            "applicant",
            [Document("ref", "primary")],
            [Document("scan", "compare_with")],
        )
        with redirect_stdout(io.StringIO()):
            report = engine.process_applicant(case)

        row = report["comparisons"][0]
        self.assertEqual(row["details"], "Comparison complete")
        self.assertIs(row["is_match"], False)
        self.assertEqual(row["confidence"], -1.0)
        self.assertEqual(row["distance"], 2.0)
        self.assertEqual(row["rotation_angle"], 90)

    def test_report_keeps_first_pair_on_negative_one_tie(self):
        engine = self._make_engine(
            [{"embedding": "p"}],
            [
                {"embedding": "a", "rotation_angle": 90},
                {"embedding": "b", "rotation_angle": 180},
            ],
            [
                {
                    "similarity": -1.0,
                    "distance": 2.0,
                    "verified": False,
                },
                {
                    "similarity": -1.0,
                    "distance": 1.9,
                    "verified": False,
                },
            ],
        )

        case = Applicant(
            "applicant",
            [Document("ref", "primary")],
            [Document("scan", "compare_with")],
        )
        with redirect_stdout(io.StringIO()):
            report = engine.process_applicant(case)

        row = report["comparisons"][0]
        self.assertEqual(row["details"], "Comparison complete")
        self.assertIs(row["is_match"], False)
        self.assertEqual(row["confidence"], -1.0)
        self.assertEqual(row["distance"], 2.0)
        self.assertEqual(row["rotation_angle"], 90)

    def test_report_prefers_higher_score_after_negative_one(self):
        engine = self._make_engine(
            [{"embedding": "p"}],
            [
                {"embedding": "a", "rotation_angle": 90},
                {"embedding": "b", "rotation_angle": 180},
            ],
            [
                {
                    "similarity": -1.0,
                    "distance": 2.0,
                    "verified": False,
                },
                {
                    "similarity": -0.25,
                    "distance": 1.25,
                    "verified": False,
                },
            ],
        )

        case = Applicant(
            "applicant",
            [Document("ref", "primary")],
            [Document("scan", "compare_with")],
        )
        with redirect_stdout(io.StringIO()):
            report = engine.process_applicant(case)

        row = report["comparisons"][0]
        self.assertEqual(row["details"], "Comparison complete")
        self.assertIs(row["is_match"], False)
        self.assertEqual(row["confidence"], -0.25)
        self.assertEqual(row["distance"], 1.25)
        self.assertEqual(row["rotation_angle"], 180)

    def test_report_ignores_nan_before_valid_similarity(self):
        engine = self._make_engine(
            [{"embedding": "p"}],
            [
                {"embedding": "a", "rotation_angle": 0},
                {"embedding": "b", "rotation_angle": 90},
            ],
            [
                {
                    "similarity": math.nan,
                    "distance": math.nan,
                    "verified": False,
                },
                {
                    "similarity": 0.82,
                    "distance": 0.18,
                    "verified": True,
                },
            ],
        )

        case = Applicant(
            "applicant",
            [Document("ref", "primary")],
            [Document("scan", "compare_with")],
        )
        with redirect_stdout(io.StringIO()):
            report = engine.process_applicant(case)

        row = report["comparisons"][0]
        self.assertEqual(row["details"], "Comparison complete")
        self.assertIs(row["is_match"], True)
        self.assertEqual(row["confidence"], 0.82)
        self.assertEqual(row["distance"], 0.18)
        self.assertEqual(row["rotation_angle"], 90)
        json.dumps(row, allow_nan=False)

    def test_report_fails_when_only_nan_similarity_is_returned(self):
        engine = self._make_engine(
            [{"embedding": "p"}],
            [{"embedding": "a", "rotation_angle": 90}],
            [
                {
                    "similarity": math.nan,
                    "distance": math.nan,
                    "verified": False,
                }
            ],
        )

        case = Applicant(
            "applicant",
            [Document("ref", "primary")],
            [Document("scan", "compare_with")],
        )
        with redirect_stdout(io.StringIO()):
            report = engine.process_applicant(case)

        row = report["comparisons"][0]
        self.assertEqual(row["details"], "Comparison failed (unknown error)")
        self.assertIs(row["is_match"], False)
        self.assertEqual(row["confidence"], 0.0)
        self.assertEqual(row["distance"], 1.0)
        self.assertEqual(row["rotation_angle"], 0)
        json.dumps(row, allow_nan=False)

    def test_report_ignores_positive_and_negative_infinity(self):
        engine = self._make_engine(
            [{"embedding": "p"}],
            [
                {"embedding": "a", "rotation_angle": 0},
                {"embedding": "b", "rotation_angle": 180},
                {"embedding": "c", "rotation_angle": 90},
            ],
            [
                {
                    "similarity": math.inf,
                    "distance": -math.inf,
                    "verified": True,
                },
                {
                    "similarity": -math.inf,
                    "distance": math.inf,
                    "verified": False,
                },
                {
                    "similarity": 0.82,
                    "distance": 0.18,
                    "verified": True,
                },
            ],
        )

        case = Applicant(
            "applicant",
            [Document("ref", "primary")],
            [Document("scan", "compare_with")],
        )
        with redirect_stdout(io.StringIO()):
            report = engine.process_applicant(case)

        row = report["comparisons"][0]
        self.assertEqual(row["details"], "Comparison complete")
        self.assertIs(row["is_match"], True)
        self.assertEqual(row["confidence"], 0.82)
        self.assertEqual(row["distance"], 0.18)
        self.assertEqual(row["rotation_angle"], 90)
        json.dumps(row, allow_nan=False)


    def test_report_gives_each_comparison_document_its_own_best_match(self):
        modules = (
            "src.document_processor.extractor",
            "src.face_engine.analyzer",
        )
        with patch.dict(sys.modules, {name: Mock() for name in modules}):
            engine_cls = runpy.run_path(str(ENGINE_PATH))["VerificationEngine"]

        engine = engine_cls()
        engine.extractor.extract_images.side_effect = lambda name: [name]
        engine.analyzer.get_face_embeddings.side_effect = [
            [{"embedding": "p"}],
            [{"embedding": "a", "rotation_angle": 90}],
            [{"embedding": "b", "rotation_angle": 180}],
        ]
        engine.analyzer.verify_embeddings.side_effect = [
            {"similarity": 0.9, "distance": 0.1, "verified": True},
            {"similarity": 0.2, "distance": 0.8, "verified": False},
        ]

        case = Applicant(
            "applicant",
            [Document("ref", "primary")],
            [
                Document("cache/a.jpg", "compare_with", document_class="selfie", original_filename="first.jpg"),
                Document("cache/b.jpg", "compare_with", document_class="portrait", original_filename="second.jpg"),
            ],
        )
        with redirect_stdout(io.StringIO()):
            report = engine.process_applicant(case)

        self.assertEqual(
            [call.args for call in engine.analyzer.verify_embeddings.call_args_list],
            [("p", "a"), ("p", "b")],
        )
        self.assertEqual(len(report["comparisons"]), 2)
        self.assertEqual(
            [
                (
                    row["file_path"],
                    row["filename"],
                    row["document_class"],
                    row["is_match"],
                    row["confidence"],
                    row["distance"],
                    row["rotation_angle"],
                )
                for row in report["comparisons"]
            ],
            [
                ("cache/a.jpg", "first.jpg", "selfie", True, 0.9, 0.1, 90),
                ("cache/b.jpg", "second.jpg", "portrait", False, 0.2, 0.8, 180),
            ],
        )


if __name__ == "__main__":
    unittest.main()
