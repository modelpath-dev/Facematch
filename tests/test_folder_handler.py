import tempfile
import unittest
from pathlib import Path

from src.input_handlers.folder_handler import FolderInputHandler


class FolderInputTest(unittest.TestCase):
    def test_documents_stay_with_their_role(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("applicant/primary/id.pdf", "applicant/compare_with/photo.jpg",
                         "co-applicant/primary/record.xlsx"):
                path = root / name
                path.parent.mkdir(parents=True)
                path.touch()

            people = {a.role: a for a in FolderInputHandler(tmp).get_applicants()}
            self.assertEqual(set(people), {"applicant", "co-applicant"})
            self.assertEqual(people["applicant"].primary_docs[0].original_filename, "id.pdf")
            self.assertEqual(people["applicant"].comparison_docs[0].original_filename, "photo.jpg")
            self.assertEqual(people["co-applicant"].primary_docs[0].original_filename, "record.xlsx")
            self.assertEqual(people["co-applicant"].comparison_docs, [])

    def test_empty_folder_has_no_applicants(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(list(FolderInputHandler(tmp).get_applicants()), [])

    def test_hidden_entries_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (".cache/primary/cache.jpg", "applicant/primary/.DS_Store",
                         "applicant/primary/._scan.jpg", "applicant/primary/scan.jpg",
                         "applicant/compare_with/.DS_Store", "applicant/compare_with/photo.PNG"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

            people = {a.role: a for a in FolderInputHandler(tmp).get_applicants()}
            self.assertEqual(set(people), {"applicant"})
            applicant = people["applicant"]
            self.assertEqual([d.original_filename for d in applicant.primary_docs], ["scan.jpg"])
            self.assertEqual([d.original_filename for d in applicant.comparison_docs], ["photo.PNG"])
