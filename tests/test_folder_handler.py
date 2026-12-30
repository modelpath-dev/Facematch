import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

            # The consumer opens the full path and uses the document class in the report.
            for doc, relative_path, doc_class in (
                (people["applicant"].primary_docs[0], "applicant/primary/id.pdf", "primary"),
                (people["applicant"].comparison_docs[0], "applicant/compare_with/photo.jpg", "compare_with"),
                (people["co-applicant"].primary_docs[0], "co-applicant/primary/record.xlsx", "primary"),
            ):
                with self.subTest(relative_path=relative_path):
                    self.assertEqual(Path(doc.file_path), root / relative_path)
                    self.assertEqual(doc.doc_class, doc_class)

    def test_roles_and_documents_are_sorted_by_original_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            for role in ("applicant", "CoApplicant"):
                for folder, names in (("primary", ("id.pdf", "Passport.pdf")),
                                      ("compare_with", ("photo.jpg", "Selfie.jpg"))):
                    directory = Path(tmp) / role / folder
                    directory.mkdir(parents=True)
                    for name in names:
                        (directory / name).touch()

            listdir = os.listdir
            for reverse in (True, False):
                with self.subTest(reverse=reverse):
                    def listing(path):
                        return sorted(listdir(path), reverse=reverse)

                    with patch("os.listdir", side_effect=listing):
                        people = list(FolderInputHandler(tmp).get_applicants())

                    self.assertEqual([p.role for p in people], ["CoApplicant", "applicant"])
                    for person in people:
                        self.assertEqual(
                            [d.original_filename for d in person.primary_docs],
                            ["Passport.pdf", "id.pdf"],
                        )
                        self.assertEqual(
                            [d.original_filename for d in person.comparison_docs],
                            ["Selfie.jpg", "photo.jpg"],
                        )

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

    def test_excel_owner_files_are_skipped_in_both_document_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            keep = ["case.xlsx", "book.XLSM", "~draft.jpg", "~$notes.pdf"]
            for folder in ("primary", "compare_with"):
                directory = Path(tmp) / "applicant" / folder
                directory.mkdir(parents=True)
                for name in keep + ["~$case.xlsx", "~$book.XLSM"]:
                    (directory / name).touch()

            applicant, = FolderInputHandler(tmp).get_applicants()
            self.assertCountEqual([d.original_filename for d in applicant.primary_docs], keep)
            self.assertCountEqual([d.original_filename for d in applicant.comparison_docs], keep)

    def test_file_in_place_of_document_folder_is_treated_as_missing(self):
        for invalid, valid in (("primary", "compare_with"), ("compare_with", "primary")):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                role = root / "applicant"
                (role / valid).mkdir(parents=True)
                (role / invalid).touch()
                (role / valid / "scan.jpg").touch()
                other = root / "co-applicant" / "primary"
                other.mkdir(parents=True)
                (other / "record.pdf").touch()

                people = {a.role: a for a in FolderInputHandler(tmp).get_applicants()}
                applicant = people["applicant"]
                primary = ["scan.jpg"] if valid == "primary" else []
                comparison = ["scan.jpg"] if valid == "compare_with" else []
                self.assertEqual([d.original_filename for d in applicant.primary_docs], primary)
                self.assertEqual([d.original_filename for d in applicant.comparison_docs], comparison)
                self.assertEqual(people["co-applicant"].primary_docs[0].original_filename, "record.pdf")

    def test_files_in_nested_folders_are_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder, direct, nested in (
                ("primary", "id.pdf", "old-id.pdf"),
                ("compare_with", "photo.jpg", "old-photo.jpg"),
            ):
                base = root / "applicant" / folder
                (base / "archive").mkdir(parents=True)
                (base / direct).touch()
                (base / "archive" / nested).touch()

            applicant, = FolderInputHandler(tmp).get_applicants()
            self.assertCountEqual([d.original_filename for d in applicant.primary_docs], ["id.pdf"])
            self.assertCountEqual([d.original_filename for d in applicant.comparison_docs], ["photo.jpg"])
