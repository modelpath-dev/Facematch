import io
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("cv2", "numpy", "pdf2image", "openpyxl", "openpyxl.drawing.image")
SUPPORTED = (".png", ".jpg", ".jpeg")


class ExcelImageExtractionTest(unittest.TestCase):
    def load_extractor(self):
        with patch.dict(sys.modules, {name: Mock() for name in PACKAGES}):
            module = runpy.run_path(
                os.fspath(ROOT / "src" / "document_processor" / "extractor.py")
            )
        return module["DocumentExtractor"]

    def test_extract_images_skips_unused_media(self):
        media = {
            "photo.PNG": b"png-bytes",
            "scan.JpG": b"jpg-bytes",
            "portrait.jpeg": b"jpeg-bytes",
            "diagram.emf": b"emf-bytes",
            "icon.WMF": b"wmf-bytes",
        }
        extractor_class = self.load_extractor()

        for suffix in (".xlsx", ".xlsm"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as root:
                book = Path(root) / f"sample{suffix}"
                output = Path(root) / "out"
                with ZipFile(book, "w") as archive:
                    for name, content in media.items():
                        archive.writestr(f"xl/media/{name}", content)
                    archive.writestr("docProps/thumbnail.jpeg", b"workbook preview")

                paths = list(extractor_class(temp_dir=str(output)).extract_images(str(book)))

                expected = {
                    f"sample_{name}": content
                    for name, content in media.items()
                    if name.lower().endswith(SUPPORTED)
                }
                self.assertEqual(sorted(Path(path).name for path in paths), sorted(expected))
                self.assertEqual(sorted(path.name for path in output.iterdir()), sorted(expected))
                for path in paths:
                    self.assertEqual(Path(path).read_bytes(), expected[Path(path).name])

    def test_later_excel_write_failure_is_reported_and_can_be_retried(self):
        extractor_class = self.load_extractor()
        for suffix in (".xlsx", ".xlsm"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as root:
                book = Path(root) / f"case{suffix}"
                with ZipFile(book, "w") as archive:
                    archive.writestr("xl/media/one.png", b"first")
                    archive.writestr("xl/media/two.jpg", b"second")

                output = Path(root) / "out"
                reader = extractor_class(temp_dir=str(output))
                blocked = output / "case_two.jpg"
                blocked.mkdir()
                images = reader.extract_images(str(book))
                self.assertEqual(Path(next(images)).read_bytes(), b"first")
                with redirect_stdout(io.StringIO()), self.assertRaises(OSError):
                    next(images)

                blocked.rmdir()
                retry = reader.extract_images(str(book))
                self.assertEqual([Path(path).read_bytes() for path in retry], [b"first", b"second"])

    def test_broken_excel_workbook_does_not_prevent_next_extraction(self):
        extractor_class = self.load_extractor()
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "out"
            reader = extractor_class(temp_dir=str(output))
            bad = Path(root) / "broken.xlsx"
            bad.write_bytes(b"not a workbook")

            captured = io.StringIO()
            with redirect_stdout(captured):
                broken_paths = list(reader.extract_images(str(bad)))
            self.assertEqual(broken_paths, [])
            self.assertEqual(list(output.iterdir()), [])
            self.assertIn("Error extracting from Excel", captured.getvalue())

            next_book = Path(root) / "next.xlsx"
            with ZipFile(next_book, "w") as archive:
                archive.writestr("xl/media/image.png", b"sample")

            next_paths = list(reader.extract_images(str(next_book)))
            self.assertEqual([Path(path).name for path in next_paths], ["next_image.png"])
            self.assertEqual(Path(next_paths[0]).read_bytes(), b"sample")
            self.assertEqual(sorted(path.name for path in output.iterdir()), ["next_image.png"])


if __name__ == "__main__":
    unittest.main()
