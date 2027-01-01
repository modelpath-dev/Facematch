import contextlib
import io
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("cv2", "numpy", "pdf2image", "openpyxl", "openpyxl.drawing.image")


class FakePage:
    def __init__(self, marker):
        self.marker = marker
        self.saved = []

    def save(self, out_path, fmt=None):
        self.saved.append((out_path, fmt))
        Path(out_path).write_bytes(self.marker)


class DocumentExtractorPdfTest(unittest.TestCase):
    def test_extract_images_saves_pages_in_order_at_300_dpi(self):
        pages = [FakePage(b"first"), FakePage(b"second")]
        pdf2image = Mock()
        pdf2image.convert_from_path = Mock(return_value=pages)
        modules = {name: Mock() for name in PACKAGES}
        modules["pdf2image"] = pdf2image

        with patch.dict(sys.modules, modules):
            extractor_class = runpy.run_path(
                str(ROOT / "src" / "document_processor" / "extractor.py")
            )["DocumentExtractor"]

        with tempfile.TemporaryDirectory() as root:
            pdf_path = Path(root) / "case.PDF"
            pdf_path.touch()
            output_dir = Path(root) / "extracted"

            paths = list(
                extractor_class(temp_dir=str(output_dir)).extract_images(str(pdf_path))
            )

            expected = [output_dir / "case_page_1.jpg", output_dir / "case_page_2.jpg"]
            self.assertEqual(paths, [str(path) for path in expected])
            pdf2image.convert_from_path.assert_called_once_with(str(pdf_path), dpi=300)
            self.assertEqual(
                [page.saved for page in pages],
                [[(str(expected[0]), "JPEG")], [(str(expected[1]), "JPEG")]],
            )
            self.assertEqual(
                [Path(path).read_bytes() for path in paths], [b"first", b"second"]
            )
            self.assertEqual(
                sorted(path.name for path in output_dir.iterdir()),
                ["case_page_1.jpg", "case_page_2.jpg"],
            )


    def test_later_page_save_failure_raises_after_first_page(self):
        pages = [FakePage(b"first"), FakePage(b"second")]
        pages[1].save = Mock(side_effect=OSError("synthetic save failure"))
        pdf2image = Mock()
        pdf2image.convert_from_path = Mock(return_value=pages)
        modules = {name: Mock() for name in PACKAGES}
        modules["pdf2image"] = pdf2image

        with patch.dict(sys.modules, modules):
            extractor_class = runpy.run_path(
                str(ROOT / "src" / "document_processor" / "extractor.py")
            )["DocumentExtractor"]

            with tempfile.TemporaryDirectory() as root:
                pdf_path = Path(root) / "case.PDF"
                pdf_path.touch()
                output_dir = Path(root) / "extracted"
                images = extractor_class(
                    temp_dir=str(output_dir)
                ).extract_images(str(pdf_path))

                self.assertEqual(
                    next(images), str(output_dir / "case_page_1.jpg")
                )
                with self.assertRaises(OSError):
                    next(images)


    def test_conversion_failure_before_first_page_recovers_on_retry(self):
        pdf2image = Mock()
        pdf2image.convert_from_path = Mock(
            side_effect=[OSError("synthetic conversion failure"), [FakePage(b"ok")]]
        )
        modules = {name: Mock() for name in PACKAGES}
        modules["pdf2image"] = pdf2image

        with patch.dict(sys.modules, modules):
            extractor_class = runpy.run_path(
                str(ROOT / "src" / "document_processor" / "extractor.py")
            )["DocumentExtractor"]

        with tempfile.TemporaryDirectory() as root:
            pdf_path = Path(root) / "case.pdf"
            pdf_path.touch()
            output_dir = Path(root) / "extracted"
            extractor = extractor_class(temp_dir=str(output_dir))

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                first = list(extractor.extract_images(str(pdf_path)))
            self.assertEqual(first, [])
            self.assertEqual(list(output_dir.iterdir()), [])
            self.assertIn("Error extracting from PDF", buffer.getvalue())

            retry = list(extractor.extract_images(str(pdf_path)))
            expected = output_dir / "case_page_1.jpg"
            self.assertEqual(retry, [str(expected)])
            self.assertEqual(expected.read_bytes(), b"ok")
            self.assertEqual(sorted(p.name for p in output_dir.iterdir()), ["case_page_1.jpg"])


if __name__ == "__main__":
    unittest.main()
