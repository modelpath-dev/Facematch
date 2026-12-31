import io
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class DocumentExtractorImageTypesTest(unittest.TestCase):
    def setUp(self):
        packages = ("cv2", "numpy", "pdf2image", "openpyxl", "openpyxl.drawing.image")
        with patch.dict(sys.modules, {name: Mock() for name in packages}):
            self.extractor = runpy.run_path(
                str(ROOT / "src" / "document_processor" / "extractor.py")
            )["DocumentExtractor"]

    def test_tif_and_tiff_extensions_yield_original_path_once(self):
        with tempfile.TemporaryDirectory() as root:
            reader = self.extractor(temp_dir=root)
            for suffix in (".tiff", ".tif", ".TIF", ".TIFF"):
                path = Path(root) / ("scan" + suffix)
                path.touch()
                with self.subTest(suffix=suffix):
                    self.assertEqual(list(reader.extract_images(str(path))), [str(path)])

    def test_standalone_image_formats_yield_original_path_once(self):
        with tempfile.TemporaryDirectory() as root:
            out_dir = Path(root) / "out"
            out_dir.mkdir()
            reader = self.extractor(temp_dir=str(out_dir))
            for name in ("scan.jpg", "scan.jpeg", "scan.PNG", "scan.BmP", "scan.WebP"):
                path = Path(root) / name
                path.touch()
                with self.subTest(name=name):
                    self.assertEqual(list(reader.extract_images(str(path))), [str(path)])
                    self.assertEqual(list(out_dir.iterdir()), [])

    def test_unsupported_extension_yields_nothing(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "scan.txt"
            path.touch()
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(list(self.extractor(temp_dir=root).extract_images(str(path))), [])
            self.assertIn("Unsupported file type", output.getvalue())


if __name__ == "__main__":
    unittest.main()
