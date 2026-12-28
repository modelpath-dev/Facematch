import os
import runpy
import sys
import tempfile
import unittest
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


if __name__ == "__main__":
    unittest.main()
