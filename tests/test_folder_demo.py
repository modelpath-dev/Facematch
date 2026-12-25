import io
import unittest
from contextlib import redirect_stdout

from examples import folder_demo


class FolderDemoTest(unittest.TestCase):
    def test_only_visible_files_are_paired_within_each_role(self):
        output = io.StringIO()
        with redirect_stdout(output):
            folder_demo.main()
        self.assertEqual(output.getvalue().splitlines(), [
            "applicant: id.pdf -> photo.jpg",
            "co-applicant: record.xlsx -> scan.png",
        ])
