"""Run with python3 -m examples.folder_demo from the project root."""

from pathlib import Path
from tempfile import TemporaryDirectory

from src.input_handlers.folder_handler import FolderInputHandler


def main():
    with TemporaryDirectory() as root:
        # Only the filenames matter to the folder reader.
        for name in (
            "applicant/primary/id.pdf",
            "applicant/compare_with/photo.jpg",
            "applicant/compare_with/.DS_Store",
            "co-applicant/primary/record.xlsx",
            "co-applicant/compare_with/scan.png",
        ):
            path = Path(root) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

        people = FolderInputHandler(root).get_applicants()
        for person in sorted(people, key=lambda p: p.role):
            primary = sorted(d.original_filename for d in person.primary_docs)
            other = sorted(d.original_filename for d in person.comparison_docs)
            print(f"{person.role}: {', '.join(primary)} -> {', '.join(other)}")


if __name__ == "__main__":
    main()
