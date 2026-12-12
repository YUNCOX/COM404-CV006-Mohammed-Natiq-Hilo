"""Download and verify Oxford DTD, then extract only the files used here."""

import hashlib
import shutil
import tarfile
from pathlib import Path
from urllib.request import Request, urlopen

DATA = Path(__file__).resolve().parent
URL = "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz"
ARCHIVE = DATA / "dtd-r1.0.1.tar.gz"
# DTD r1.0.1 checksum from torchvision.datasets.DTD (linked in README).
MD5 = "fff73e5086ae6bdbea199a49dfb8a4c1"
CLASSES = (
    "bubbly", "chequered", "cracked", "fibrous", "honeycombed",
    "knitted", "marbled", "polka-dotted", "striped", "zigzagged",
)
SPLITS = ("train", "val", "test")


def download():
    if not ARCHIVE.exists():
        partial = ARCHIVE.with_suffix(".gz.part")
        offset = partial.stat().st_size if partial.exists() else 0
        request = Request(URL, headers={"Range": f"bytes={offset}-"})
        print(f"Downloading DTD (625 MB), starting at {offset:,} bytes...")
        with urlopen(request, timeout=120) as response:
            mode = "ab" if response.status == 206 else "wb"
            with partial.open(mode) as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
                    print(f"\r{out.tell() / 1e6:.1f} MB", end="", flush=True)
        print()
        partial.replace(ARCHIVE)

    with ARCHIVE.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
            raise ValueError(f"Damaged download. Remove {ARCHIVE} and run again.")


def extract():
    labels = {f"dtd/labels/{split}1.txt" for split in SPLITS}
    count = 0
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            parts = member.name.split("/")
            image = (
                len(parts) == 4 and parts[:2] == ["dtd", "images"]
                and parts[2] in CLASSES and parts[3].endswith(".jpg")
            )
            if not member.isfile() or not (image or member.name in labels):
                continue
            target = (DATA / member.name).resolve()
            if not target.is_relative_to(DATA / "dtd"):
                raise ValueError("Unexpected archive path")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            count += 1
    print(f"Extracted {count} files into {DATA / 'dtd'}")


if __name__ == "__main__":
    download()
    extract()
