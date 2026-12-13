"""Exercise missing and damaged data without touching the real dataset."""

import io
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import UnidentifiedImageError

from src import predict, prepare_data


class DataErrorTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.multiple(prepare_data, DATA=self.root,
                                         IMAGES=self.root, CACHE=self.root))

    def check_hint(self, error, path, module):
        note = "\n".join(error.__notes__)
        self.assertIn(str(path), note)
        self.assertIn(sys.executable, note)
        self.assertIn(f"-m {module}", note)

    def test_missing_split_list(self):
        with self.assertRaises(FileNotFoundError) as caught:
            prepare_data.read_split("val")
        path = self.root / "dtd" / "labels" / "val1.txt"
        self.check_hint(caught.exception, path, "data.download")

    def test_missing_photo(self):
        with self.assertRaises(FileNotFoundError) as caught:
            prepare_data.extract_one("lost.jpg")
        self.check_hint(caught.exception, self.root / "lost.jpg", "data.download")

    def test_unreadable_photo(self):
        path = self.root / "broken.jpg"
        path.write_bytes(b"invalid jpeg")
        with self.assertRaises(UnidentifiedImageError) as caught:
            prepare_data.extract_one(path.name)
        self.check_hint(caught.exception, path, "data.download")

    def test_missing_cache(self):
        with self.assertRaises(FileNotFoundError) as caught:
            prepare_data.load("train")
        self.check_hint(caught.exception, self.root / "train.npz", "src.prepare_data")

    def test_incomplete_cache(self):
        path = self.root / "test.npz"
        np.savez(path, labels=["striped"])
        with self.assertRaises(KeyError) as caught:
            prepare_data.load("test")
        self.check_hint(caught.exception, path, "src.prepare_data")

    def test_invalid_demo_photo_stops_before_training(self):
        path = self.root / "missing photo.jpg"
        message = io.StringIO()
        with patch.object(sys, "argv", ["predict", str(path)]), redirect_stderr(message):
            with patch.object(predict, "load_choices") as load_choices:
                with self.assertRaises(SystemExit) as caught:
                    predict.main()
                load_choices.assert_not_called()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(str(path), message.getvalue())
        self.assertNotIn("Traceback", message.getvalue())
