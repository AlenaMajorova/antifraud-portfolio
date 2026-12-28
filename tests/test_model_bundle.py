"""Validate local bundle identity and integrity before model code is loaded."""
import json
import tempfile
import unittest
from pathlib import Path

from src.model_bundle import file_hashes, verify_bundle


class TestBundle(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "MLmodel").write_text("test metadata")
        (self.model / "weights").write_bytes(b"a test weight file")
        self.manifest = {"format_version": 1, "model_name": "antifraud_boosters",
                         "model_version": "1", "fingerprint": "a" * 64,
                         "source_run_id": "test", "files": file_hashes(self.model)}
        self.write_manifest()

    def write_manifest(self):
        (self.root / "manifest.json").write_text(json.dumps(self.manifest))

    def verify(self, version="1"):
        return verify_bundle(self.root, "antifraud_boosters", version)

    def test_valid_bundle(self):
        path, data = self.verify()
        self.assertEqual(path, self.model)
        self.assertEqual(data["model_version"], "1")

    def test_wrong_version(self):
        with self.assertRaisesRegex(ValueError, "model name and version"):
            self.verify("2")

    def test_modified_weights(self):
        (self.model / "weights").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.verify()

    def test_extra_file(self):
        (self.model / "unexpected").touch()
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.verify()

    def test_missing_file(self):
        (self.model / "weights").unlink()
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.verify()

    def test_symlink_rejected(self):
        (self.model / "link").symlink_to(self.model / "weights")
        with self.assertRaisesRegex(ValueError, "Symlinks"):
            self.verify()

    def test_missing_manifest(self):
        (self.root / "manifest.json").unlink()
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
