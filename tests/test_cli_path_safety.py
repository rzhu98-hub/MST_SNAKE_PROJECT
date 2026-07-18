from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from artifact_binding_v3 import validate_artifact_output_paths
from self_supervised_v3 import (
    _preflight_ssl_artifact_paths,
    main as ssl_main,
)
from synthetic_benchmark import _preflight_synthetic_output_path
from v3_pipeline import (
    _preflight_frozen_training_paths,
    main as supervised_main,
)


class SharedArtifactPathTests(unittest.TestCase):
    def test_rejects_duplicate_outputs_and_protected_hard_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protected = root / "input.bin"
            protected.write_bytes(b"frozen input")

            with self.assertRaisesRegex(ValueError, "must be distinct"):
                validate_artifact_output_paths(
                    {"checkpoint": root / "same.pt", "report": root / "same.pt"}
                )
            with self.assertRaisesRegex(ValueError, "protected input"):
                validate_artifact_output_paths(
                    {"report": protected},
                    protected_inputs={"cache": protected},
                )

    def test_existing_output_file_is_replaceable_but_directory_is_not(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "report.json"
            output.write_text("old", encoding="utf-8")
            resolved = validate_artifact_output_paths({"report": output})
            self.assertEqual(resolved["report"], output.resolve())
            with self.assertRaisesRegex(ValueError, "directory"):
                validate_artifact_output_paths({"report": root})


class CliArtifactPathTests(unittest.TestCase):
    def test_supervised_training_outputs_cannot_alias_each_other_or_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "weak.json"
            with self.assertRaisesRegex(ValueError, "must be distinct"):
                _preflight_frozen_training_paths(
                    data_dir=root,
                    cache_path=cache,
                    checkpoint_path=root / "frozen.bin",
                    report_path=root / "frozen.bin",
                )
            with self.assertRaisesRegex(ValueError, "protected input"):
                _preflight_frozen_training_paths(
                    data_dir=root,
                    cache_path=cache,
                    checkpoint_path=cache,
                    report_path=root / "report.json",
                )

    def test_ssl_outputs_cannot_alias_each_other_or_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "weak.json"
            with self.assertRaisesRegex(ValueError, "must be distinct"):
                _preflight_ssl_artifact_paths(
                    data_dir=root,
                    cache_path=cache,
                    checkpoint_path=root / "ssl.bin",
                    report_path=root / "report.json",
                    embedding_path=root / "ssl.bin",
                )
            with self.assertRaisesRegex(ValueError, "protected input"):
                _preflight_ssl_artifact_paths(
                    data_dir=root,
                    cache_path=cache,
                    checkpoint_path=cache,
                    report_path=root / "report.json",
                    embedding_path=root / "embeddings.npz",
                )

    def test_synthetic_output_cannot_replace_frozen_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.pt"
            report = root / "report.json"
            with self.assertRaisesRegex(ValueError, "protected input"):
                _preflight_synthetic_output_path(
                    checkpoint_path=checkpoint,
                    report_path=report,
                    output_path=report,
                )

    def test_frozen_artifact_clis_reject_disabled_hash_verification_early(self):
        with self.assertRaisesRegex(ValueError, "requires --verify-hashes"):
            supervised_main(["train", "--no-verify-hashes"])
        with self.assertRaisesRegex(ValueError, "requires --verify-hashes"):
            ssl_main(["--no-verify-hashes"])


if __name__ == "__main__":
    unittest.main()
