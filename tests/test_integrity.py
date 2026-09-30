"""Tests for AU bundle hash and configuration integrity checks."""

import json
import tempfile
import unittest
from pathlib import Path

from facsPipeline import __version__
from facsPipeline.bundle import exportSchemaVersion, sha256File
from facsPipeline.extraction import matchingExport


class ExportIntegrityTests(unittest.TestCase):
    """Verify valid bundle reuse and tamper detection."""

    def _writeBundle(self, outputFolder, inputIdentity, extractionConfig):
        """Write a minimal internally consistent AU bundle for a test."""
        outputFolder.mkdir()
        actionUnits = outputFolder / "action_units.csv"
        qcFile = outputFolder / "qc.json"
        actionUnits.write_text("frame_index,face_detected\n0,True\n")
        qcFile.write_text(json.dumps({"sampled_frame_count": 1}))
        manifest = {
            "export_schema_version": exportSchemaVersion,
            "extractor_version": __version__,
            "input_video_identity": inputIdentity,
            "extraction_config": extractionConfig,
            "action_units_sha256": sha256File(actionUnits),
            "qc_sha256": sha256File(qcFile),
        }
        (outputFolder / "manifest.json").write_text(json.dumps(manifest))

    def test_matching_bundle_is_reused(self):
        """A complete bundle with matching hashes and settings is accepted."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            output = Path(temporaryDirectory) / "output"
            config = {"detector": "v2"}
            identity = {"sha256": "input-hash"}
            self._writeBundle(output, identity, config)

            manifest = matchingExport(output, identity, config)

            self.assertIsNotNone(manifest)

    def test_tampered_csv_is_not_reused(self):
        """Changing an AU CSV after export invalidates bundle reuse."""
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            output = Path(temporaryDirectory) / "output"
            config = {"detector": "v2"}
            identity = {"sha256": "input-hash"}
            self._writeBundle(output, identity, config)
            (output / "action_units.csv").write_text("tampered")

            manifest = matchingExport(output, identity, config)

            self.assertIsNone(manifest)


if __name__ == "__main__":
    unittest.main()
