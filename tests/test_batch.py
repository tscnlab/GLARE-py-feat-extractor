import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from facsPipeline.batch import discoverParticipantVideos, extractDataFolder


class ParticipantDiscoveryTests(unittest.TestCase):
    def test_discovers_one_direct_participant_video(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            participantFolder = Path(temporaryDirectory) / "300"
            participantFolder.mkdir()
            video = participantFolder / "recording.AVI"
            video.touch()

            discovered = discoverParticipantVideos(participantFolder)

            self.assertEqual(len(discovered), 1)
            self.assertEqual(discovered[0].participantId, "300")
            self.assertEqual(discovered[0].videoPath, video.resolve())

    def test_ignores_hidden_video_sidecars(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            participantFolder = Path(temporaryDirectory) / "300"
            participantFolder.mkdir()
            video = participantFolder / "recording.avi"
            video.touch()
            (participantFolder / "._recording.avi").touch()

            discovered = discoverParticipantVideos(participantFolder)

            self.assertEqual(len(discovered), 1)
            self.assertEqual(discovered[0].videoPath, video.resolve())

    def test_recursive_discovery_ignores_hidden_directories(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            dataFolder = Path(temporaryDirectory) / "data"
            video = dataFolder / "300" / "recording.avi"
            hiddenVideo = dataFolder / ".archive" / "old.avi"
            video.parent.mkdir(parents=True)
            hiddenVideo.parent.mkdir(parents=True)
            video.touch()
            hiddenVideo.touch()

            discovered = discoverParticipantVideos(dataFolder, recursive=True)

            self.assertEqual(len(discovered), 1)
            self.assertEqual(discovered[0].participantId, "300")

    def test_recursive_discovery_uses_first_folder_as_participant(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            dataFolder = Path(temporaryDirectory) / "data"
            firstVideo = dataFolder / "300" / "recording.avi"
            secondVideo = dataFolder / "301" / "session" / "recording.mp4"
            firstVideo.parent.mkdir(parents=True)
            secondVideo.parent.mkdir(parents=True)
            firstVideo.touch()
            secondVideo.touch()

            discovered = discoverParticipantVideos(dataFolder, recursive=True)

            self.assertEqual(
                [(item.participantId, item.videoPath) for item in discovered],
                [("300", firstVideo.resolve()), ("301", secondVideo.resolve())],
            )

    def test_nonrecursive_discovery_does_not_scan_child_folders(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            dataFolder = Path(temporaryDirectory) / "data"
            video = dataFolder / "300" / "recording.avi"
            video.parent.mkdir(parents=True)
            video.touch()

            with self.assertRaisesRegex(FileNotFoundError, "No supported video"):
                discoverParticipantVideos(dataFolder, recursive=False)

    def test_rejects_multiple_videos_for_one_participant(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            participantFolder = Path(temporaryDirectory) / "300"
            participantFolder.mkdir()
            (participantFolder / "first.avi").touch()
            (participantFolder / "second.mp4").touch()

            with self.assertRaisesRegex(ValueError, "Multiple videos"):
                discoverParticipantVideos(participantFolder)


class BatchExtractionTests(unittest.TestCase):
    def test_defaults_to_both_detectors_and_requested_output_layout(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            participantFolder = root / "data" / "300"
            participantFolder.mkdir(parents=True)
            video = participantFolder / "recording.avi"
            video.touch()
            outputFolder = root / "exports"
            calls = []

            def fakeExtractBundle(**options):
                calls.append(options)
                return {"reused": False}

            with (
                patch("facsPipeline.batch._extractBundle", fakeExtractBundle),
                patch(
                    "facsPipeline.batch._detectorProvider",
                    return_value=lambda: object(),
                ),
            ):
                results = extractDataFolder(
                    participantFolder,
                    outputFolder,
                    progress=False,
                    testDurationSeconds=3,
                )

            self.assertEqual([call["detectorName"] for call in calls], ["v1", "v2"])
            self.assertEqual(
                [call["outputFolder"] for call in calls],
                [
                    outputFolder.resolve() / "300" / "py-feat-v1",
                    outputFolder.resolve() / "300" / "py-feat-v2",
                ],
            )
            self.assertTrue(all(call["testDurationSeconds"] == 3 for call in calls))
            self.assertTrue(all(call["inputVideoSha256"] is None for call in calls))
            self.assertEqual(len(results), 2)

    def test_full_run_hashes_source_once_for_both_detectors(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            participantFolder = root / "300"
            participantFolder.mkdir()
            (participantFolder / "recording.avi").write_bytes(b"video")

            with (
                patch(
                    "facsPipeline.batch._extractBundle",
                    return_value={"reused": False},
                ) as extractBundle,
                patch(
                    "facsPipeline.batch._detectorProvider",
                    return_value=lambda: object(),
                ),
                patch(
                    "facsPipeline.batch.sha256File",
                    return_value="source-hash",
                ) as sha256,
            ):
                extractDataFolder(
                    participantFolder,
                    root / "exports",
                    progress=False,
                )

            sha256.assert_called_once()
            self.assertTrue(
                all(
                    call.kwargs["inputVideoSha256"] == "source-hash"
                    for call in extractBundle.call_args_list
                )
            )

    def test_accepts_one_detector_as_a_string(self):
        with tempfile.TemporaryDirectory() as temporaryDirectory:
            root = Path(temporaryDirectory)
            participantFolder = root / "300"
            participantFolder.mkdir()
            (participantFolder / "recording.avi").touch()

            with (
                patch(
                    "facsPipeline.batch._extractBundle",
                    return_value={"reused": True},
                ) as extractBundle,
                patch(
                    "facsPipeline.batch._detectorProvider",
                    return_value=lambda: object(),
                ),
            ):
                results = extractDataFolder(
                    participantFolder,
                    root / "exports",
                    detectors="v2",
                    progress=False,
                )

            self.assertEqual(extractBundle.call_count, 1)
            self.assertEqual(results[0]["detector"], "v2")
            self.assertTrue(results[0]["reused"])


if __name__ == "__main__":
    unittest.main()
