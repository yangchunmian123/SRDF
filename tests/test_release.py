"""CPU checks for data identity, model serialization and evaluation boundaries."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from scripts.download_checkpoint import download
from scripts.prepare_checkpoint import export_checkpoint
from src.checkpoint import load_checkpoint, model_from_config
from src.dataset import StereoSpoofDataset
from src.eval_full import summarize
from src.eval_strict import load_and_align, process_one
from src.metrics import compute_eer
from src.protocols import FIELDS, read_protocol
from src.train import parse_args

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]


def row(path, system="bonafide", split="eval"):
    return dict(zip(FIELDS, (path, "example", split, "source", "4.0", "16000", "2",
                            "bonafide" if system == "bonafide" else "spoof",
                            system, system, "-" if system == "bonafide" else
                            "seen" if system in {"S0", "S1", "S2"} else "unseen")))


def write_protocol(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class MetricsTests(unittest.TestCase):
    def test_perfect_and_reversed_scores(self):
        self.assertAlmostEqual(compute_eer([2, 3], [-2, -1])[0], 0.0, places=10)
        self.assertAlmostEqual(compute_eer([-2, -1], [2, 3])[0], 1.0, places=10)

    def test_constant_scores_have_finite_eer(self):
        eer, threshold = compute_eer([0, 0], [0, 0])
        self.assertEqual(eer, 0.5)
        self.assertTrue(np.isfinite(threshold))

    def test_invalid_and_empty_scores(self):
        self.assertTrue(np.isnan(compute_eer([], [1])[0]))
        with self.assertRaises(ValueError):
            compute_eer([1, np.nan], [0])

    def test_summary_bonafide_uses_label_not_system_alias(self):
        rows = [row("a.wav"), row("b.wav", "S0"), row("c.wav", "S4")]
        report = summarize(np.array([3., -2., -1.]), np.array([0, 1, 1]), rows)
        self.assertAlmostEqual(report["seen"]["eer"], 0., places=10)
        self.assertAlmostEqual(report["unseen"]["eer"], 0., places=10)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_gzip_and_plain_match(self):
        rows = [row("a.wav"), row("b.wav", "S0")]
        paths = [self.root / "protocol.tsv", self.root / "protocol.tsv.gz"]
        for path in paths:
            write_protocol(path, rows)
        self.assertEqual(read_protocol(paths[0]), read_protocol(paths[1]))

    def test_invalid_labels_and_absolute_paths_are_rejected(self):
        path = self.root / "protocol.tsv"
        invalid = row("a.wav")
        invalid["label"] = "unknown"
        write_protocol(path, [invalid])
        with self.assertRaises(ValueError):
            read_protocol(path)
        write_protocol(path, [row("../outside.wav")])
        with self.assertRaises(ValueError):
            read_protocol(path)

    def test_crop_pad_and_channel_validation(self):
        path = self.root / "protocol.tsv"
        write_protocol(path, [row("audio.wav")])
        sf.write(str(self.root / "audio.wav"), np.ones((160, 2), np.float32) * .25, 16000, subtype="FLOAT")
        dataset = StereoSpoofDataset(str(path), str(self.root), target_seconds=.02, mode="eval")
        waveform, label = dataset[0]
        self.assertEqual(tuple(waveform.shape), (2, 320))
        self.assertEqual(label, 0)
        self.assertTrue(torch.equal(waveform[:, 160:], torch.zeros(2, 160)))
        sf.write(str(self.root / "audio.wav"), np.arange(640, dtype=np.float32).reshape(320, 2), 16000, subtype="FLOAT")
        cropped = StereoSpoofDataset(str(path), str(self.root), target_seconds=.01, mode="eval")[0][0]
        self.assertEqual(cropped[0, 0].item(), 160.)
        sf.write(str(self.root / "audio.wav"), np.zeros(160, np.float32), 16000)
        with self.assertRaisesRegex(RuntimeError, "stereo"):
            dataset[0]

    def test_protocol_alignment_and_strict_counts(self):
        rows = [row("a.wav"), row("b.wav", "S0"), row("c.wav", "S4", "train"), row("d.wav", "S4")]
        protocol, scores = self.root / "protocol.tsv", self.root / "scores.tsv"
        write_protocol(protocol, rows)
        with scores.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["path", "system_id", "label", "score"])
            for metadata, value in zip(rows, [2, -3, -2, -1]):
                writer.writerow([metadata["path"], metadata["system_id"], metadata["label"], value])
        report = process_one(scores, protocol)
        self.assertEqual(report["Full"]["n_spoof"], 3)
        self.assertEqual(report["Strict"]["n_spoof"], 2)
        self.assertAlmostEqual(report["Strict"]["overall"], 0., places=8)
        content = scores.read_text(encoding="utf-8")
        scores.write_text(content.replace("b.wav", "wrong.wav"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            load_and_align(scores, protocol)

    def test_legacy_alignment_rejects_wrong_labels_and_length(self):
        protocol, scores = self.root / "protocol.tsv", self.root / "scores.tsv"
        write_protocol(protocol, [row("a.wav"), row("b.wav", "S0")])
        scores.write_text("system_id\tlabel\tscore\nbonafide\tbonafide\t1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "length"):
            load_and_align(scores, protocol)
        self.assertEqual(len(load_and_align(scores, protocol, allow_partial=True)[0]), 1)
        scores.write_text("system_id\tlabel\tscore\nbonafide\tspoof\t1\nS0\tspoof\t-1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "label"):
            load_and_align(scores, protocol)

    def test_nonfinite_scores_are_rejected(self):
        protocol, scores = self.root / "protocol.tsv", self.root / "scores.tsv"
        write_protocol(protocol, [row("a.wav")])
        scores.write_text("system_id\tlabel\tscore\nbonafide\tbonafide\tnan\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            load_and_align(scores, protocol)


class CheckpointTests(unittest.TestCase):
    def test_bundled_paper_checkpoint_identity_and_inference(self):
        manifest = json.loads((ROOT / "checkpoints/manifest.json").read_text(encoding="utf-8"))
        weight = ROOT / "checkpoints" / manifest["filename"]
        self.assertEqual(hashlib.sha256(weight.read_bytes()).hexdigest(), manifest["sha256"])
        model, config, payload = load_checkpoint(weight)
        self.assertEqual(payload["epoch"], 12)
        self.assertEqual(len(model.state_dict()), 246)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 513162)
        self.assertEqual(model.input_dim, 1539)
        self.assertTrue(config["no_mel"] and config["no_ipd_stats"] and config["ipd_cos_sin"])
        self.assertNotIn("optimizer_state_dict", payload)
        with torch.no_grad():
            self.assertTrue(torch.isfinite(model(torch.zeros(1, 2, 64000))).all())

    def test_tcse_roundtrip_and_export_remove_training_state(self):
        config = json.loads((ROOT / "configs/tcse_aasist.json").read_text(encoding="utf-8"))
        torch.manual_seed(42)
        model = model_from_config(config).eval()
        self.assertEqual(model.input_dim, 1539)
        waveform = torch.randn(1, 2, 64000)
        with torch.no_grad():
            expected = model(waveform)
        self.assertEqual(tuple(expected.shape), (1, 2))
        self.assertTrue(torch.isfinite(expected).all())
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "best.pt", Path(directory) / "tcse_aasist.pt"
            config["dataset_root"] = "/private/local/audio"
            torch.save({"model_state_dict": model.state_dict(), "config": config,
                        "optimizer_state_dict": {"private": "training state"}, "epoch": 12}, source)
            metadata = export_checkpoint(source, output)
            restored, clean_config, payload = load_checkpoint(output)
            self.assertNotIn("dataset_root", clean_config)
            self.assertNotIn("optimizer_state_dict", payload)
            self.assertEqual(metadata["sha256"], hashlib.sha256(output.read_bytes()).hexdigest())
            with torch.no_grad():
                self.assertTrue(torch.equal(restored(waveform), expected))
            with self.assertRaises(FileExistsError):
                export_checkpoint(source, output)

    def test_raw_weights_require_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.pt"
            torch.save({}, path)
            with self.assertRaisesRegex(ValueError, "configuration"):
                load_checkpoint(path)

    def test_training_config_and_cli_override(self):
        args = parse_args(["--config", str(ROOT / "configs/tcse_aasist.json"),
                           "--dataset_root", "audio", "--batch_size", "2"])
        self.assertEqual(args.classifier, "aasist")
        self.assertTrue(args.no_mel and args.no_ipd_stats and args.ipd_cos_sin)
        self.assertEqual(args.batch_size, 2)
        self.assertEqual(args.patience, 5)


class DownloadTests(unittest.TestCase):
    def test_pending_manifest_does_not_make_network_request(self):
        with tempfile.TemporaryDirectory() as directory, patch("urllib.request.urlopen") as request:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text('{"status": "pending"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not been published"):
                download(manifest, Path(directory) / "unused")
            request.assert_not_called()

    def test_checksum_and_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            content = b"test checkpoint bytes"
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"status": "available", "url": "https://example.org/model.pt",
                                           "sha256": hashlib.sha256(content).hexdigest(), "filename": "model.pt"}), encoding="utf-8")
            with patch("urllib.request.urlopen", return_value=io.BytesIO(content)):
                target = download(manifest, root / "checkpoints")
            self.assertEqual(target.read_bytes(), content)
            with patch("urllib.request.urlopen") as request:
                self.assertEqual(download(manifest, root / "checkpoints"), target)
                request.assert_not_called()
            target.write_bytes(b"different bytes")
            with self.assertRaises(FileExistsError):
                download(manifest, root / "checkpoints")

    def test_bad_download_hash_leaves_no_installed_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"status": "available", "url": "https://example.org/model.pt",
                                           "sha256": "0" * 64, "filename": "model.pt"}), encoding="utf-8")
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"corrupted")):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    download(manifest, root / "checkpoints")
            self.assertFalse((root / "checkpoints/model.pt").exists())
            self.assertFalse((root / "checkpoints/model.pt.part").exists())

    def test_local_checkpoint_is_verified_without_a_public_url(self):
        with tempfile.TemporaryDirectory() as directory, patch("urllib.request.urlopen") as request:
            root = Path(directory)
            content = b"locally exported paper checkpoint"
            (root / "model.pt").write_bytes(content)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"status": "local", "url": None,
                                           "sha256": hashlib.sha256(content).hexdigest(),
                                           "filename": "model.pt"}), encoding="utf-8")
            self.assertEqual(download(manifest, root), root / "model.pt")
            request.assert_not_called()

    def test_local_manifest_without_file_does_not_attempt_a_download(self):
        with tempfile.TemporaryDirectory() as directory, patch("urllib.request.urlopen") as request:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"status": "local", "url": None,
                                           "sha256": "0" * 64, "filename": "model.pt"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not been published"):
                download(manifest, root)
            request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
