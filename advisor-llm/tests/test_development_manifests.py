"""N2: the three development manifests and the runner's offline preflight."""

import contextlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts" / "run_experiment.py")
EXPERIMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT)
MANIFEST_SPEC = importlib.util.spec_from_file_location(
    "create_experiment_manifest", ROOT / "scripts" / "create_experiment_manifest.py"
)
MANIFEST = importlib.util.module_from_spec(MANIFEST_SPEC)
MANIFEST_SPEC.loader.exec_module(MANIFEST)

from dataset import frozen_profile_inventory, load_frozen_split


SOURCES = {
    "goodreads": "GOODREADS",
    "librarything": "LIBRARYTHING",
    "suggestmeabook": "REDDIT_SUGGESTMEABOOK",
}


@contextlib.contextmanager
def reddit_development_root(*, with_parquet=True):
    """The versioned Reddit development files, relocated with the project root.

    The 101 MB parquet is ignored by Git. The loader only checks that post_path
    exists and never reads it, so an empty placeholder represents it. BASE_DIR
    follows the copy, keeping the project-relative root datasets/suggestmeabook.
    """
    source = ROOT / "datasets" / "suggestmeabook"
    rows = [
        json.loads(line)
        for line in (source / "development.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    with tempfile.TemporaryDirectory() as directory:
        project = Path(directory).resolve()
        root = project / "datasets" / "suggestmeabook"
        for relative in ["development.jsonl", *(row["profile_path"] for row in rows if row["profile_path"])]:
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, root / relative)
        if with_parquet:
            for relative in {row["post_path"] for row in rows}:
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).touch()
        with patch("dataset.frozen_split.BASE_DIR", project):
            yield root


@contextlib.contextmanager
def development_root(source):
    if source == "suggestmeabook":
        with reddit_development_root() as root:
            yield root
    else:
        yield ROOT / "datasets" / source


def manifest_file(source):
    return ROOT / "manifests" / "development" / f"{source}.json"


def load_manifest(source):
    return json.loads(manifest_file(source).read_text(encoding="utf-8"))


def preflight(manifest, *arguments):
    """Run the runner entrypoint in preflight mode; it must never prepare or run."""
    stdout, stderr = io.StringIO(), io.StringIO()
    with (
        tempfile.TemporaryDirectory() as directory,
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
        patch.object(EXPERIMENT, "prepare_episode", side_effect=AssertionError("Q0 prepared")),
        patch.object(EXPERIMENT, "run_experiment", side_effect=AssertionError("experiment run")),
    ):
        directory = Path(directory)
        if isinstance(manifest, dict):
            path = directory / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
        else:
            path = manifest
        output_dir = directory / "out"
        status = EXPERIMENT.main([
            "--manifest", str(path),
            "--policies", "LLM_ADVISOR_POLICY",
            "--output-dir", str(output_dir),
            "--preflight",
            *arguments,
        ])
        created = output_dir.exists()
    return status, stdout.getvalue(), stderr.getvalue(), created


class DevelopmentManifestTests(unittest.TestCase):
    def test_each_manifest_freezes_the_complete_development_split(self):
        for source, dataset in SOURCES.items():
            with self.subTest(source=source), development_root(source) as root:
                manifest = load_manifest(source)
                split = load_frozen_split(root, "development")
                record_ids = [request["source"]["record_id"] for request in split["requests"]]

                self.assertEqual(len(record_ids), 10)
                self.assertEqual(manifest["dataset"], dataset)
                self.assertEqual(manifest["phase"], "DEVELOPMENT")
                self.assertEqual(manifest["source_inventory"], {
                    "dataset_root": f"datasets/{source}",
                    "split": "development",
                    "path": f"datasets/{source}/development.jsonl",
                    "records": 10,
                    "sha256": split["sha256"],
                    "profiles": frozen_profile_inventory(split, record_ids),
                })
                self.assertIsNone(manifest["profile_history_inventory"])
                self.assertEqual(manifest["selection"], {
                    "method": "complete_frozen_split",
                    "seed": None,
                    "records": 10,
                    "record_ids": record_ids,
                })
                self.assertEqual(manifest["replications"], {"count": 3, "seeds": [42, 43, 44]})
                self.assertEqual(manifest["planned_episodes"], 30)

    def test_documented_command_regenerates_each_manifest_exactly(self):
        for source in SOURCES:
            with (
                self.subTest(source=source),
                tempfile.TemporaryDirectory() as directory,
                development_root(source) as root,
            ):
                output = Path(directory) / f"{source}.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    status = MANIFEST.main([
                        "--dataset-root", str(root),
                        "--split", "development", "--size", "10", "--output", str(output),
                    ])
                self.assertEqual(status, 0)
                self.assertEqual(output.read_bytes(), manifest_file(source).read_bytes())

    def test_complete_selection_accepts_only_the_whole_split(self):
        for arguments, message in (
            (["--size", "9"], "--size must be 10"),
            (["--size", "10", "--profile-availability", "QUERY_ONLY"], "cannot be filtered"),
        ):
            with self.subTest(arguments=arguments), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "manifest.json"
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    status = MANIFEST.main([
                        "--dataset-root", str(ROOT / "datasets" / "librarything"),
                        "--split", "development", "--output", str(output), *arguments,
                    ])
                self.assertEqual(status, 1)
                self.assertIn(message, stderr.getvalue())
                self.assertFalse(output.exists())

    def test_manifests_cover_three_distinct_sources(self):
        manifests = [load_manifest(source) for source in SOURCES]
        self.assertEqual({manifest["dataset"] for manifest in manifests}, set(SOURCES.values()))
        self.assertEqual(
            {manifest["source_inventory"]["dataset_root"] for manifest in manifests},
            {f"datasets/{source}" for source in SOURCES},
        )

    def test_runner_preflight_accepts_each_manifest_without_preparation(self):
        for source, dataset in SOURCES.items():
            with self.subTest(source=source), development_root(source) as root:
                status, stdout, stderr, created = preflight(
                    manifest_file(source), "--dataset-root", str(root)
                )

                self.assertEqual(status, 0, stderr)
                self.assertIn(f"dataset: {dataset} | phase: DEVELOPMENT", stdout)
                self.assertIn(f"inventory: datasets/{source}/development.jsonl", stdout)
                self.assertIn("episodes: 30 | runs: 30 (LLM_ADVISOR_POLICY)", stdout)
                self.assertFalse(created)

    def test_runner_requires_the_reddit_parquet(self):
        with reddit_development_root(with_parquet=False) as root:
            status, _, stderr, created = preflight(
                manifest_file("suggestmeabook"), "--dataset-root", str(root)
            )

        self.assertEqual(status, 1)
        self.assertIn("post_path does not exist: posts/0000.parquet", stderr)
        self.assertFalse(created)


class DevelopmentPreflightRejectionTests(unittest.TestCase):
    def assert_rejected(self, manifest, message, *arguments):
        status, _, stderr, created = preflight(manifest, *arguments)
        self.assertEqual(status, 1)
        self.assertIn(message, stderr)
        self.assertFalse(created)

    def test_a_manifest_mixing_sources_is_rejected(self):
        foreign_id = load_manifest("librarything")["selection"]["record_ids"][0]
        mixed = load_manifest("goodreads")
        mixed["selection"]["record_ids"][0] = foreign_id
        self.assert_rejected(mixed, "not in the frozen split")

        relabeled = load_manifest("goodreads")
        relabeled["dataset"] = "LIBRARYTHING"
        self.assert_rejected(relabeled, "manifest.dataset does not match")

    def test_a_manifest_with_fewer_than_ten_requests_is_rejected(self):
        shorter = load_manifest("goodreads")
        shorter["selection"]["record_ids"].pop()
        shorter["selection"]["records"] = 9
        shorter["planned_episodes"] = 27
        self.assert_rejected(shorter, "must list every split request")

        miscounted = load_manifest("goodreads")
        miscounted["selection"]["record_ids"].pop()
        miscounted["selection"]["records"] = 9
        self.assert_rejected(miscounted, "planned_episodes must equal")

    def test_an_altered_split_or_profile_is_rejected(self):
        source_root = ROOT / "datasets" / "goodreads"
        rows = [
            json.loads(line)
            for line in (source_root / "development.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        linked = next(row for row in rows if row["profile_path"])
        for alteration in ("NONE", "SPLIT", "PROFILE"):
            with self.subTest(alteration=alteration), tempfile.TemporaryDirectory(dir=ROOT) as directory:
                root = Path(directory) / "goodreads"
                for relative in ["development.jsonl"] + [
                    path for row in rows for path in (row["post_path"], row["profile_path"]) if path
                ]:
                    (root / relative).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source_root / relative, root / relative)
                if alteration == "SPLIT":
                    altered = [dict(row) for row in rows]
                    altered[0]["text"] += " "
                    (root / "development.jsonl").write_text(
                        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in altered),
                        encoding="utf-8",
                    )
                if alteration == "PROFILE":
                    profile = json.loads((root / linked["profile_path"]).read_text(encoding="utf-8"))
                    profile["about_me"] = "altered"
                    (root / linked["profile_path"]).write_text(json.dumps(profile), encoding="utf-8")

                arguments = ("--dataset-root", str(root))
                if alteration == "NONE":
                    status, _, stderr, _ = preflight(manifest_file("goodreads"), *arguments)
                    self.assertEqual(status, 0, stderr)
                elif alteration == "SPLIT":
                    self.assert_rejected(
                        manifest_file("goodreads"), "Frozen split does not match", *arguments
                    )
                else:
                    self.assert_rejected(
                        manifest_file("goodreads"), "Frozen profiles do not match", *arguments
                    )


if __name__ == "__main__":
    unittest.main()
