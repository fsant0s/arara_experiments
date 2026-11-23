"""N2: development manifest contracts and the runner's offline preflight."""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXPERIMENT = load_script("run_experiment")
MANIFEST = load_script("create_experiment_manifest")

from dataset import load_frozen_split
from frozen_split_fixtures import frozen_row, write_frozen_source


SOURCES = {
    "goodreads": "GOODREADS",
    "librarything": "LIBRARYTHING",
    "suggestmeabook": "REDDIT_SUGGESTMEABOOK",
}


def manifest_file(source):
    return ROOT / "manifests" / "development" / f"{source}.json"


def load_manifest(source):
    return json.loads(manifest_file(source).read_text(encoding="utf-8"))


def synthetic_rows(source):
    dataset = SOURCES[source]
    rows = []
    profiles = {}
    for index in range(10):
        linked = source != "librarything" and index < 5
        record_id = f"request-{index}"
        post_path = "posts/0000.parquet" if source == "suggestmeabook" else f"posts/{index}.html"
        profile_path = None
        if linked and source == "goodreads":
            user_id = 1000 + index
            profile_path = f"profiles/{user_id}.json"
            profiles[profile_path] = {
                "user_id": user_id,
                "name": f"Synthetic Reader {index}",
                "recent_updates": [{
                    "book_title": "Dune",
                    "text": (
                        f"Synthetic Reader {index} rated a book it was amazing "
                        "Dune by Frank Herbert Want to Read"
                    ),
                }],
            }
        elif linked:
            profile_path = f"profiles/{record_id}.json"
            profiles[profile_path] = {
                "schema_version": 1,
                "dataset": dataset,
                "profile_id": record_id,
                "books": [{
                    "book_id": f"REDDIT:{record_id}:1",
                    "title": "Dune",
                    "author": "Frank Herbert",
                }],
                "source_post_ids": [f"older-{index}"],
            }
        rows.append(frozen_row(
            dataset,
            record_id,
            post_path=post_path,
            profile_path=profile_path,
            title=f"Request {index}",
            text="Recommend a synthetic book.",
        ))
    return rows, profiles


@contextlib.contextmanager
def development_root(source, *, with_posts=True):
    rows, profiles = synthetic_rows(source)
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        root = Path(directory) / source
        write_frozen_source(
            root,
            rows,
            profiles=profiles,
            posts=None if with_posts else set(),
        )
        yield root


def create_frozen_manifest(root, *, output=None):
    output = Path(output) if output else Path(root).parent / "manifest.json"
    with contextlib.redirect_stdout(io.StringIO()):
        status = MANIFEST.main([
            "--dataset-root", str(root),
            "--split", "development",
            "--size", "10",
            "--output", str(output),
        ])
    if status != 0:
        raise AssertionError(f"manifest creation failed with status {status}")
    return output, json.loads(output.read_text(encoding="utf-8"))


def create_manifest_then_remove_reddit_parquet(root):
    post = Path(root) / "posts" / "0000.parquet"
    post.parent.mkdir(parents=True, exist_ok=True)
    post.write_text("synthetic post", encoding="utf-8")
    path, manifest = create_frozen_manifest(root)
    post.unlink()
    return path, manifest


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
            path = Path(manifest)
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
    def test_versioned_manifests_cover_the_complete_declared_splits(self):
        for source, dataset in SOURCES.items():
            with self.subTest(source=source):
                rows = [
                    json.loads(line)
                    for line in (ROOT / "datasets" / source / "development.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                ]
                manifest = load_manifest(source)
                record_ids = [row["request_id"].partition(":")[2] for row in rows]
                profile_paths = {row["profile_path"] for row in rows if row["profile_path"]}

                self.assertEqual(len(rows), 10)
                self.assertEqual(manifest["dataset"], dataset)
                self.assertEqual(manifest["phase"], "DEVELOPMENT")
                self.assertEqual(manifest["source_inventory"]["records"], 10)
                self.assertEqual(
                    manifest["source_inventory"]["path"],
                    f"datasets/{source}/development.jsonl",
                )
                self.assertEqual(
                    manifest["source_inventory"]["sha256"],
                    MANIFEST.file_sha256(
                        ROOT / "datasets" / source / "development.jsonl"
                    ),
                )
                self.assertEqual(
                    {item["path"] for item in manifest["source_inventory"]["profiles"]},
                    profile_paths,
                )
                self.assertTrue(all(
                    len(item["sha256"]) == 64
                    for item in manifest["source_inventory"]["profiles"]
                ))
                self.assertEqual(manifest["selection"]["record_ids"], record_ids)
                self.assertEqual(manifest["replications"], {"count": 3, "seeds": [42, 43, 44]})
                self.assertEqual(manifest["planned_episodes"], 30)

    def test_manifest_command_is_deterministic_for_each_synthetic_source(self):
        for source in SOURCES:
            with self.subTest(source=source), development_root(source) as root:
                first = root.parent / "first.json"
                second = root.parent / "second.json"
                create_frozen_manifest(root, output=first)
                create_frozen_manifest(root, output=second)
                self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_complete_selection_accepts_only_the_whole_split(self):
        with development_root("librarything") as root:
            for arguments, message in (
                (["--size", "9"], "--size must be 10"),
                (["--size", "10", "--profile-availability", "QUERY_ONLY"], "cannot be filtered"),
            ):
                with self.subTest(arguments=arguments), tempfile.TemporaryDirectory() as directory:
                    output = Path(directory) / "manifest.json"
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        status = MANIFEST.main([
                            "--dataset-root", str(root),
                            "--split", "development",
                            "--output", str(output),
                            *arguments,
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

    def test_runner_preflight_accepts_each_synthetic_manifest_without_preparation(self):
        for source, dataset in SOURCES.items():
            with self.subTest(source=source), development_root(source) as root:
                path, _ = create_frozen_manifest(root)
                status, stdout, stderr, created = preflight(
                    path, "--dataset-root", str(root)
                )
                self.assertEqual(status, 0, stderr)
                self.assertIn(f"dataset: {dataset} | phase: DEVELOPMENT", stdout)
                self.assertIn("episodes: 30 | runs: 30 (LLM_ADVISOR_POLICY)", stdout)
                self.assertFalse(created)

    def test_runner_requires_the_reddit_parquet(self):
        with development_root("suggestmeabook", with_posts=False) as root:
            _, manifest = create_manifest_then_remove_reddit_parquet(root)
            status, _, stderr, created = preflight(
                manifest, "--dataset-root", str(root)
            )
        self.assertEqual(status, 1)
        self.assertIn("post_path does not exist: posts/0000.parquet", stderr)
        self.assertFalse(created)


class DevelopmentPreflightRejectionTests(unittest.TestCase):
    def assert_rejected(self, manifest, root, message):
        status, _, stderr, created = preflight(
            manifest, "--dataset-root", str(root)
        )
        self.assertEqual(status, 1)
        self.assertIn(message, stderr)
        self.assertFalse(created)

    def test_a_manifest_mixing_sources_is_rejected(self):
        with development_root("goodreads") as goodreads, development_root("librarything") as librarything:
            _, manifest = create_frozen_manifest(goodreads)
            load_frozen_split(librarything, "development")
            manifest["selection"]["record_ids"][0] = "not-present"
            self.assert_rejected(manifest, goodreads, "not in the frozen split")

            _, relabeled = create_frozen_manifest(
                goodreads, output=goodreads.parent / "other.json"
            )
            relabeled["dataset"] = "LIBRARYTHING"
            self.assert_rejected(relabeled, goodreads, "manifest.dataset does not match")

    def test_a_manifest_with_fewer_than_ten_requests_is_rejected(self):
        with development_root("goodreads") as root:
            _, shorter = create_frozen_manifest(root)
            shorter["selection"]["record_ids"].pop()
            shorter["selection"]["records"] = 9
            shorter["planned_episodes"] = 27
            self.assert_rejected(shorter, root, "must list every split request")

            _, miscounted = create_frozen_manifest(
                root, output=root.parent / "other.json"
            )
            miscounted["selection"]["record_ids"].pop()
            miscounted["selection"]["records"] = 9
            self.assert_rejected(miscounted, root, "planned_episodes must equal")

    def test_an_altered_split_or_profile_is_rejected(self):
        for alteration in ("NONE", "SPLIT", "PROFILE"):
            with self.subTest(alteration=alteration), development_root("goodreads") as root:
                _, manifest = create_frozen_manifest(root)
                if alteration == "SPLIT":
                    split_path = root / "development.jsonl"
                    rows = [json.loads(line) for line in split_path.read_text().splitlines()]
                    rows[0]["text"] += " "
                    split_path.write_text(
                        "".join(json.dumps(row) + "\n" for row in rows),
                        encoding="utf-8",
                    )
                if alteration == "PROFILE":
                    profile_path = root / "profiles" / "1000.json"
                    profile = json.loads(profile_path.read_text(encoding="utf-8"))
                    profile["about_me"] = "altered"
                    profile_path.write_text(json.dumps(profile), encoding="utf-8")

                if alteration == "NONE":
                    status, _, stderr, _ = preflight(
                        manifest, "--dataset-root", str(root)
                    )
                    self.assertEqual(status, 0, stderr)
                elif alteration == "SPLIT":
                    self.assert_rejected(manifest, root, "Frozen split does not match")
                else:
                    self.assert_rejected(manifest, root, "Frozen profiles do not match")


if __name__ == "__main__":
    unittest.main()
