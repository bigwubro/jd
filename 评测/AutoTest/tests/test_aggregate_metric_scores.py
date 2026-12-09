from pathlib import Path
import sys
import tempfile
import unittest

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (str(PROJECT_ROOT), str(SCRIPTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from aggregate_metric_scores import _dataset_score_dirs  # noqa: E402


class AggregateMetricVersionFilterTests(unittest.TestCase):
    @staticmethod
    def _create_dataset(
        run_root: Path,
        name: str,
        *,
        metadata_version: str | None = None,
        resolved_version: str | None = None,
    ) -> Path:
        dataset_dir = run_root / name
        (dataset_dir / "evaluation_data" / "scores").mkdir(parents=True)
        if metadata_version is not None:
            (dataset_dir / "run_metadata.yaml").write_text(
                yaml.safe_dump({"evaluation_version": metadata_version}),
                encoding="utf-8",
            )
        if resolved_version is not None:
            (dataset_dir / "resolved_pipeline.yaml").write_text(
                yaml.safe_dump({"evaluation_version": resolved_version}),
                encoding="utf-8",
            )
        return dataset_dir

    def test_only_version_1_datasets_are_discovered(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir)
            self._create_dataset(run_root, "v1", metadata_version="1.0")
            self._create_dataset(run_root, "v2", metadata_version="2.0")
            self._create_dataset(run_root, "unknown")

            discovered = _dataset_score_dirs(run_root)

        self.assertEqual([name for name, _ in discovered], ["v1"])

    def test_resolved_pipeline_is_used_when_run_metadata_is_absent(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_root = Path(tmp_dir)
            self._create_dataset(run_root, "v1", resolved_version="1.0")

            discovered = _dataset_score_dirs(run_root)

        self.assertEqual([name for name, _ in discovered], ["v1"])


if __name__ == "__main__":
    unittest.main()
