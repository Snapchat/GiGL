import json
import os
import tempfile
from pathlib import Path
from unittest import mock

import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
from google.cloud import storage

from gigl.common import GcsUri, UriFactory
from gigl.common.data import parquet_manifest
from tests.test_assets.test_case import TestCase


def _write_parquet(path: Path, num_rows: int, row_group_size: int) -> None:
    table = pa.table({"node_id": pa.array(range(num_rows), type=pa.int64())})
    pq.write_table(table, path, row_group_size=row_group_size)


class ParquetManifestTest(TestCase):
    def setUp(self) -> None:
        super().setUp()
        self._temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp_dir.cleanup)
        self.root = Path(self._temp_dir.name)
        # Written out of order to check that listing sorts.
        _write_parquet(self.root / "part-00001-of-00002.parquet", 5, 5)
        _write_parquet(self.root / "part-00000-of-00002.parquet", 25, 10)
        (self.root / "notes.txt").write_text("not parquet")
        self.fs = pafs.LocalFileSystem()
        self.path = str(self.root)

    def test_write_manifest_records_row_groups_and_skips_other_files(self) -> None:
        manifest = parquet_manifest.write_manifest(UriFactory.create_uri(self.root))
        expected_files = {
            "part-00000-of-00002.parquet": {
                "row_groups": [10, 10, 5],
                "size_bytes": os.path.getsize(
                    self.root / "part-00000-of-00002.parquet"
                ),
            },
            "part-00001-of-00002.parquet": {
                "row_groups": [5],
                "size_bytes": os.path.getsize(
                    self.root / "part-00001-of-00002.parquet"
                ),
            },
        }
        self.assertEqual(manifest["version"], parquet_manifest.MANIFEST_VERSION)
        self.assertEqual(manifest["files"], expected_files)
        on_disk = json.loads(
            (self.root / parquet_manifest.MANIFEST_FILE_NAME).read_text()
        )
        self.assertEqual(on_disk, manifest)

    def test_list_parquet_files_is_sorted_and_excludes_manifest(self) -> None:
        parquet_manifest.write_manifest(UriFactory.create_uri(self.root))
        files = parquet_manifest.list_parquet_files(self.fs, self.path)
        self.assertEqual(
            [file.path for file in files],
            [
                f"{self.path}/part-00000-of-00002.parquet",
                f"{self.path}/part-00001-of-00002.parquet",
            ],
        )

    def test_read_manifest_row_groups_follows_file_order(self) -> None:
        parquet_manifest.write_manifest(UriFactory.create_uri(self.root))
        files = parquet_manifest.list_parquet_files(self.fs, self.path)
        self.assertEqual(
            parquet_manifest.read_manifest_row_groups(self.fs, self.path, files),
            [[10, 10, 5], [5]],
        )
        self.assertEqual(
            parquet_manifest.read_manifest_row_groups(
                self.fs, self.path, list(reversed(files))
            ),
            [[5], [10, 10, 5]],
        )

    def test_read_manifest_row_groups_raises_when_manifest_is_missing(self) -> None:
        files = parquet_manifest.list_parquet_files(self.fs, self.path)
        with self.assertRaises(FileNotFoundError):
            parquet_manifest.read_manifest_row_groups(self.fs, self.path, files)

    def test_read_manifest_row_groups_raises_on_unknown_version(self) -> None:
        (self.root / parquet_manifest.MANIFEST_FILE_NAME).write_text(
            json.dumps({"version": 999, "files": {}})
        )
        with self.assertRaises(ValueError):
            parquet_manifest.read_manifest_row_groups(self.fs, self.path, [])

    def test_read_manifest_row_groups_raises_when_files_changed(self) -> None:
        parquet_manifest.write_manifest(UriFactory.create_uri(self.root))
        _write_parquet(self.root / "part-00002-of-00002.parquet", 3, 3)
        files = parquet_manifest.list_parquet_files(self.fs, self.path)
        with self.assertRaises(ValueError):
            parquet_manifest.read_manifest_row_groups(self.fs, self.path, files)

    def test_read_manifest_row_groups_raises_when_a_file_size_changed(self) -> None:
        parquet_manifest.write_manifest(UriFactory.create_uri(self.root))
        # Same name and row count, different size.
        _write_parquet(self.root / "part-00001-of-00002.parquet", 5, 1)
        files = parquet_manifest.list_parquet_files(self.fs, self.path)
        with self.assertRaisesRegex(ValueError, "bytes"):
            parquet_manifest.read_manifest_row_groups(self.fs, self.path, files)


class GcsParquetManifestTest(TestCase):
    def _parquet_data(self, table: pa.Table, row_group_size: int) -> bytes:
        sink = pa.BufferOutputStream()
        pq.write_table(table, sink, row_group_size=row_group_size)
        return sink.getvalue().to_pybytes()

    def _listed_blob(self, name: str, data: bytes) -> storage.Blob:
        bucket = storage.Bucket(mock.Mock(), name="test-bucket")
        blob = bucket.blob(name, generation=1234)
        blob._set_properties({"size": str(len(data)), "generation": "1234"})
        return blob

    def test_single_range_reads_row_groups(self) -> None:
        data = self._parquet_data(pa.table({"node_id": list(range(25))}), 10)
        blob = self._listed_blob("data/part-0.parquet", data)
        with mock.patch.object(
            blob, "download_as_bytes", return_value=data
        ) as download:
            self.assertEqual(parquet_manifest._read_gcs_row_groups(blob), [10, 10, 5])
        download.assert_called_once()
        self.assertEqual(download.call_args.kwargs["if_generation_match"], 1234)

    def test_oversized_footer_reads_same_generation(self) -> None:
        table = pa.table({"node_id": [1, 2]}).replace_schema_metadata(
            {b"padding": b"x" * (80 * 1024)}
        )
        data = self._parquet_data(table, 1)
        blob = self._listed_blob("data/part-0.parquet", data)

        def download_range(*, start: int, end: int, **kwargs: object) -> bytes:
            return data[start : end + 1]

        with mock.patch.object(
            blob, "download_as_bytes", side_effect=download_range
        ) as download:
            self.assertEqual(parquet_manifest._read_gcs_row_groups(blob), [1, 1])

        first, second = download.call_args_list
        footer_size = int.from_bytes(data[-8:-4], "little") + 8
        self.assertEqual(first.kwargs["start"], len(data) - 64 * 1024)
        self.assertEqual(second.kwargs["start"], len(data) - footer_size)
        self.assertEqual(first.kwargs["if_generation_match"], 1234)
        self.assertEqual(second.kwargs["if_generation_match"], 1234)

    @mock.patch.object(parquet_manifest.storage, "Client")
    def test_gcs_manifest_uses_sorted_listing_metadata(self, client: mock.Mock) -> None:
        first_data = self._parquet_data(pa.table({"node_id": [0, 1, 2]}), 2)
        second_data = self._parquet_data(pa.table({"node_id": [0]}), 1)
        first = self._listed_blob("data/part-0.parquet", first_data)
        second = self._listed_blob("data/part-1.parquet", second_data)
        ignored = first.bucket.blob("data/_row_counts.json")
        client.return_value.list_blobs.return_value = [second, ignored, first]
        uri = GcsUri("gs://test-bucket/data/")
        with (
            mock.patch.object(first, "download_as_bytes", return_value=first_data),
            mock.patch.object(second, "download_as_bytes", return_value=second_data),
        ):
            manifest = parquet_manifest.build_manifest(uri)
        client.return_value.list_blobs.assert_called_once_with(
            "test-bucket", prefix="data/", delimiter="/"
        )
        self.assertEqual(list(manifest["files"]), ["part-0.parquet", "part-1.parquet"])
        self.assertEqual(
            manifest["files"],
            {
                "part-0.parquet": {"row_groups": [2, 1], "size_bytes": len(first_data)},
                "part-1.parquet": {"row_groups": [1], "size_bytes": len(second_data)},
            },
        )
        client.return_value.list_blobs.return_value = []
        with self.assertRaises(FileNotFoundError):
            parquet_manifest.build_manifest(uri)
