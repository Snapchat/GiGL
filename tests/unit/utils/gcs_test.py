from io import BytesIO
from unittest.mock import MagicMock, patch

from absl.testing import absltest
from google.cloud.storage.blob import Blob
from google.cloud.storage.bucket import Bucket
from google.cloud.storage.client import Client

from gigl.common import GcsUri
from gigl.common.utils.gcs import GcsUtils
from tests.test_assets.test_case import TestCase


def _make_fake_blob(name: str, storage: set[str]) -> MagicMock:
    blob = MagicMock(spec=Blob)
    blob.name = name
    blob.delete.side_effect = lambda **_: storage.discard(name)
    return blob


class _FakeBucket:
    """In-memory bucket whose list_blobs filters real object names by prefix."""

    def __init__(self, storage: set[str]):
        self._storage = storage

    def list_blobs(self, prefix: str = "") -> list[MagicMock]:
        return [
            _make_fake_blob(name, self._storage)
            for name in sorted(self._storage)
            if name.startswith(prefix)
        ]


class TestGcsUtils(TestCase):
    def _delete_in_fake_bucket(self, objects: set[str], gcs_path: str) -> set[str]:
        mock_client = MagicMock(spec=Client)
        mock_client.project = "test-project"
        mock_client.bucket.return_value = _FakeBucket(objects)
        with patch("gigl.common.utils.gcs.storage.Client", return_value=mock_client):
            GcsUtils().delete_files_in_bucket_dir(GcsUri(gcs_path))
        return objects

    def test_delete_dir_leaves_sibling_prefixes(self):
        for gcs_path in ("gs://bucket/job", "gs://bucket/job/"):
            remaining = self._delete_in_fake_bucket(
                {"job/a.txt", "job/nested/b.txt", "job_other/c.txt", "job2/d.txt"},
                gcs_path,
            )
            self.assertEqual(remaining, {"job_other/c.txt", "job2/d.txt"})

    def test_delete_single_file(self):
        remaining = self._delete_in_fake_bucket(
            {"dir/file.txt", "dir/file.txt.bak", "dir/other.txt"},
            "gs://bucket/dir/file.txt",
        )
        self.assertEqual(remaining, {"dir/file.txt.bak", "dir/other.txt"})

    def test_delete_bucket_root(self):
        for gcs_path in ("gs://bucket", "gs://bucket/"):
            remaining = self._delete_in_fake_bucket({"a.txt", "dir/b.txt"}, gcs_path)
            self.assertEqual(remaining, set())

    @patch("gigl.common.utils.gcs.storage")
    def test_upload_from_filelike(self, mock_storage_client):
        # Mock the GCS client, bucket, and blob
        mock_client = MagicMock(spec=Client)
        mock_client.project = "test-project"
        mock_bucket = MagicMock(spec=Bucket)
        mock_blob = MagicMock(spec=Blob)

        mock_storage_client.Client.return_value = mock_client
        mock_client.bucket.return_value = mock_bucket
        mock_bucket.blob.return_value = mock_blob

        # Create a file-like object
        filelike = BytesIO(b"test content")

        # Define GCS URI
        gcs_uri = GcsUri("gs://test-bucket/test-path/test-file.txt")

        # Call the function
        gcs_utils = GcsUtils()
        gcs_utils.upload_from_filelike(gcs_uri, filelike)

        # Assertions
        mock_client.bucket.assert_called_once_with("test-bucket")
        mock_bucket.blob.assert_called_once_with("test-path/test-file.txt")
        mock_blob.upload_from_file.assert_called_once_with(
            filelike, content_type="application/octet-stream"
        )

    def test_init_succeeds_when_client_has_no_project(self):
        # storage.Client(project=None) with an explicit None is a documented
        # "no project" mode where client.project is None. GcsUtils must still
        # be constructible in that mode (it is the default code path, e.g.
        # FileLoader() with no project).
        mock_client = MagicMock(spec=Client)
        mock_client.project = None

        with patch("gigl.common.utils.gcs.storage.Client", return_value=mock_client):
            gcs_utils = GcsUtils()

        self.assertIsNotNone(gcs_utils)

    def test_delete_files_in_bucket_dir(self):
        # Mock the GCS client, bucket, and blob
        mock_client = MagicMock(spec=Client)
        mock_client.project = "test-project"
        mock_bucket = MagicMock(spec=Bucket)

        non_existent_bucket = "test-bucket"

        # Mock the blobs in the bucket
        mock_file1 = MagicMock(spec=Blob)
        mock_file2 = MagicMock(spec=Blob)
        mock_file3 = MagicMock(spec=Blob)
        for index, mock_file in enumerate([mock_file1, mock_file2, mock_file3]):
            mock_file.name = f"test-path/file{index}.txt"
        mock_blobs = [
            mock_file1,
            mock_file2,
            mock_file3,
        ]
        # Since this will always return 3 blobs, delete_files_in_bucket_dir should throw assertion error
        # since it wont be able to validate deletion of all blobs
        mock_bucket.list_blobs.return_value = mock_blobs
        mock_client.bucket.return_value = mock_bucket

        with patch("gigl.common.utils.gcs.storage.Client", return_value=mock_client):
            # Define GCS URI
            gcs_uri = GcsUri(f"gs://{non_existent_bucket}/test-path/")

            # Call the function
            gcs_utils = GcsUtils()

            # This fails because we are simulating that there are still files in the bucket
            self.assertRaises(
                AssertionError, gcs_utils._delete_files_in_bucket_dir, gcs_uri
            )

            # Called once for checking what to delete, and once for checking if deletion was successful
            self.assertEqual(mock_bucket.list_blobs.call_count, 2)

            # We will simulate delete failing first time, and then succeeding
            mock_file1.reset_mock()  # Reset counts
            mock_file1.delete.side_effect = [Exception("Delete failed"), None]
            # We will also simulate list_blobs to return an empty list the second time its called to simulate successful deletion
            # the first time it will still return the 3 blobs
            mock_bucket.list_blobs.side_effect = [
                [mock_file1, mock_file2, mock_file3],  # First call returns 3 blobs
                [
                    mock_file1
                ],  # Seconds call returns 1 blob, which is the one that failed to delete first time
                [],  # Third call returns empty list, simulating successful deletion
            ]
            gcs_utils.delete_files_in_bucket_dir(gcs_uri)
            self.assertEqual(
                mock_file1.delete.call_count, 2
            )  # Fails first time, succeeds second time


if __name__ == "__main__":
    absltest.main()
