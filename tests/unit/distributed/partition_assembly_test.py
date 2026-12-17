import contextlib
import os
import tempfile
from typing import Iterator
from unittest import mock

import torch
from parameterized import param, parameterized

from gigl.distributed.dist_partitioner import (
    DistPartitioner,
    _allocate_joined,
    _write_chunks_into,
)
from gigl.utils.share_memory import is_disk_backed
from tests.test_assets.test_case import TestCase


def _received_chunks(
    num_nodes: int, num_chunks: int, seed: int
) -> list[tuple[torch.Tensor, ...]]:
    # (features, labels, node ids) per chunk, with ids shuffled across chunks as the exchange delivers them.
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randperm(num_nodes, generator=generator)
    features = ids.float().unsqueeze(1).repeat(1, 3)
    labels = ids.unsqueeze(1)
    return [
        (feature_chunk, label_chunk, id_chunk)
        for feature_chunk, label_chunk, id_chunk in zip(
            features.chunk(num_chunks), labels.chunk(num_chunks), ids.chunk(num_chunks)
        )
    ]


class PartitionAssemblyTest(TestCase):
    def setUp(self) -> None:
        self._spill_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._spill_dir.cleanup)

    @contextlib.contextmanager
    def _spill_env(self, enabled: bool, min_bytes: int = 1) -> Iterator[None]:
        # Spilling is read from env vars, so also clear any spill dir set in the developer's environment.
        with mock.patch.dict(
            os.environ, {"GIGL_TENSOR_SPILL_MIN_BYTES": str(min_bytes)}
        ):
            if enabled:
                os.environ["GIGL_TENSOR_SPILL_DIR"] = self._spill_dir.name
            else:
                os.environ.pop("GIGL_TENSOR_SPILL_DIR", None)
            yield

    @parameterized.expand(
        [
            param("in_ram", spill=False, block_bytes=1 << 30),
            param("on_disk_one_block", spill=True, block_bytes=1 << 30),
            param("on_disk_many_blocks", spill=True, block_bytes=40),
        ]
    )
    def test_assemble_node_chunks_sorts_by_node_id(
        self, _, spill: bool, block_bytes: int
    ) -> None:
        chunks = _received_chunks(num_nodes=1000, num_chunks=7, seed=1)

        with (
            self._spill_env(spill),
            mock.patch(
                "gigl.distributed.dist_partitioner._ORDERED_BLOCK_BYTES",
                block_bytes,
            ),
        ):
            assembled = DistPartitioner()._assemble_node_chunks(
                chunks, [0, 1, 2], node_id_position=2
            )
        features, labels, ids = assembled[0], assembled[1], assembled[2]

        self.assertEqual(chunks, [])
        self.assertEqual(is_disk_backed(features), spill)
        torch.testing.assert_close(ids, torch.arange(1000), rtol=0, atol=0)
        torch.testing.assert_close(
            features, torch.arange(1000).float().unsqueeze(1).repeat(1, 3)
        )
        torch.testing.assert_close(labels, torch.arange(1000).unsqueeze(1))

    def test_results_are_disk_backed_when_spilling(self) -> None:
        with self._spill_env(True):
            assembled = DistPartitioner()._assemble_node_chunks(
                _received_chunks(num_nodes=1000, num_chunks=7, seed=2),
                [0, 2],
                node_id_position=2,
            )

        for result in assembled.values():
            self.assertTrue(is_disk_backed(result))
        torch.testing.assert_close(assembled[2], torch.arange(1000))

    def test_assemble_node_chunks_places_features_and_labels_in_shared_memory(
        self,
    ) -> None:
        # min_bytes=1 puts every tensor at or above the threshold, so allocate_preshared does not
        # hand back a plain tensor.
        chunks = _received_chunks(num_nodes=1000, num_chunks=7, seed=4)

        with self._spill_env(False):
            assembled = DistPartitioner()._assemble_node_chunks(
                chunks, [0, 1, 2], node_id_position=2
            )

        self.assertTrue(assembled[0].is_shared())
        self.assertTrue(assembled[1].is_shared())
        self.assertFalse(assembled[2].is_shared())
        # A second share_memory_() must hand back the same storage: GLT's Feature does this.
        data_pointer = assembled[0].data_ptr()
        self.assertEqual(assembled[0].share_memory_().data_ptr(), data_pointer)
        torch.testing.assert_close(assembled[2], torch.arange(1000), rtol=0, atol=0)
        torch.testing.assert_close(
            assembled[0], torch.arange(1000).float().unsqueeze(1).repeat(1, 3)
        )
        torch.testing.assert_close(assembled[1], torch.arange(1000).unsqueeze(1))

    def test_assemble_node_chunks_spills_when_only_some_fields_are_large(self) -> None:
        # Features (12000 B) spill; labels and ids (8000 B each) stay in RAM. Labels come first so
        # the first destination is in RAM while a later one is on disk.
        chunks = _received_chunks(num_nodes=1000, num_chunks=7, seed=3)

        with self._spill_env(True, min_bytes=10000):
            assembled = DistPartitioner()._assemble_node_chunks(
                chunks, [1, 0, 2], node_id_position=2
            )
        labels, features, ids = assembled[1], assembled[0], assembled[2]

        self.assertTrue(is_disk_backed(features))
        self.assertFalse(is_disk_backed(labels))
        self.assertFalse(is_disk_backed(ids))
        torch.testing.assert_close(ids, torch.arange(1000), rtol=0, atol=0)
        torch.testing.assert_close(
            features, torch.arange(1000).float().unsqueeze(1).repeat(1, 3)
        )
        torch.testing.assert_close(labels, torch.arange(1000).unsqueeze(1))

    def test_assemble_node_chunks_falls_back_to_block_fill_when_shared_memory_lands_on_disk(
        self,
    ) -> None:
        # The first spill attempt fails, so the all-RAM branch is taken. Then the cgroup looks full,
        # so allocate_preshared puts the scattered features on disk instead of in memory.
        chunks = _received_chunks(num_nodes=1000, num_chunks=7, seed=8)

        with (
            self._spill_env(True),
            mock.patch(
                "gigl.distributed.dist_partitioner.allocate_disk_backed",
                return_value=None,
            ),
            mock.patch(
                "gigl.utils.share_memory.available_memory_bytes", return_value=0
            ),
            mock.patch(
                "gigl.distributed.dist_partitioner._write_chunks_into"
            ) as write_chunks_into,
        ):
            assembled = DistPartitioner()._assemble_node_chunks(
                chunks, [0, 1, 2], node_id_position=2
            )

        write_chunks_into.assert_not_called()
        self.assertEqual(chunks, [])
        self.assertTrue(is_disk_backed(assembled[0]))
        torch.testing.assert_close(assembled[2], torch.arange(1000), rtol=0, atol=0)
        torch.testing.assert_close(
            assembled[0], torch.arange(1000).float().unsqueeze(1).repeat(1, 3)
        )
        torch.testing.assert_close(assembled[1], torch.arange(1000).unsqueeze(1))

    @parameterized.expand(
        [
            param("in_chunk_order", scattered=False),
            param("to_scattered_rows", scattered=True),
        ]
    )
    def test_write_chunks_into(self, _, scattered: bool) -> None:
        chunks = _received_chunks(num_nodes=1000, num_chunks=7, seed=5)
        joined = {
            field: torch.cat([chunk[field] for chunk in chunks]) for field in (0, 2)
        }
        destination_rows = None
        expected = joined
        if scattered:
            destination_rows = torch.randperm(
                1000, generator=torch.Generator().manual_seed(9)
            )
            expected = {}
            for field, tensor in joined.items():
                expected[field] = torch.empty_like(tensor)
                expected[field][destination_rows] = tensor
        destinations = {field: torch.empty_like(joined[field]) for field in (0, 2)}

        _write_chunks_into(chunks, destinations, destination_rows)

        self.assertEqual(chunks, [])
        for field, reference in expected.items():
            torch.testing.assert_close(destinations[field], reference, rtol=0, atol=0)

    @parameterized.expand(
        [
            param("in_shared_memory", spill=False),
            param("on_disk", spill=True),
        ]
    )
    def test_allocate_joined_in_order_is_preshared(self, _, spill: bool) -> None:
        # Edge chunks are (features, packed features) here; only the order the chunks arrive in matters.
        chunks = _received_chunks(num_nodes=1000, num_chunks=7, seed=6)
        expected = {
            field: torch.cat([chunk[field] for chunk in chunks]) for field in (0, 1)
        }

        # min_bytes=1 puts every tensor at or above the threshold, so allocate_preshared does not
        # hand back a plain tensor.
        with self._spill_env(spill):
            assembled = _allocate_joined(chunks, [0, 1], scattered=False)
            _write_chunks_into(chunks, assembled)

        self.assertEqual(chunks, [])
        for field, reference in expected.items():
            self.assertTrue(assembled[field].is_shared())
            self.assertEqual(is_disk_backed(assembled[field]), spill)
            torch.testing.assert_close(assembled[field], reference, rtol=0, atol=0)
        # A second share_memory_() must hand back the same storage: GLT's Feature does this.
        data_pointer = assembled[0].data_ptr()
        self.assertEqual(assembled[0].share_memory_().data_ptr(), data_pointer)

    def test_allocate_joined_checks_the_total_shared_size(self) -> None:
        # Features are 12000 B and labels 8000 B. /dev/shm has room for either alone above the
        # 2 GiB reserve, but not for both.
        chunks = _received_chunks(num_nodes=1000, num_chunks=7, seed=10)
        free_bytes = 2 * 2**30 + 15000

        with (
            self._spill_env(False),
            mock.patch(
                "gigl.utils.share_memory.os.statvfs",
                return_value=mock.Mock(f_bavail=free_bytes, f_frsize=1),
            ),
        ):
            with self.assertRaises(RuntimeError):
                _allocate_joined(chunks, [0, 1], scattered=True)
            # Either one alone fits.
            _allocate_joined(chunks, [0], scattered=True)

    def test_allocate_joined_skips_the_check_for_small_or_plain_tensors(self) -> None:
        # Nothing reaches shared memory: features and labels are below the threshold and the ids
        # are plain. A full /dev/shm must not block that.
        chunks = _received_chunks(num_nodes=1000, num_chunks=7, seed=11)

        with (
            self._spill_env(False, min_bytes=1 << 20),
            mock.patch(
                "gigl.utils.share_memory.os.statvfs",
                return_value=mock.Mock(f_bavail=0, f_frsize=1),
            ),
        ):
            assembled = _allocate_joined(
                chunks, [0, 1, 2], scattered=True, plain_positions=frozenset({2})
            )

        for tensor in assembled.values():
            self.assertFalse(tensor.is_shared())
