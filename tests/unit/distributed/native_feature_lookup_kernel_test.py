"""The native feature lookup must serve exactly the rows ``FusedFeatureStore.cpu_get`` serves."""

from typing import Callable, Optional, cast

import torch
from absl.testing import absltest
from gigl_core import feature_lookup
from graphlearn_torch.data import Feature
from graphlearn_torch.partition.partition_book import OffsetId2Index

from gigl.distributed.utils.fused_feature import FusedFeatureStore
from tests.test_assets.test_case import TestCase

_LOOKUP_ID = 8101
_TYPE_KEY = "user"
_NUM_ROWS = 6

# Registered by importing ``gigl_core.feature_lookup``. The cast gives the operator its schema's types, which ``ty``
# cannot infer from an ``OpOverloadPacket``; TorchScript resolves this global to the operator itself.
_lookup_features = cast(
    Callable[[int, str, torch.Tensor], torch.Tensor],
    torch.ops.gigl_core.lookup_features,
)


def _register(
    lookup_id: int,
    type_key: str,
    node_labels: Optional[Feature],
    raw: Optional[Feature],
    packed: Optional[Feature],
    served_row_bytes: int,
) -> None:
    """Registers the stores of a fused store in the order of its served row: labels, raw, then sidecar."""
    values: list[torch.Tensor] = []
    id_to_rows: list[Optional[torch.Tensor]] = []
    id_offsets: list[Optional[int]] = []
    byte_offsets: list[int] = []
    byte_offset = 0
    for store in (node_labels, raw, packed):
        if store is None:
            continue
        values.append(store.feature_tensor)
        if isinstance(store.id2index, OffsetId2Index):
            id_to_rows.append(None)
            id_offsets.append(store.id2index.offset)
        else:
            id_to_rows.append(store.id2index)
            id_offsets.append(None)
        byte_offsets.append(byte_offset)
        byte_offset += (
            store.feature_tensor.shape[1] * store.feature_tensor.element_size()
        )
    feature_lookup.register_feature_rows(
        lookup_id=lookup_id,
        type_key=type_key,
        values=values,
        id_to_rows=id_to_rows,
        id_offsets=id_offsets,
        byte_offsets=byte_offsets,
        served_row_bytes=served_row_bytes,
    )


@torch.jit.script
def _scripted_lookup(lookup_id: int, type_key: str, ids: torch.Tensor) -> torch.Tensor:
    return _lookup_features(lookup_id, type_key, ids)


class NativeFeatureLookupTest(TestCase):
    def tearDown(self) -> None:
        feature_lookup.unregister_feature_rows(_LOOKUP_ID)
        super().tearDown()

    def _stores(
        self, raw_dtype: torch.dtype, id2index: object
    ) -> tuple[Feature, Feature, Feature]:
        node_labels = Feature(
            torch.arange(_NUM_ROWS * 2).reshape(_NUM_ROWS, 2) * 3,
            id2index=id2index,
            with_gpu=False,
            dtype=torch.int64,
        )
        raw = Feature(
            torch.randn(_NUM_ROWS, 3),
            id2index=id2index,
            with_gpu=False,
            dtype=raw_dtype,
        )
        packed = Feature(
            torch.randint(0, 255, (_NUM_ROWS, 3)),
            id2index=id2index,
            with_gpu=False,
            dtype=torch.uint8,
        )
        return node_labels, raw, packed

    def test_matches_cpu_get_with_tensor_id_to_row(self) -> None:
        id_to_row = torch.tensor([4, 0, 5, 1, 3, 2])
        node_labels, raw, packed = self._stores(torch.float32, id_to_row)
        fused = FusedFeatureStore(raw, packed, node_labels)
        ids = torch.tensor([5, 0, 3, 3, 1])
        expected = fused.cpu_get(ids)
        _register(_LOOKUP_ID, _TYPE_KEY, node_labels, raw, packed, expected.shape[1])

        served = _lookup_features(_LOOKUP_ID, _TYPE_KEY, ids)

        self.assertTrue(torch.equal(served, expected))
        # 16 label bytes, 12 raw bytes and 3 sidecar bytes, padded to 8-byte alignment.
        self.assertEqual(served.shape, (5, 32))

    def test_matches_cpu_get_with_offset_id_to_row(self) -> None:
        offset = 100
        node_labels, raw, packed = self._stores(torch.bfloat16, OffsetId2Index(offset))
        fused = FusedFeatureStore(raw, packed, node_labels)
        ids = torch.tensor([105, 100, 103, 103])
        expected = fused.cpu_get(ids)
        _register(_LOOKUP_ID, _TYPE_KEY, node_labels, raw, packed, expected.shape[1])

        served = _lookup_features(_LOOKUP_ID, _TYPE_KEY, ids)

        self.assertTrue(torch.equal(served, expected))

    def test_torchscript_function_serves_the_same_rows(self) -> None:
        node_labels, raw, packed = self._stores(torch.float32, None)
        fused = FusedFeatureStore(raw, packed, node_labels)
        ids = torch.tensor([2, 4, 0])
        expected = fused.cpu_get(ids)
        _register(_LOOKUP_ID, _TYPE_KEY, node_labels, raw, packed, expected.shape[1])

        self.assertTrue(
            torch.equal(_scripted_lookup(_LOOKUP_ID, _TYPE_KEY, ids), expected)
        )

    def test_unregistered_key_raises_and_unregister_removes_registration(self) -> None:
        node_labels, raw, packed = self._stores(torch.float32, None)
        served_row_bytes = (
            FusedFeatureStore(raw, packed, node_labels)
            .cpu_get(torch.tensor([0]))
            .shape[1]
        )
        ids = torch.tensor([0])
        with self.assertRaises(RuntimeError):
            _lookup_features(_LOOKUP_ID, _TYPE_KEY, ids)

        _register(_LOOKUP_ID, _TYPE_KEY, node_labels, raw, packed, served_row_bytes)
        _lookup_features(_LOOKUP_ID, _TYPE_KEY, ids)
        with self.assertRaises(RuntimeError):
            _lookup_features(_LOOKUP_ID, "other_type", ids)

        feature_lookup.unregister_feature_rows(_LOOKUP_ID)
        with self.assertRaises(RuntimeError):
            _lookup_features(_LOOKUP_ID, _TYPE_KEY, ids)


if __name__ == "__main__":
    absltest.main()
