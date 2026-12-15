"""Helpers to run a sampler's feature fetch and collation in one process, against real native servers.

A sampler is not built here: that needs a sampling RPC group of several processes. The feature fetch and the collation
only read a few attributes of the sampler, so a bare ``BaseDistNeighborSampler`` with those attributes set stands in.

Over tcp, the bare sampler talks to the native servers of the other partitions, which run in this process on loopback.
Over rpc, ``in_process_feature_rpc`` answers the feature requests of one partition from the fused stores of the others,
through the same ``FusedDistFeature`` code that a real RPC reply goes through, without a wire.
"""

import contextlib
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, Final, Optional, cast
from unittest.mock import patch

import torch
from graphlearn_torch.typing import EdgeType, NodeType

from gigl.distributed.base_sampler import BaseDistNeighborSampler
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.utils import native_feature_fetch
from gigl.distributed.utils.fused_feature import (
    FusedDistFeature,
    FusedFeatureStore,
)

# What bare_sampler sets. A test fails if a method under test starts to read another attribute of ``self``.
ATTRIBUTES_SET_BY_BARE_SAMPLER: Final[set[str]] = {
    "data",
    "device",
    "rpc_sample_callee_id",
    "dist_node_feature",
    "dist_edge_feature",
    "_feature_fetch_client",
    "_feature_type_index_by_key",
    "_stats",
    "_loop_lag_probe",
}
# What collating_sampler sets on top of that.
ATTRIBUTES_SET_BY_COLLATING_SAMPLER: Final[set[str]] = (
    ATTRIBUTES_SET_BY_BARE_SAMPLER
    | {"dist_graph", "with_edge", "edge_dir", "edge_types"}
)

# The fused node and edge feature lookups of one sampler; ``None`` for a kind the sampler does not have.
FusedFeatures = tuple[Optional[FusedDistFeature], Optional[FusedDistFeature]]


def fused_stores(
    dataset: DistDataset,
) -> tuple[dict[NodeType, FusedFeatureStore], dict[EdgeType, FusedFeatureStore]]:
    """The fused stores of a heterogeneous dataset, as the sampler's fused feature lookups hold them."""
    node_raw = cast(dict, dataset.node_features or {})
    node_packed = cast(dict, dataset.node_packed_features or {})
    node_labels = cast(dict, dataset.node_labels or {})
    edge_raw = cast(dict, dataset.edge_features or {})
    edge_packed = cast(dict, dataset.edge_packed_features or {})
    node_stores: dict[NodeType, FusedFeatureStore] = {}
    for node_type in node_raw.keys() | node_packed.keys() | node_labels.keys():
        node_stores[node_type] = FusedFeatureStore(
            node_raw.get(node_type),
            node_packed.get(node_type),
            node_labels.get(node_type),
        )
    edge_stores: dict[EdgeType, FusedFeatureStore] = {}
    for edge_type in edge_raw.keys() | edge_packed.keys():
        edge_stores[edge_type] = FusedFeatureStore(
            edge_raw.get(edge_type), edge_packed.get(edge_type)
        )
    return node_stores, edge_stores


def bare_sampler(
    dataset: DistDataset,
    client: Optional[native_feature_fetch.AsyncFeatureFetchClient] = None,
    index_by_key: Optional[dict[str, int]] = None,
    features: Optional[FusedFeatures] = None,
) -> BaseDistNeighborSampler:
    """A sampler with only the attributes that the methods under test read; see ``ATTRIBUTES_SET_BY_BARE_SAMPLER``.

    Args:
        dataset: The sampler's partition.
        client: The tcp feature fetch client, or ``None`` for rpc.
        index_by_key: The client's type index by feature type key.
        features: The fused feature lookups. By default, a lookup over every store of ``dataset``.

    Returns:
        The sampler.
    """
    sampler = BaseDistNeighborSampler.__new__(BaseDistNeighborSampler)
    sampler.data = dataset
    sampler.device = torch.device("cpu")
    sampler.rpc_sample_callee_id = 0
    if features is None:
        node_stores, edge_stores = fused_stores(dataset)
        sampler.dist_node_feature = cast(
            Any,
            SimpleNamespace(
                local_feature=node_stores, register_native_lookup=lambda: None
            ),
        )
        sampler.dist_edge_feature = cast(
            Any,
            SimpleNamespace(
                local_feature=edge_stores, register_native_lookup=lambda: None
            ),
        )
    else:
        sampler.dist_node_feature, sampler.dist_edge_feature = features
    sampler._feature_fetch_client = client
    sampler._feature_type_index_by_key = index_by_key or {}
    sampler._stats = None
    sampler._loop_lag_probe = None
    return sampler


def build_fused_features(
    dataset: DistDataset, collect_features: bool, with_edge: bool
) -> FusedFeatures:
    """The fused feature lookups that ``BaseDistNeighborSampler`` builds for ``dataset``, by its own code.

    The lookups route a remote request for partition ``i`` to the worker ``i``, for ``in_process_feature_rpc``.

    Args:
        dataset: One partition.
        collect_features: The sampler's ``collect_features``.
        with_edge: The sampler's ``with_edge``.

    Returns:
        The node and the edge lookup, each ``None`` if the sampler has none.
    """
    sampler = BaseDistNeighborSampler.__new__(BaseDistNeighborSampler)
    sampler.rpc_router = cast(
        Any, SimpleNamespace(get_to_worker=lambda partition_index: partition_index)
    )
    sampler.device = torch.device("cpu")
    sampler.with_edge = with_edge
    return sampler._build_fused_feature_lookups(dataset, collect_features)


def collating_sampler(
    template: BaseDistNeighborSampler,
    dataset: DistDataset,
    features: FusedFeatures,
    client: Optional[native_feature_fetch.AsyncFeatureFetchClient] = None,
    index_by_key: Optional[dict[str, int]] = None,
) -> BaseDistNeighborSampler:
    """A bare sampler that can run ``_collate_fn`` on the output of ``template``.

    Args:
        template: A built sampler whose graph, edge direction and edge ids setting the output comes from.
        dataset: The partition whose features are collated.
        features: The fused feature lookups of the partition, from ``build_fused_features``.
        client: The tcp feature fetch client, or ``None`` for rpc.
        index_by_key: The client's type index by feature type key.

    Returns:
        The sampler; see ``ATTRIBUTES_SET_BY_COLLATING_SAMPLER``.
    """
    sampler = bare_sampler(dataset, client, index_by_key, features)
    sampler.dist_graph = template.dist_graph
    sampler.with_edge = template.with_edge
    sampler.edge_dir = template.edge_dir
    sampler.edge_types = getattr(template, "edge_types", None)
    return sampler


@contextlib.contextmanager
def in_process_feature_rpc(
    features_by_partition: list[FusedFeatures],
) -> Iterator[list[int]]:
    """Answers the feature RPC requests of ``FusedDistFeature`` from the lookups of the other partitions, in process.

    Args:
        features_by_partition: The fused feature lookups of every partition, by partition index.

    Yields:
        A list that gets the partition of every request that was sent.
    """
    # In a real job every rank registers its lookups in the same order, so a callee id names the same kind of lookup
    # (node or edge) on every rank. Here each lookup has an id of its own, so map it back to its kind.
    kind_by_callee_id: dict[int, int] = {}
    for features in features_by_partition:
        for kind, feature in enumerate(features):
            if feature is not None:
                kind_by_callee_id[feature.rpc_callee_id] = kind
    requested_partitions: list[int] = []

    def answer(
        to_worker: int, callee_id: int, args: tuple[Any, ...]
    ) -> torch.futures.Future:
        requested_partitions.append(to_worker)
        serving_feature = features_by_partition[to_worker][kind_by_callee_id[callee_id]]
        assert serving_feature is not None
        reply: torch.futures.Future = torch.futures.Future()
        reply.set_result(serving_feature.local_get(*args))
        return reply

    with patch("gigl.distributed.utils.fused_feature.rpc_request_async", answer):
        yield requested_partitions


def build_tcp_feature_client(
    datasets: list[DistDataset], own_partition_index: int = 0
) -> tuple[native_feature_fetch.AsyncFeatureFetchClient, dict[str, int]]:
    """A feature fetch client for one partition over the native servers of all the other partitions.

    Every dataset must have a server, started with ``start_native_neighbor_server``.
    The caller closes the client.

    Args:
        datasets: Every partition, by partition index.
        own_partition_index: The partition of the client; its rows are read locally.

    Returns:
        The client and its type index by feature type key.
    """
    choices: dict[str, Any] = {}
    for partition_index, dataset in enumerate(datasets):
        choices[f"worker{partition_index}"] = (
            native_feature_fetch.feature_transport_choice(dataset, torch.device("cpu"))
        )
    peers = native_feature_fetch.resolve_feature_peers(
        choices, own_partition_index, len(datasets)
    )
    served_addresses: list[tuple[str, int]] = []
    for partition_index, dataset in enumerate(datasets):
        if partition_index != own_partition_index:
            served_addresses.append(
                cast(tuple[str, int], dataset.native_neighbor_server_address)
            )
    assert [(peer.host, peer.port) for peer in peers] == served_addresses
    built = native_feature_fetch.build_feature_fetch_client(
        datasets[own_partition_index], peers
    )
    assert built is not None
    return built


@contextlib.contextmanager
def recorded_feature_fetches(
    client: native_feature_fetch.AsyncFeatureFetchClient,
) -> Iterator[list[Any]]:
    """Records the completion of every fetch that ``client`` makes.

    Args:
        client: The client to watch.

    Yields:
        A list that gets each fetch's completion, which has the per-batch ``stats``, when the fetch is done.
    """
    completions: list[Any] = []
    original_start_fetch = client.start_fetch

    def recording_start_fetch(items_to_fetch: Any) -> Any:
        future = original_start_fetch(items_to_fetch)
        future.add_done_callback(lambda done: completions.append(done.result()))
        return future

    with patch.object(client, "start_fetch", recording_start_fetch):
        yield completions
