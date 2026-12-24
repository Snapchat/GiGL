"""Discovery of the neighbor servers by ``NativeFetchDistPPRNeighborSampler``, and the producer's TCP preconditions."""

import os
from typing import Optional
from unittest.mock import MagicMock, patch

import torch
import torch.multiprocessing as mp
from absl.testing import absltest
from graphlearn_torch.distributed import barrier, shutdown_rpc

from gigl.distributed.base_dist_loader import BaseDistLoader
from gigl.distributed.constants import (
    PPR_NEIGHBOR_TRANSPORT_ENV,
)
from gigl.distributed.dist_dataset import DistDataset
from gigl.distributed.dist_ppr_sampler import DistPPRNeighborSampler
from gigl.distributed.native_fetch_ppr_sampler import NativeFetchDistPPRNeighborSampler
from gigl.distributed.native_neighbor_server import (
    start_native_neighbor_server,
    stop_native_neighbor_server,
)
from gigl.distributed.sampler_options import (
    KHopNeighborSamplerOptions,
    PPRSamplerOptions,
)
from gigl.distributed.utils import get_free_port
from tests.test_assets.distributed.multi_partition_graph import (
    HETEROGENEOUS_EDGE_TYPES,
    build_heterogeneous_partition,
    init_partition_rpc,
    run_with_timeout,
    total_degree_tensors,
)
from tests.test_assets.test_case import TestCase

_NUM_NEIGHBORS = 100


def _sampler_kwargs(dataset: DistDataset) -> dict:
    return dict(
        data=dataset,
        num_neighbors={edge_type: [5] for edge_type in HETEROGENEOUS_EDGE_TYPES},
        with_edge=True,
        concurrency=1,
        device=torch.device("cpu"),
        degree_tensors=total_degree_tensors("heterogeneous"),
        num_neighbors_per_hop=_NUM_NEIGHBORS,
        include_sampled_edges=True,
    )


def _check_discovery_raises_on_every_rank(rank: int, master_port: int) -> None:
    def check() -> None:
        dataset = build_heterogeneous_partition(rank, 2)
        try:
            if rank == 0:
                start_native_neighbor_server(
                    dataset, serve_features=False, advertised_host="127.0.0.1"
                )
            init_partition_rpc(rank, 2, master_port)
            plain = DistPPRNeighborSampler(**_sampler_kwargs(dataset))
            raised = False
            try:
                NativeFetchDistPPRNeighborSampler(**_sampler_kwargs(dataset))
            except RuntimeError:
                raised = True
            assert raised, f"rank {rank} did not raise"
            barrier()
            plain.shutdown_loop()
        finally:
            shutdown_rpc()
            stop_native_neighbor_server(dataset)

    run_with_timeout(check)


class NativeFetchPPRSamplerTest(TestCase):
    def test_discovery_raises_on_every_rank_when_a_rank_has_no_server(self) -> None:
        mp.spawn(
            _check_discovery_raises_on_every_rank, args=(get_free_port(),), nprocs=2
        )


class CreateMpProducerTransportTest(TestCase):
    def _producer_transport(
        self,
        sampler_options: PPRSamplerOptions | KHopNeighborSamplerOptions,
        server_address: Optional[tuple[str, int]] = ("127.0.0.1", 1),
        with_weight: bool = False,
    ) -> object:
        dataset = MagicMock()
        dataset.degree_tensor = torch.ones(4, dtype=torch.int32)
        dataset.native_neighbor_server_address = server_address
        sampling_config = MagicMock()
        sampling_config.with_weight = with_weight
        with (
            patch(
                "gigl.distributed.base_dist_loader.DistSamplingProducer"
            ) as producer_class,
            patch.object(BaseDistLoader, "create_colocated_channel"),
        ):
            BaseDistLoader.create_mp_producer(
                dataset=dataset,
                sampler_input=MagicMock(),
                sampling_config=sampling_config,
                worker_options=MagicMock(),
                sampler_options=sampler_options,
                channel_name="test",
            )
        return producer_class.call_args.kwargs["neighbor_transport"]

    def test_tcp_that_cannot_work_fails_before_spawning_workers(self) -> None:
        with patch.dict(os.environ, {PPR_NEIGHBOR_TRANSPORT_ENV: "tcp"}):
            with self.assertRaises(ValueError):
                self._producer_transport(PPRSamplerOptions(), server_address=None)
            with self.assertRaises(ValueError):
                self._producer_transport(PPRSamplerOptions(), with_weight=True)


if __name__ == "__main__":
    absltest.main()
