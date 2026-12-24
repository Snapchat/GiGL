"""Sampler factory helpers shared across sampling producers."""

import random
import time
from collections.abc import Sequence
from multiprocessing.process import BaseProcess
from typing import Optional, Union

import torch
from graphlearn_torch.channel import ChannelBase
from graphlearn_torch.distributed import (
    DistDataset,
    MpDistSamplingWorkerOptions,
    RemoteDistSamplingWorkerOptions,
)
from graphlearn_torch.sampler import EdgeSamplerInput, NodeSamplerInput, SamplingConfig
from graphlearn_torch.typing import NodeType

from gigl.distributed.constants import FeatureTransport, NeighborTransport
from gigl.distributed.dist_neighbor_sampler import DistNeighborSampler
from gigl.distributed.dist_ppr_sampler import DistPPRNeighborSampler
from gigl.distributed.sampler import ABLPNodeSamplerInput
from gigl.distributed.sampler_options import (
    KHopNeighborSamplerOptions,
    PPRSamplerOptions,
    SamplerOptions,
)

SamplerInput = Union[NodeSamplerInput, EdgeSamplerInput, ABLPNodeSamplerInput]
"""Union of all supported sampler input types."""

SamplerRuntime = Union[DistNeighborSampler, DistPPRNeighborSampler]
"""Union of all supported GiGL sampler runtime types."""


def create_dist_sampler(
    *,
    data: DistDataset,
    sampling_config: SamplingConfig,
    worker_options: Union[MpDistSamplingWorkerOptions, RemoteDistSamplingWorkerOptions],
    channel: ChannelBase,
    sampler_options: SamplerOptions,
    degree_tensors: Optional[Union[torch.Tensor, dict[NodeType, torch.Tensor]]],
    current_device: torch.device,
    neighbor_transport: Optional[NeighborTransport] = None,
    feature_transport: Optional[FeatureTransport] = None,
) -> SamplerRuntime:
    """Create a GiGL sampler runtime for one channel on one worker.

    Args:
        data: The distributed dataset containing graph topology and features.
        sampling_config: Configuration for sampling behavior (neighbors, edges, etc.).
        worker_options: Worker-level options (RPC settings, device placement, concurrency).
        channel: The communication channel for passing sampled messages.
        sampler_options: Algorithm-specific options (k-hop or PPR).
        degree_tensors: Pre-computed degree tensors required by PPR sampling.
            Must not be ``None`` when ``sampler_options`` is :class:`PPRSamplerOptions`.
        current_device: The device on which sampling will run.
        neighbor_transport: How a PPR sampler fetches neighbor rows of other partitions.

            ``NeighborTransport.TCP`` builds :class:`NativeFetchDistPPRNeighborSampler`.

            ``None`` and ``NeighborTransport.RPC`` build :class:`DistPPRNeighborSampler`.

            K-hop sampling ignores it.

            The environment is not read here; the caller resolves it once and passes it in.
        feature_transport: How the sampler fetches feature rows of other partitions.

            ``FeatureTransport.TCP`` is passed on to the k-hop and the PPR sampler.

            ``None`` (and ``RPC``, which callers pass as ``None``) adds no keyword, so the sampler is built exactly as
            before.

            The environment is not read here; the caller resolves it once and passes it in.

    Returns:
        A configured sampler runtime: :class:`DistNeighborSampler`,
        :class:`DistPPRNeighborSampler`, or :class:`NativeFetchDistPPRNeighborSampler`
        (a subclass of the PPR sampler).

    Raises:
        NotImplementedError: If ``sampler_options`` is an unsupported type.

    Note:
        When ``sampling_config.seed`` is unset we draw one here, per worker. The seed
        belongs to the process that samples rather than to the config: the config is shared
        across ranks in Graph Store mode and compared for equality, so a value drawn while
        building it would differ per rank and be rejected.

        A seed is a large performance win, not just a determinism knob. GLT's
        ``CPURandomSampler::UniformSample`` reads
        ``RandomSeedManager::getInstance().getSeed()`` on **every** call, and that call
        happens once per source row of a batch:

        - https://github.com/alibaba/graphlearn-for-pytorch/blob/88ff111ac0d9e45c6c9d2d18cfc5883dca07e9f9/graphlearn_torch/csrc/cpu/random_sampler.cc#L144
        - https://github.com/alibaba/graphlearn-for-pytorch/blob/88ff111ac0d9e45c6c9d2d18cfc5883dca07e9f9/graphlearn_torch/csrc/cpu/random_sampler.cc#L165

        The ``std::mt19937`` it feeds is ``thread_local static``, so after the first call
        the read is discarded -- but it still runs. With no seed set, ``getSeed()``
        constructs a ``std::random_device`` and draws from it, about 5 us of real work per
        source row for a value that is thrown away:

        - https://github.com/alibaba/graphlearn-for-pytorch/blob/88ff111ac0d9e45c6c9d2d18cfc5883dca07e9f9/graphlearn_torch/include/common.h#L48-L56

        For the production use case we see up to 7x speed up, and 29x speedup in local
        testing.

        Passing the seed to the sampler is what sets it: GLT calls
        ``RandomSeedManager::getInstance().setSeed`` from ``NeighborSampler.__init__`` only
        when the seed is not ``None``. That manager is process-global and the generator it
        feeds is ``thread_local``, so the first sampler built on a worker thread fixes that
        thread's stream. Per-channel seeds therefore are not a determinism guarantee.

        TODO(kmonte): Drop this workaround if GLT ever hoists the ``getSeed()`` call out
        of ``CPURandomSampler::UniformSample`` and into the engine initializer, so the
        unseeded path stops paying per-row entropy.
    """
    shared_sampler_kwargs = dict(
        data=data,
        num_neighbors=sampling_config.num_neighbors,
        with_edge=sampling_config.with_edge,
        with_neg=sampling_config.with_neg,
        with_weight=sampling_config.with_weight,
        edge_dir=sampling_config.edge_dir,
        collect_features=sampling_config.collect_features,
        channel=channel,
        concurrency=worker_options.worker_concurrency,
        device=current_device,
        seed=(
            sampling_config.seed
            if sampling_config.seed is not None
            else random.getrandbits(32)
        ),
    )
    if feature_transport is not None:
        shared_sampler_kwargs["feature_transport"] = feature_transport
    if isinstance(sampler_options, KHopNeighborSamplerOptions):
        sampler: SamplerRuntime = DistNeighborSampler(
            **shared_sampler_kwargs,
        )
    elif isinstance(sampler_options, PPRSamplerOptions):
        assert degree_tensors is not None
        sampler_class: type[DistPPRNeighborSampler]
        if neighbor_transport is NeighborTransport.TCP:
            # Imported here, not at module level: the module loads the native extension, and a job that
            # does not select the TCP transport must not load it.
            from gigl.distributed.native_fetch_ppr_sampler import (
                NativeFetchDistPPRNeighborSampler,
            )

            sampler_class = NativeFetchDistPPRNeighborSampler
        else:
            sampler_class = DistPPRNeighborSampler
        sampler = sampler_class(
            **shared_sampler_kwargs,
            alpha=sampler_options.alpha,
            eps=sampler_options.eps,
            max_ppr_nodes=sampler_options.max_ppr_nodes,
            enable_residual_topup=sampler_options.enable_residual_topup,
            max_fetch_iterations=sampler_options.max_fetch_iterations,
            num_neighbors_per_hop=sampler_options.num_neighbors_per_hop,
            typed_channel_ratios=sampler_options.typed_channel_ratios,
            include_sampled_edges=sampler_options.include_sampled_edges,
            terminal_node_types=sampler_options.traversal_options.terminal_node_types,
            degree_tensors=degree_tensors,
        )
    else:
        raise NotImplementedError(
            f"Unsupported sampler options type: {type(sampler_options)}"
        )
    return sampler


def join_workers_with_shared_deadline(
    workers: Sequence[BaseProcess], timeout: float
) -> None:
    """Joins the workers, waiting at most ``timeout`` seconds in total.

    The deadline is shared by all workers, unlike GLT's shutdown, which waits ``timeout`` for each worker.

    A worker that is mid-sample (for example, blocked sending to a full channel because the consumer stopped early)
    never reads the stop command, so a per-worker wait costs ``len(workers) * timeout`` before the caller can
    terminate the stragglers.

    Workers still alive at the deadline are left running; the caller is responsible for terminating them.

    Args:
        workers: The worker processes to join.
        timeout: The total number of seconds to wait across all workers.
    """
    deadline = time.monotonic() + timeout
    for worker in workers:
        worker.join(timeout=max(0.0, deadline - time.monotonic()))
