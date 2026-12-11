from collections import defaultdict
from typing import Protocol, Set, Union, cast

import torch
import torch.nn as nn
from jaxtyping import Float, Int64
from torch_geometric.data import Data
from torch_geometric.data.hetero_data import HeteroData

from gigl.src.common.models.layers.loss import ModelResultType
from gigl.src.common.types.graph_data import (
    CondensedEdgeType,
    CondensedNodeType,
    NodeId,
    NodeType,
)
from gigl.src.common.types.pb_wrappers.gbml_config import GbmlConfigPbWrapper
from gigl.src.common.types.task_inputs import (
    BatchCombinedScores,
    BatchEmbeddings,
    BatchScores,
    InputBatch,
    NodeAnchorBasedLinkPredictionTaskInputs,
)
from gigl.src.training.v1.lib.data_loaders.node_anchor_based_link_prediction_data_loader import (
    NodeAnchorBasedLinkPredictionBatch,
)
from gigl.src.training.v1.lib.data_loaders.rooted_node_neighborhood_data_loader import (
    RootedNodeNeighborhoodBatch,
)

# TODO (mkolodner-sc) Move PyG Logic to PyG-specific location


class _HasResultTypes(Protocol):
    """Shape of the `tasks` attribute `infer_task_inputs` reads."""

    @property
    def result_types(self) -> Set[ModelResultType]: ...


class _LinkPredictionModel(Protocol):
    """Structural contract for models `infer_task_inputs` can run.

    Any module exposing `decode` and `tasks.result_types` qualifies;
    no concrete model class is imported here, which keeps the module
    free of the link_prediction -> task -> infer import cycle.
    """

    def decode(
        self,
        query_embeddings: Float[torch.Tensor, "queries embedding_dim"],
        candidate_embeddings: Float[torch.Tensor, "candidates embedding_dim"],
    ) -> Float[torch.Tensor, "queries candidates"]: ...

    @property
    def tasks(self) -> _HasResultTypes: ...


def infer_training_batch(
    model: Union[torch.nn.parallel.DistributedDataParallel, nn.Module],
    training_batch: Union[
        NodeAnchorBasedLinkPredictionBatch,
        RootedNodeNeighborhoodBatch,
        Data,
        HeteroData,
    ],
    gbml_config_pb_wrapper: GbmlConfigPbWrapper,
    device: torch.device,
) -> dict[CondensedNodeType, torch.Tensor]:
    # Compute embeddings for all nodes in the main and random batches.
    if isinstance(training_batch, NodeAnchorBasedLinkPredictionBatch) or isinstance(
        training_batch, RootedNodeNeighborhoodBatch
    ):
        training_batch = training_batch.graph

    node_type_to_condensed_node_type_map = gbml_config_pb_wrapper.graph_metadata_pb_wrapper.node_type_to_condensed_node_type_map
    supervision_node_types = (
        gbml_config_pb_wrapper.task_metadata_pb_wrapper.get_supervision_edge_node_types(
            should_include_src_nodes=True,
            should_include_dst_nodes=True,
        )
    )
    output_node_types = [NodeType(node_type) for node_type in supervision_node_types]

    training_batch = training_batch.to(device=device)
    node_type_to_embeddings: dict[NodeType, torch.Tensor] = model(
        data=training_batch, output_node_types=output_node_types, device=device
    )
    return {
        node_type_to_condensed_node_type_map[node_type]: node_type_to_embeddings[
            node_type
        ]
        for node_type in node_type_to_embeddings
    }


def infer_root_embeddings(
    model: Union[torch.nn.parallel.DistributedDataParallel, nn.Module],
    graph: Union[Data, HeteroData],
    root_node_indices: Int64[torch.LongTensor, "roots"],
    gbml_config_pb_wrapper: GbmlConfigPbWrapper,
    device: torch.device,
) -> Float[torch.FloatTensor, "roots embedding_dim"]:
    batch_graph = graph.to(device=device)
    batch_root_node_indices = root_node_indices.to(device=device)
    output_node_types = list(
        gbml_config_pb_wrapper.task_metadata_pb_wrapper.get_supervision_edge_node_types(
            should_include_src_nodes=True,
            should_include_dst_nodes=False,
        )
    )
    # TODO (mkolodner) Add support for multiple root_node_indices node types in Stage 3 HGS
    if len(output_node_types) != 1:
        raise NotImplementedError(
            "Stage 3 HGS is not yet supported -- training can only be performed with one unique source node type."
        )
    node_type_to_embeddings: dict[NodeType, torch.Tensor] = model(
        data=batch_graph, output_node_types=output_node_types, device=device
    )
    out = node_type_to_embeddings[output_node_types[0]]
    embed = out[batch_root_node_indices]
    return embed


def infer_task_inputs(
    model: Union[torch.nn.parallel.DistributedDataParallel, nn.Module],
    gbml_config_pb_wrapper: GbmlConfigPbWrapper,
    main_batch: NodeAnchorBasedLinkPredictionBatch,
    random_neg_batch: RootedNodeNeighborhoodBatch,
    should_eval: bool,
    device: torch.device,
) -> NodeAnchorBasedLinkPredictionTaskInputs:
    # Initializing empty container values
    batch_scores: list[dict[CondensedEdgeType, BatchScores]] = []
    batch_combined_scores: dict[CondensedEdgeType, BatchCombinedScores] = {}

    pos_embeddings: dict[CondensedEdgeType, torch.FloatTensor] = {}
    hard_neg_embeddings: dict[CondensedEdgeType, torch.FloatTensor] = {}
    repeated_anchor_embeddings: dict[CondensedEdgeType, torch.FloatTensor] = {}

    _pos_embeddings: dict[CondensedEdgeType, list[torch.FloatTensor]] = defaultdict(
        list
    )
    _hard_neg_embeddings: dict[CondensedEdgeType, list[torch.FloatTensor]] = (
        defaultdict(list)
    )

    _positive_ids: dict[CondensedEdgeType, list[torch.LongTensor]] = defaultdict(list)
    _hard_neg_ids: dict[CondensedEdgeType, list[torch.LongTensor]] = defaultdict(list)

    # Map of Condensed Edge Type to list of num_pos_nodes for retrieval calculation
    repeated_anchor_count: dict[CondensedEdgeType, list[int]] = defaultdict(list)

    # Populate main_batch and RNN task inputs field
    input_batch = InputBatch(main_batch=main_batch, random_neg_batch=random_neg_batch)

    # Unwrap any DDP layers
    base_model = (
        model.module
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model
    )
    # Use hasattr, not isinstance against a runtime_checkable Protocol: on Python
    # 3.12+ that isinstance check uses inspect.getattr_static, which skips
    # nn.Module.__getattr__ and rejects models that hold `tasks` or `decode` as a
    # submodule.
    if not (hasattr(base_model, "decode") and hasattr(base_model, "tasks")):
        raise TypeError(
            "infer_task_inputs requires a model exposing decode() and "
            f"tasks.result_types, got {type(base_model).__name__}"
        )
    # Cast to the Protocol so ty resolves `decode` and `tasks` through its declared
    # members instead of the Tensor | Module union from nn.Module.__getattr__.
    link_prediction_model = cast(_LinkPredictionModel, base_model)
    decoder = link_prediction_model.decode
    batch_result_types = link_prediction_model.tasks.result_types

    # If we only have losses which only require the input batch, don't forward here and return the
    # input batch immediately to minimize computation we don't need, such as encoding and decoding.
    should_forward_batch: bool = (
        ModelResultType.batch_scores in batch_result_types
        or ModelResultType.batch_embeddings in batch_result_types
        or ModelResultType.batch_combined_scores in batch_result_types
        or should_eval
    )

    if not should_forward_batch:
        return NodeAnchorBasedLinkPredictionTaskInputs(
            input_batch=input_batch,
            batch_embeddings=None,
            batch_scores=batch_scores,
            batch_combined_scores=batch_combined_scores,
        )

    # Forward input batch through model

    main_embeddings: dict[CondensedNodeType, torch.Tensor] = infer_training_batch(
        model=model,
        training_batch=main_batch,
        gbml_config_pb_wrapper=gbml_config_pb_wrapper,
        device=device,
    )
    random_neg_embeddings = infer_training_batch(
        model=model,
        training_batch=random_neg_batch,
        gbml_config_pb_wrapper=gbml_config_pb_wrapper,
        device=device,
    )

    main_batch_node_id_mapping: dict[CondensedNodeType, dict[NodeId, NodeId]] = (
        main_batch.condensed_node_type_to_subgraph_id_to_global_node_id
    )
    random_negative_batch_node_id_mapping: dict[
        CondensedNodeType, dict[NodeId, NodeId]
    ] = random_neg_batch.condensed_node_type_to_subgraph_id_to_global_node_id

    # Getting all condensed anchor node types for getting query embeddings
    anchor_node_types = list(
        gbml_config_pb_wrapper.task_metadata_pb_wrapper.get_supervision_edge_node_types(
            should_include_src_nodes=True,
            should_include_dst_nodes=False,
        )
    )
    condensed_anchor_node_types = [
        gbml_config_pb_wrapper.graph_metadata_pb_wrapper.node_type_to_condensed_node_type_map[
            node_type
        ]
        for node_type in anchor_node_types
    ]
    # TODO (mkolodner-sc) Add support for multiple root_node_indices node types in Stage 3 HGS
    if len(condensed_anchor_node_types) != 1:
        raise NotImplementedError(
            "Stage 3 HGS is not yet supported -- training can only be performed with one unique source node type."
        )

    main_batch_root_node_indices = main_batch.root_node_indices.to(device=device)
    query_embeddings = main_embeddings[condensed_anchor_node_types[0]][
        main_batch_root_node_indices
    ]

    # Getting RNN Embeddings and Scores
    random_neg_root_embeddings: dict[CondensedNodeType, torch.FloatTensor] = {}
    random_neg_scores: dict[CondensedNodeType, torch.FloatTensor] = {}

    for (
        condensed_node_type
    ) in random_neg_batch.condensed_node_type_to_root_node_indices_map:
        random_neg_root_node_indices = (
            random_neg_batch.condensed_node_type_to_root_node_indices_map[
                condensed_node_type
            ].to(device=device)
        )
        random_neg_root_embeddings[condensed_node_type] = cast(
            torch.FloatTensor,
            (
                random_neg_embeddings[condensed_node_type][random_neg_root_node_indices]
                if random_neg_root_node_indices.numel()
                else random_neg_embeddings[condensed_node_type].new_empty(
                    (0, random_neg_embeddings[condensed_node_type].shape[-1])
                )
            ),
        )
        if ModelResultType.batch_scores in batch_result_types or should_eval:
            random_neg_scores[condensed_node_type] = cast(
                torch.FloatTensor,
                (
                    decoder(
                        query_embeddings,
                        random_neg_root_embeddings[condensed_node_type],
                    )
                    if random_neg_root_embeddings[condensed_node_type].numel()
                    else query_embeddings.new_empty((query_embeddings.shape[0], 0))
                ),
            )

    # Loop through all root nodes and populate ids, embeddings, and scores per condensed edge type
    for root_node_idx, root_node in enumerate(main_batch_root_node_indices):
        root_node = torch.unsqueeze(root_node, 0)  # shape=[1]
        _batch_scores: dict[CondensedEdgeType, BatchScores] = {}
        for supervision_edge_type in (
            gbml_config_pb_wrapper.task_metadata_pb_wrapper.get_supervision_edge_types()
        ):
            condensed_supervision_edge_type = gbml_config_pb_wrapper.graph_metadata_pb_wrapper.edge_type_to_condensed_edge_type_map[
                supervision_edge_type
            ]
            (
                condensed_anchor_node_type,
                condensed_supervision_target_node_type,
            ) = gbml_config_pb_wrapper.graph_metadata_pb_wrapper.condensed_edge_type_to_condensed_node_types[
                condensed_supervision_edge_type
            ]
            pos_nodes: torch.LongTensor = main_batch.pos_supervision_edge_data[  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
                condensed_supervision_edge_type
            ].root_node_to_target_node_id[root_node.item()]  # shape=[num_pos_nodes]

            hard_neg_nodes: torch.LongTensor = (
                main_batch.hard_neg_supervision_edge_data[
                    condensed_supervision_edge_type
                ].root_node_to_target_node_id[root_node.item()]  # ty: ignore[invalid-argument-type] TODO(ty-torch-keyed-access): fix ty false positives for torch-backed keyed container access.
            )  # shape=[num_hard_neg_nodes]

            repeated_anchor_count[condensed_supervision_edge_type].append(
                pos_nodes.numel()
            )

            if pos_nodes.numel():
                _pos_embeddings[condensed_supervision_edge_type].append(
                    main_embeddings[condensed_supervision_target_node_type][pos_nodes]  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type] TODO(ty-torch-tensor-specialization): fix ty Tensor vs FloatTensor/LongTensor specialization.
                )
                _positive_ids[condensed_supervision_edge_type].append(pos_nodes)

            if hard_neg_nodes.numel():
                _hard_neg_embeddings[condensed_supervision_edge_type].append(
                    main_embeddings[condensed_supervision_target_node_type][
                        hard_neg_nodes
                    ]  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type] TODO(ty-torch-tensor-specialization): fix ty Tensor vs FloatTensor/LongTensor specialization.
                )
                _hard_neg_ids[condensed_supervision_edge_type].append(hard_neg_nodes)

            # If any tasks need batch score information, decode embeddings into scores
            if ModelResultType.batch_scores in batch_result_types or should_eval:
                pos_scores = (
                    decoder(
                        main_embeddings[condensed_anchor_node_type][root_node],
                        main_embeddings[condensed_supervision_target_node_type][
                            pos_nodes
                        ],
                    )
                    if pos_nodes.numel()
                    else query_embeddings.new_empty((1, 0))
                )
                hard_neg_scores = (
                    decoder(
                        main_embeddings[condensed_anchor_node_type][root_node],
                        main_embeddings[condensed_supervision_target_node_type][
                            hard_neg_nodes
                        ],
                    )
                    if hard_neg_nodes.numel()
                    else query_embeddings.new_empty((1, 0))
                )
                random_neg_scores_root = random_neg_scores[
                    condensed_supervision_target_node_type
                ][[root_node_idx], :].to(device=device)
                _batch_scores[condensed_supervision_edge_type] = BatchScores(
                    pos_scores=pos_scores,  # ty: ignore[invalid-argument-type] TODO(ty-torch-tensor-specialization): fix ty Tensor vs FloatTensor/LongTensor specialization.
                    hard_neg_scores=hard_neg_scores,  # ty: ignore[invalid-argument-type] TODO(ty-torch-tensor-specialization): fix ty Tensor vs FloatTensor/LongTensor specialization.
                    random_neg_scores=random_neg_scores_root,  # ty: ignore[invalid-argument-type] TODO(ty-torch-tensor-specialization): fix ty Tensor vs FloatTensor/LongTensor specialization.
                )

        if ModelResultType.batch_scores in batch_result_types or should_eval:
            batch_scores.append(_batch_scores)

    # Loop through all condensed edge types and collapse lists of same type into single tensor
    for (
        supervision_edge_type
    ) in gbml_config_pb_wrapper.task_metadata_pb_wrapper.get_supervision_edge_types():
        condensed_supervision_edge_type = gbml_config_pb_wrapper.graph_metadata_pb_wrapper.edge_type_to_condensed_edge_type_map[
            supervision_edge_type
        ]
        (
            condensed_anchor_node_type,
            condensed_supervision_target_node_type,
        ) = gbml_config_pb_wrapper.graph_metadata_pb_wrapper.condensed_edge_type_to_condensed_node_types[
            condensed_supervision_edge_type
        ]
        pos_embeddings[condensed_supervision_edge_type] = cast(
            torch.FloatTensor,
            (
                torch.cat(tuple(_pos_embeddings[condensed_supervision_edge_type]))
                if len(_pos_embeddings[condensed_supervision_edge_type])
                else main_embeddings[condensed_supervision_target_node_type].new_empty(
                    (
                        0,
                        main_embeddings[condensed_supervision_target_node_type].shape[
                            -1
                        ],
                    )
                )
            ),
        )
        hard_neg_embeddings[condensed_supervision_edge_type] = cast(
            torch.FloatTensor,
            (
                torch.cat(tuple(_hard_neg_embeddings[condensed_supervision_edge_type]))
                if len(_hard_neg_embeddings[condensed_supervision_edge_type])
                else main_embeddings[condensed_supervision_target_node_type].new_empty(
                    (
                        0,
                        main_embeddings[condensed_supervision_target_node_type].shape[
                            -1
                        ],
                    )
                )
            ),
        )

        repeated_anchor_embeddings[condensed_supervision_edge_type] = (
            query_embeddings.repeat_interleave(
                torch.tensor(repeated_anchor_count[condensed_supervision_edge_type]).to(
                    device=device
                ),
                dim=0,
            )  # ty: ignore[invalid-assignment] TODO(ty-torch-tensor-specialization): fix ty Tensor vs FloatTensor/LongTensor specialization.
        )

        # If needed, calculate task inputs for retrieval loss per condensed edge type
        if ModelResultType.batch_combined_scores in batch_result_types:
            candidate_embeddings = torch.cat(
                (
                    pos_embeddings[condensed_supervision_edge_type].to(device=device),
                    hard_neg_embeddings[condensed_supervision_edge_type].to(
                        device=device
                    ),
                    random_neg_root_embeddings[
                        condensed_supervision_target_node_type
                    ].to(device=device),
                )
            )

            repeated_subgraph_query_ids = (
                main_batch_root_node_indices.repeat_interleave(
                    torch.tensor(
                        repeated_anchor_count[condensed_supervision_edge_type]
                    ).to(device=device)
                )
            )

            repeated_global_query_ids = torch.tensor(
                [
                    main_batch_node_id_mapping[condensed_anchor_node_type][
                        node_id.item()
                    ]
                    for node_id in repeated_subgraph_query_ids
                ]
            ).to(device=device)

            subgraph_positive_ids = (
                torch.cat(tuple(_positive_ids[condensed_supervision_edge_type]))
                if len(_positive_ids[condensed_supervision_edge_type])
                else torch.tensor([])
            )

            global_positive_ids = torch.tensor(
                [
                    main_batch_node_id_mapping[condensed_supervision_target_node_type][
                        node_id.item()
                    ]
                    for node_id in subgraph_positive_ids
                ]
            ).to(device=device)

            subgraph_hard_neg_ids = (
                torch.cat(tuple(_hard_neg_ids[condensed_supervision_edge_type]))
                if len(_hard_neg_ids[condensed_supervision_edge_type])
                else torch.tensor([])
            )

            global_hard_neg_ids = torch.tensor(
                [
                    main_batch_node_id_mapping[condensed_supervision_target_node_type][
                        node_id.item()
                    ]
                    for node_id in subgraph_hard_neg_ids
                ]
            ).to(device=device)

            random_neg_root_node_indices = (
                random_neg_batch.condensed_node_type_to_root_node_indices_map[
                    condensed_supervision_target_node_type
                ].to(device=device)
            )

            subgraph_random_neg_ids = (
                random_neg_root_node_indices
                if random_neg_root_node_indices.numel()
                else torch.tensor([])
            )

            global_random_neg_ids = torch.tensor(
                [
                    random_negative_batch_node_id_mapping[
                        condensed_supervision_target_node_type
                    ][node_id.item()]
                    for node_id in subgraph_random_neg_ids
                ]
            ).to(device=device)

            repeated_candidate_scores = (
                decoder(
                    repeated_anchor_embeddings[condensed_supervision_edge_type],
                    candidate_embeddings,
                )
                if repeated_anchor_embeddings[condensed_supervision_edge_type].numel()
                else candidate_embeddings.new_empty((0, candidate_embeddings.shape[0]))
            )

            batch_combined_scores[condensed_supervision_edge_type] = (
                BatchCombinedScores(
                    repeated_candidate_scores=repeated_candidate_scores,  # ty: ignore[invalid-argument-type] TODO(ty-torch-tensor-specialization): fix ty Tensor vs FloatTensor/LongTensor specialization.
                    positive_ids=global_positive_ids,  # ty: ignore[invalid-argument-type] TODO(ty-torch-tensor-specialization): fix ty Tensor vs FloatTensor/LongTensor specialization.
                    hard_neg_ids=global_hard_neg_ids,  # ty: ignore[invalid-argument-type] TODO(ty-torch-tensor-specialization): fix ty Tensor vs FloatTensor/LongTensor specialization.
                    random_neg_ids=global_random_neg_ids,  # ty: ignore[invalid-argument-type] TODO(ty-torch-tensor-specialization): fix ty Tensor vs FloatTensor/LongTensor specialization.
                    repeated_query_ids=repeated_global_query_ids,  # ty: ignore[invalid-argument-type] TODO(ty-torch-api-surface): fix ty false positives around the torch API surface.
                    num_unique_query_ids=main_batch_root_node_indices.shape[0],
                )
            )

    # Populate all computed embeddings for task input
    batch_embeddings = BatchEmbeddings(
        query_embeddings=query_embeddings,  # ty: ignore[invalid-argument-type] TODO(ty-torch-tensor-specialization): fix ty Tensor vs FloatTensor/LongTensor specialization.
        repeated_query_embeddings=repeated_anchor_embeddings,
        pos_embeddings=pos_embeddings,
        hard_neg_embeddings=hard_neg_embeddings,
        random_neg_embeddings=random_neg_root_embeddings,
    )

    return NodeAnchorBasedLinkPredictionTaskInputs(
        input_batch=input_batch,
        batch_embeddings=batch_embeddings,
        batch_scores=batch_scores,
        batch_combined_scores=batch_combined_scores,
    )
