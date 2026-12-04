from typing import Optional, Sequence

import torch

def register_feature_rows(
    lookup_id: int,
    type_key: str,
    values: Sequence[torch.Tensor],
    id_to_rows: Sequence[Optional[torch.Tensor]],
    id_offsets: Sequence[Optional[int]],
    byte_offsets: Sequence[int],
    served_row_bytes: int,
) -> None:
    """Registers (or replaces) the stores of one entity type of one feature lookup, for ``lookup_features``.

    A served row of an id is, for every store in order, the bytes of the store's row for that id at its byte offset,
    then zero padding up to ``served_row_bytes``.

    The row of an id in store ``i`` is ``id_to_rows[i][id]`` when that is given, ``id - id_offsets[i]`` when that is
    given, else ``id``.

    The tensors are referenced, not copied, so the caller must keep them unchanged.

    Args:
        lookup_id (int): The feature lookup's RPC callee id, identical on every rank.
        type_key (str): The registry key of the entity type.
        values (Sequence[torch.Tensor]): Each store's 2-D contiguous CPU values, of any dtype.
        id_to_rows (Sequence[Optional[torch.Tensor]]): Each store's contiguous 1-D int64 CPU id-to-row mapping, or
            ``None``. A store partitioned by a tensor partition book has a mapping, since its ids are arbitrary.
        id_offsets (Sequence[Optional[int]]): Each store's id offset (the first id of a range partition), or
            ``None``. A store partitioned by a range partition book has an offset, since its ids are contiguous.
            A store has at most one of a mapping and an offset; with neither, it is indexed by id.
        byte_offsets (Sequence[int]): The byte where each store's columns start in a served row. The first store
            starts at 0 and each later one where the previous one ends.
        served_row_bytes (int): The width of a served row in bytes, padding included.

    Raises:
        RuntimeError: If the sequences differ in length, if a tensor is not as described or is a lazily negated or
            conjugated view, if a store has both a mapping and an offset, if an offset is negative, if the stores are
            not adjacent from byte 0, or if they end past ``served_row_bytes``.
    """
    ...

def unregister_feature_rows(lookup_id: int) -> None:
    """Removes every entity type registered under ``lookup_id``.

    Lookups already in flight keep their tensors.

    Args:
        lookup_id (int): The feature lookup's RPC callee id.
    """
    ...
