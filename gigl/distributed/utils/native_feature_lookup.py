"""Serve remote feature requests with a native row gather instead of GLT's Python callee.

A ``FusedDistFeature`` sends each remote feature request as a Python RPC to GLT's ``RpcFeatureLookupCallee``, which
runs ``FusedFeatureStore.cpu_get``. torch RPC holds the interpreter lock while it unpickles such a request, runs the
callee and pickles the reply, so a sampling worker serves them one at a time, and slower while its own sampling holds
the lock. A native request is instead sent as a TorchScript RPC function that calls
``torch.ops.gigl_core.lookup_features``, a C++ gather (``gigl-core/core/sampling/feature_lookup.cpp``) that builds
the same ``uint8`` rows as ``cpu_get``. The serving side runs C++ on the RPC thread with no Python and no interpreter
lock, and the reply, one ``uint8`` tensor, is received without unpickling Python objects.

Local rows are read in Python as before (``DistFeature._local_selecting_get``): a feature gather has no random
stream to share with the remote path, and reading the stores directly gives the raw, sidecar and node label rows
without the extra copy that splitting a fused byte row into contiguous outputs would cost.

The switch is the native neighbor lookup's (``NATIVE_NEIGHBOR_LOOKUP_ENV``, on by default): with it on, samplers use
both native lookups; with it off, neither.

How the pieces fit together
---------------------------

Registering a lookup's stores and reading them live in different files, joined by the lookup's RPC callee id and a
type key::

    Setup, once per sampler
      BaseDistNeighborSampler.__init__            gigl/distributed/base_sampler.py
        -> build_fused_dist_feature               fused_feature.py; rpc_register returns the callee id,
                                                  identical on every rank
        -> _enable_native_feature_lookup_on_all_ranks
                                                  base_sampler.py (a collective)
             -> FusedDistFeature.register_native_lookup
                                                  fused_feature.py; never raises
                  -> register_type_rows           this module; compiles _serve_remote_lookup in this process
                       -> registerFeatureRows (C++)
                                                  feature_lookup.{h,cpp}: process-global registry keyed by
                                                  (callee id, type key)
             -> all_gather                        a lookup is native only if every rank registered it

    Remote read (ids a peer owns)
      FusedDistFeature._remote_selecting_get -> lookup_remote -> torch RPC ----> peer's RPC thread
        -> TorchScript _serve_remote_lookup   compiled in that process by its own registration; found by name
        -> torch.ops.gigl_core.lookup_features -> registry -> gather         no Python, no interpreter lock
      uint8 rows <- torch RPC <---------------------------------------------- back on the caller:
        FusedDistFeature._stitch_fused, unchanged, as for a reply of GLT's callee

The files are ``gigl/distributed/base_sampler.py`` (the all-ranks agreement), ``gigl/distributed/utils/fused_feature.py``
(the served row layout, registration and the request), this module (the Python API),
``gigl-core/core/sampling/python_feature_lookup.cpp`` (the torch operator and the pybind functions) and
``gigl-core/core/sampling/feature_lookup.{h,cpp}`` (the registry and the gather).

Registration keeps references to the dataset's tensors; nothing is copied. Entries are removed only if registration
fails on any rank, so they live as long as the process.

Served rows are byte-identical to ``FusedFeatureStore.cpu_get`` for every request a sampler sends: ids its partition
book routes to the server. For an id the server's store does not hold, the native gather raises where Python indexing
may wrap a negative row.
"""

from typing import Callable, Final, Optional, Union, cast

import torch
from gigl_core import feature_lookup as native_lookup
from graphlearn_torch.data import Feature
from graphlearn_torch.partition.partition_book import OffsetId2Index
from graphlearn_torch.typing import EdgeType, NodeType
from torch.distributed import rpc

# The registry key of homogeneous data. Every heterogeneous key is non-empty (see ``_type_key``), so none equals it.
_HOMOGENEOUS_TYPE_KEY: Final[str] = ""

# Registered by importing ``gigl_core.feature_lookup``. The cast gives the operator its schema's types; TorchScript
# resolves this global to the operator itself.
_lookup_features_op = cast(
    Callable[[int, str, torch.Tensor], torch.Tensor],
    torch.ops.gigl_core.lookup_features,
)

_compiled_lookup_function: Optional[torch.jit.ScriptFunction] = None


def _type_key(input_type: Optional[Union[NodeType, EdgeType]]) -> str:
    """The registry key of an entity type: ``""`` for homogeneous data, else each name prefixed by its length.

    A length prefix makes the key unambiguous whatever characters the names contain: two different types never share
    a key. Node and edge types are registered by separate lookups, under separate callee ids.

    Example:
        >>> _type_key(None)
        ''
        >>> _type_key("user")
        '4:user'
        >>> _type_key(("user", "to", "story"))
        '4:user2:to5:story'
        >>> _type_key(("a-b", "c", "d")) == _type_key(("a", "b-c", "d"))
        False

    Args:
        input_type (Optional[Union[NodeType, EdgeType]]): The node or edge type, or ``None`` for homogeneous data.

    Returns:
        str: The registry key.
    """
    if input_type is None:
        return _HOMOGENEOUS_TYPE_KEY
    names: list[str] = []
    if isinstance(input_type, str):
        names.append(input_type)
    else:
        names.extend(input_type)
    return "".join(f"{len(name)}:{name}" for name in names)


def _serve_remote_lookup(
    lookup_id: int, type_key: str, ids: torch.Tensor
) -> torch.Tensor:
    """The function the server runs for a native feature request; compiled by ``_load_lookup_function``.

    This wrapper exists because ``torch.jit.script`` cannot compile a ``torch.ops`` packet directly, and ``rpc_async``
    does not treat a ``torch.ops`` op as a builtin (it would pickle it as a Python call, taking the interpreter lock on
    the server), so the scripted wrapper gives RPC a ``ScriptFunction`` with a qualified name.

    Args:
        lookup_id (int): The feature lookup's RPC callee id.
        type_key (str): The registry key of the entity type, from ``_type_key``.
        ids (torch.Tensor): Ids the server owns, int64 on the CPU.

    Returns:
        torch.Tensor: The served ``uint8`` rows, as ``FusedFeatureStore.cpu_get`` returns them.
    """
    return _lookup_features_op(lookup_id, type_key, ids)


def _load_lookup_function() -> torch.jit.ScriptFunction:
    """Compiles ``_serve_remote_lookup`` once per process.

    Every process that serves native requests must call this before it receives one: torch RPC finds the function by
    its qualified name in the process's TorchScript compilation unit.

    Returns:
        torch.jit.ScriptFunction: The compiled function.
    """
    global _compiled_lookup_function
    if _compiled_lookup_function is None:
        _compiled_lookup_function = torch.jit.script(_serve_remote_lookup)
    return _compiled_lookup_function


def _id_offset(id_to_index: OffsetId2Index) -> Optional[int]:
    """The integer offset of a range id-to-index mapping, or ``None`` when it is not an integer.

    ``RangePartitionBook`` stores the first id of the partition's range, a Python int; a 0-D integer tensor is also
    accepted.
    """
    offset = id_to_index.offset
    if isinstance(offset, torch.Tensor):
        if offset.dim() != 0 or offset.is_floating_point() or offset.is_complex():
            return None
        return int(offset.item())
    if isinstance(offset, int) and not isinstance(offset, bool):
        return offset
    return None


def unsupported_store_reason(
    store: Feature, layout_dtype: torch.dtype
) -> Optional[str]:
    """Why the native lookup cannot serve ``store``, or ``None`` if it can.

    Args:
        store (Feature): One store of a ``FusedFeatureStore``, after ``lazy_init_with_ipc_handle``.
        layout_dtype (torch.dtype): The dtype the served row layout assumes for the store.

    Returns:
        Optional[str]: The reason, or ``None``.
    """
    values = store.feature_tensor
    if not isinstance(values, torch.Tensor):
        return "the feature tensor is not materialized"
    if values.device.type != "cpu":
        return f"the feature tensor is on {values.device}, not the CPU"
    if values.dim() != 2:
        return f"the feature tensor is {values.dim()}-D, not 2-D"
    if not values.is_contiguous():
        return "the feature tensor is not contiguous"
    if values.dtype != layout_dtype:
        return f"the feature tensor is {values.dtype}, not {layout_dtype}"
    id_to_index = store.id2index
    if id_to_index is None:
        return None
    if isinstance(id_to_index, OffsetId2Index):
        if _id_offset(id_to_index) is None:
            return f"the range id-to-index offset is {id_to_index.offset!r}, not an integer"
        return None
    if not isinstance(id_to_index, torch.Tensor):
        return f"the id-to-index mapping is a {type(id_to_index).__name__}, not a tensor or OffsetId2Index"
    if id_to_index.device.type != "cpu":
        return f"the id-to-index mapping is on {id_to_index.device}, not the CPU"
    if id_to_index.dim() != 1 or not id_to_index.is_contiguous():
        return "the id-to-index mapping is not a contiguous 1-D tensor"
    if id_to_index.dtype != torch.int64:
        return f"the id-to-index mapping is {id_to_index.dtype}, not int64"
    return None


def register_type_rows(
    lookup_id: int,
    input_type: Optional[Union[NodeType, EdgeType]],
    columns: list[tuple[Feature, int]],
    served_row_bytes: int,
) -> None:
    """Registers the stores of one entity type for native requests addressed to ``lookup_id``.

    Also compiles the function that serves those requests in this process.

    Args:
        lookup_id (int): The feature lookup's RPC callee id, identical on every rank.
        input_type (Optional[Union[NodeType, EdgeType]]): The entity type, or ``None`` for homogeneous data.
        columns (list[tuple[Feature, int]]): Each store, with ``unsupported_store_reason`` ``None``, and the byte
            offset of its columns in a served row.
        served_row_bytes (int): The width of a served row.

    Raises:
        RuntimeError: If the C++ registration rejects the stores or their layout.
    """
    _load_lookup_function()
    values: list[torch.Tensor] = []
    id_to_rows: list[Optional[torch.Tensor]] = []
    id_offsets: list[Optional[int]] = []
    byte_offsets: list[int] = []
    for store, byte_offset in columns:
        values.append(store.feature_tensor)
        if isinstance(store.id2index, OffsetId2Index):
            id_to_rows.append(None)
            id_offsets.append(_id_offset(store.id2index))
        else:
            id_to_rows.append(store.id2index)
            id_offsets.append(None)
        byte_offsets.append(byte_offset)
    native_lookup.register_feature_rows(
        lookup_id=lookup_id,
        type_key=_type_key(input_type),
        values=values,
        id_to_rows=id_to_rows,
        id_offsets=id_offsets,
        byte_offsets=byte_offsets,
        served_row_bytes=served_row_bytes,
    )


def unregister_lookup(lookup_id: int) -> None:
    """Removes every entity type registered under ``lookup_id``.

    Args:
        lookup_id (int): The feature lookup's RPC callee id.
    """
    native_lookup.unregister_feature_rows(lookup_id)


def lookup_remote(
    worker_name: str,
    lookup_id: int,
    input_type: Optional[Union[NodeType, EdgeType]],
    ids: torch.Tensor,
) -> torch.futures.Future[torch.Tensor]:
    """Asks ``worker_name``'s process for the served rows of ``ids``, and returns a future of them.

    The request is a TorchScript RPC function, so the server needs no Python to answer it.

    Args:
        worker_name (str): The RPC worker that owns ``ids``.
        lookup_id (int): The feature lookup's RPC callee id.
        input_type (Optional[Union[NodeType, EdgeType]]): The entity type, or ``None`` for homogeneous data.
        ids (torch.Tensor): Ids owned by ``worker_name``, int64 on the CPU.

    Returns:
        torch.futures.Future[torch.Tensor]: A future of the served ``uint8`` rows. It fails with a ``RuntimeError``
        if the server has nothing registered for the lookup and type, or if an id is outside its stores.
    """
    return rpc.rpc_async(
        worker_name,
        _load_lookup_function(),
        args=(lookup_id, _type_key(input_type), ids),
    )
