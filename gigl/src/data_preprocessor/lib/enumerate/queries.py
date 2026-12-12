from typing import Final

DEFAULT_ORIGINAL_NODE_ID_FIELD = "node_id"
DEFAULT_ENUMERATED_NODE_ID_FIELD = "int_id"

# ORDER BY of the node enumeration: the sorted order of the original ids.
SORTED_NODE_ENUMERATION_ORDER: Final[str] = "{original_node_id_field}"

# ORDER BY of the node enumeration: a hash of the original id, then the original id.
# The original id makes the order total if two ids collide in the 64-bit hash.
# TO_JSON_STRING renders every column type as a string, so FARM_FINGERPRINT is valid for INT64, STRING, BYTES, and more.
# CAST(... AS STRING) fails on BYTES that are not valid UTF-8.
HASHED_NODE_ENUMERATION_ORDER: Final[str] = (
    "FARM_FINGERPRINT(TO_JSON_STRING({original_node_id_field})), {original_node_id_field}"
)

UNIQUE_NODE_ENUMERATION_QUERY = """
WITH
  unique_nodes AS (
    SELECT DISTINCT {bq_source_table_node_id_col_name} as {original_node_id_field} FROM `{bq_source_table_name}`
  )
SELECT
  {original_node_id_field},
  ROW_NUMBER() OVER(ORDER BY {node_enumeration_order}) - 1 AS {enumerated_int_id_field}
FROM
  unique_nodes
"""


def format_unique_node_enumeration_query(
    bq_source_table_name: str,
    bq_source_table_node_id_col_name: str,
    hashed: bool,
) -> str:
    """Formats the query that gives each unique node id an enumerated id in [0, N).

    Args:
        bq_source_table_name: The BigQuery table that holds the node ids.
        bq_source_table_node_id_col_name: The node id column of that table.
        hashed: If True, order the nodes by a hash of the original id.
            If False, order them by the original id.

    Returns:
        The formatted query.
    """
    node_enumeration_order = (
        HASHED_NODE_ENUMERATION_ORDER if hashed else SORTED_NODE_ENUMERATION_ORDER
    ).format(original_node_id_field=DEFAULT_ORIGINAL_NODE_ID_FIELD)
    return UNIQUE_NODE_ENUMERATION_QUERY.format(
        bq_source_table_name=bq_source_table_name,
        bq_source_table_node_id_col_name=bq_source_table_node_id_col_name,
        original_node_id_field=DEFAULT_ORIGINAL_NODE_ID_FIELD,
        node_enumeration_order=node_enumeration_order,
        enumerated_int_id_field=DEFAULT_ENUMERATED_NODE_ID_FIELD,
    )


NODE_FEATURES_ENUMERATION_QUERY = """
WITH
  unmapped_node_features AS
  (
    SELECT * FROM `{bq_node_features}`
  ),
  enumerated AS
  (
  SELECT
    {original_node_id_field},
    {enumerated_int_id_field}
  FROM
    `{bq_enumerated_node_ids}`
  ),
  mapped_node_features AS (
  SELECT
    enumerated.{enumerated_int_id_field} as {node_id_col},
    unmapped_node_features.* EXCEPT ({node_id_col})
  FROM
    enumerated
  INNER JOIN
    unmapped_node_features
  ON
    enumerated.{original_node_id_field} = unmapped_node_features.{node_id_col})
SELECT
  *
FROM
  mapped_node_features
"""


NO_EDGE_FEATURES_GRAPH_EDGELIST_ENUMERATION_QUERY = """
WITH
  unmapped_graph AS
  (
    SELECT {src_node_id_col}, {dst_node_id_col} FROM `{bq_graph}`
  )
SELECT
  (
    SELECT {enumerated_int_id_field}
    FROM `{src_enumerated_node_ids}`
    WHERE {original_node_id_field} = unmapped_graph.{src_node_id_col}
  ) as {src_node_id_col},
  (
    SELECT {enumerated_int_id_field}
    FROM `{dst_enumerated_node_ids}`
    WHERE {original_node_id_field} = unmapped_graph.{dst_node_id_col}
  ) as {dst_node_id_col},
FROM unmapped_graph
"""

EDGE_FEATURES_GRAPH_EDGELIST_ENUMERATION_QUERY = """
WITH
  unmapped_graph AS
  (
    SELECT
      {src_node_id_col},
      {dst_node_id_col},
      * EXCEPT({src_node_id_col}, {dst_node_id_col})
    FROM
      `{bq_graph}`
  )
SELECT
  (
    SELECT {enumerated_int_id_field}
    FROM `{src_enumerated_node_ids}`
    WHERE {original_node_id_field} = unmapped_graph.{src_node_id_col}
  ) as {src_node_id_col},
  (
    SELECT {enumerated_int_id_field}
    FROM `{dst_enumerated_node_ids}`
    WHERE {original_node_id_field} = unmapped_graph.{dst_node_id_col}
  ) as {dst_node_id_col},
  * EXCEPT({src_node_id_col}, {dst_node_id_col})
FROM unmapped_graph
"""
