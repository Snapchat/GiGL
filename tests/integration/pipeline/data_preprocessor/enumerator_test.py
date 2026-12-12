from typing import Any, Union

import google.cloud.bigquery as bigquery
import pandas as pd

import gigl.src.data_preprocessor.lib.enumerate.queries as enumeration_queries
from gigl.common.beam.sharded_read import BigQueryShardedReadConfig
from gigl.common.logger import Logger
from gigl.env.pipelines_config import get_resource_config
from gigl.src.common.types import AppliedTaskIdentifier
from gigl.src.common.types.graph_data import EdgeType, EdgeUsageType, NodeType, Relation
from gigl.src.common.utils.bq import BqUtils
from gigl.src.common.utils.time import new_test_run_id
from gigl.src.data_preprocessor.lib.enumerate.utils import (
    Enumerator,
    EnumeratorEdgeTypeMetadata,
    EnumeratorNodeTypeMetadata,
)
from gigl.src.data_preprocessor.lib.ingest.bigquery import (
    BigqueryEdgeDataReference,
    BigqueryNodeDataReference,
)
from tests.test_assets.test_case import TestCase

logger = Logger()

# TODO: (svij-sc) Clean up the graph definition here; maybe using some changes
# Likely using something like: `tests/test_assets/dataset_mocking/visualization_test/visualize.py`
# Sample yaml that defines the graph: tests/test_assets/dataset_mocking/visualization_test/graph_config.yaml
_PERSON_NODE_TYPE = NodeType("person")
_MESSAGES_RELATION = Relation("messages")
_MESSAGES_EDGE_TYPE = EdgeType(
    src_node_type=_PERSON_NODE_TYPE,
    relation=_MESSAGES_RELATION,
    dst_node_type=_PERSON_NODE_TYPE,
)
# Define the nodes in the graph
_PERSON_NODES = ["Alice", "Bob", "Charlie"]
# Define the edges in the graph
_MESSAGE_EDGES = [("Alice", "Bob"), ("Bob", "Charlie")]
_POSITIVE_EDGES = [("Alice", "Charlie")]
_NEGATIVE_EDGES = [("Alice", "Alice"), ("Bob", "Bob"), ("Charlie", "Charlie")]


_PERSON_NODE_IDENTIFIER_FIELD = "person"
# Define node features rows for each node
_PERSON_NODE_FEATURE_FLOAT_FIELDS = ["height", "age", "weight"]
_PERSON_NODE_FEATURE_RECORDS: list[dict[str, Any]] = [
    {
        _PERSON_NODE_IDENTIFIER_FIELD: node,
        "height": float(i),
        "age": float(i),
        "weight": float(i),
    }
    for i, node in enumerate(_PERSON_NODES)
]


_MESSAGES_EDGE_SRC_IDENTIFIER_FIELD = "from_preson"
_MESSAGES_EDGE_DST_IDENTIFIER_FIELD = "to_person"

# Define feature rows for each edge
_MESSAGE_EDGE_FEATURE_INT_FIELDS = ["is_friends_with"]
_MESSAGE_EDGE_FEATURE_RECORDS = [
    {
        _MESSAGES_EDGE_SRC_IDENTIFIER_FIELD: src,
        _MESSAGES_EDGE_DST_IDENTIFIER_FIELD: dst,
        "is_friends_with": 1,
    }
    for (src, dst) in _MESSAGE_EDGES
]
_POSITIVE_EDGE_FEATURE_INT_FIELDS = ["is_friends_with", "messages_every_day"]
_POSITIVE_EDGE_FEATURE_RECORDS = [
    {
        _MESSAGES_EDGE_SRC_IDENTIFIER_FIELD: src,
        _MESSAGES_EDGE_DST_IDENTIFIER_FIELD: dst,
        "is_friends_with": 1,
        "messages_every_day": 1,
    }
    for (src, dst) in _POSITIVE_EDGES
]
_NEGATIVE_EDGE_FEATURE_INT_FIELDS: list[str] = []
_NEGATIVE_EDGE_FEATURE_RECORDS = [
    {
        _MESSAGES_EDGE_SRC_IDENTIFIER_FIELD: src,
        _MESSAGES_EDGE_DST_IDENTIFIER_FIELD: dst,
    }
    for (src, dst) in _NEGATIVE_EDGES
]

# The order of _PERSON_NODES by FARM_FINGERPRINT(TO_JSON_STRING(node)), which is the hashed enumeration order.
# It differs from the sorted order of _PERSON_NODES.
_PERSON_NODES_IN_HASHED_ORDER = ["Bob", "Charlie", "Alice"]

# INT64 node ids, including one above 2**53 (not exactly representable as a float64).
_INT64_NODE_IDS = [-5, 0, 1, 2**53 + 1, 2**62]

_NODE_NUM_SHARDS = 2
_EDGE_NUM_SHARDS = 3


# TODO: (svij-sc) Cleanup this test
class EnumeratorTest(TestCase):
    def __upload_records_to_bq(
        self,
        data_reference: Union[BigqueryEdgeDataReference, BigqueryNodeDataReference],
        records: list[dict[str, Any]],
    ):
        self.__bq_utils.create_or_empty_bq_table(bq_path=data_reference.reference_uri)
        columns: list[str] = []
        schema: list[bigquery.SchemaField] = []
        for record in records[0].items():
            field_name, field_value = record
            columns.append(field_name)
            if isinstance(field_value, int):
                schema.append(
                    bigquery.SchemaField(field_name, bigquery.enums.SqlTypeNames.INT64)
                )
            elif isinstance(field_value, float):
                schema.append(
                    bigquery.SchemaField(
                        field_name, bigquery.enums.SqlTypeNames.FLOAT64
                    )
                )
            elif isinstance(field_value, str):
                schema.append(
                    bigquery.SchemaField(field_name, bigquery.enums.SqlTypeNames.STRING)
                )
            else:
                raise ValueError(
                    f"Unsupported type {type(field_value)} for field {field_name}"
                )

        df = pd.DataFrame(
            records,
            columns=columns,
        )
        job_config = bigquery.LoadJobConfig(
            schema=schema,
            write_disposition="WRITE_TRUNCATE",
        )
        job = self.__client.load_table_from_dataframe(
            dataframe=df,
            destination=data_reference.reference_uri,
            job_config=job_config,
        )  # Make an API request.
        job.result()  # Wait for the job to complete.

    def setUp(self) -> None:
        self.__client = bigquery.Client()
        self.__bq_utils = BqUtils()
        self.__applied_task_identifier = new_test_run_id("enumerator_test")

        project = get_resource_config().project
        temp_bq_dataset = get_resource_config().temp_assets_bq_dataset_name

        self.__input_nodes_data_reference = BigqueryNodeDataReference(
            reference_uri=BqUtils.join_path(
                project,
                temp_bq_dataset,
                f"node_features_{self.__applied_task_identifier}",
            ),
            node_type=_PERSON_NODE_TYPE,
            identifier=_PERSON_NODE_IDENTIFIER_FIELD,
        )

        self.__input_main_edges_data_reference = BigqueryEdgeDataReference(
            reference_uri=BqUtils.join_path(
                project,
                temp_bq_dataset,
                f"main_edge_features_{self.__applied_task_identifier}",
            ),
            edge_type=_MESSAGES_EDGE_TYPE,
            edge_usage_type=EdgeUsageType.MAIN,
            src_identifier=_MESSAGES_EDGE_SRC_IDENTIFIER_FIELD,
            dst_identifier=_MESSAGES_EDGE_DST_IDENTIFIER_FIELD,
        )
        self.__input_positive_edges_data_reference = BigqueryEdgeDataReference(
            reference_uri=BqUtils.join_path(
                project,
                temp_bq_dataset,
                f"positive_edge_features_{self.__applied_task_identifier}",
            ),
            edge_type=_MESSAGES_EDGE_TYPE,
            edge_usage_type=EdgeUsageType.POSITIVE,
            src_identifier=_MESSAGES_EDGE_SRC_IDENTIFIER_FIELD,
            dst_identifier=_MESSAGES_EDGE_DST_IDENTIFIER_FIELD,
        )
        self.__input_negative_edges_data_reference = BigqueryEdgeDataReference(
            reference_uri=BqUtils.join_path(
                project,
                temp_bq_dataset,
                f"negative_edge_features_{self.__applied_task_identifier}",
            ),
            edge_type=_MESSAGES_EDGE_TYPE,
            edge_usage_type=EdgeUsageType.NEGATIVE,
            src_identifier=_MESSAGES_EDGE_SRC_IDENTIFIER_FIELD,
            dst_identifier=_MESSAGES_EDGE_DST_IDENTIFIER_FIELD,
        )

        # Create the node preprocessing specs
        self.node_data_references = [
            self.__input_nodes_data_reference,
        ]
        # Create the edge preprocessing specs
        self.edge_data_references = [
            self.__input_main_edges_data_reference,
            self.__input_positive_edges_data_reference,
            self.__input_negative_edges_data_reference,
        ]

        self.__bq_tables_to_cleanup_on_teardown = [
            self.__input_nodes_data_reference.reference_uri,
            self.__input_main_edges_data_reference.reference_uri,
            self.__input_positive_edges_data_reference.reference_uri,
            self.__input_negative_edges_data_reference.reference_uri,
        ]

        self._node_num_shards = _NODE_NUM_SHARDS
        self._edge_num_shards = _EDGE_NUM_SHARDS

        self.__upload_records_to_bq(
            data_reference=self.__input_nodes_data_reference,
            records=_PERSON_NODE_FEATURE_RECORDS,
        )
        self.__upload_records_to_bq(
            data_reference=self.__input_main_edges_data_reference,
            records=_MESSAGE_EDGE_FEATURE_RECORDS,
        )
        self.__upload_records_to_bq(
            data_reference=self.__input_positive_edges_data_reference,
            records=_POSITIVE_EDGE_FEATURE_RECORDS,
        )
        self.__upload_records_to_bq(
            data_reference=self.__input_negative_edges_data_reference,
            records=_NEGATIVE_EDGE_FEATURE_RECORDS,
        )

    def __assert_bq_table_schema_contains_all_fields(
        self, table_name: str, expected_fields: list[str] = []
    ):
        logger.info(
            f"Asserting {table_name} has the following expected fields: {expected_fields}"
        )
        schema = self.__bq_utils.fetch_bq_table_schema(
            bq_table=table_name,
        )
        for field in expected_fields:
            self.assertIn(field, schema)

    def fetch_enumerated_node_map_and_assert_correctness(
        self, map_enum_node_type_metadata: dict[NodeType, EnumeratorNodeTypeMetadata]
    ) -> dict[int, str]:
        int_to_orig_node_id_map: dict[int, str] = {}

        person_enumerated_node_type_metadata = map_enum_node_type_metadata[
            _PERSON_NODE_TYPE
        ]
        self.assertIsNotNone(person_enumerated_node_type_metadata)

        self.__assert_bq_table_schema_contains_all_fields(
            table_name=person_enumerated_node_type_metadata.bq_unique_node_ids_enumerated_table_name,
            expected_fields=[
                enumeration_queries.DEFAULT_ENUMERATED_NODE_ID_FIELD,
                enumeration_queries.DEFAULT_ORIGINAL_NODE_ID_FIELD,
            ],
        )

        result = self.__bq_utils.run_query(
            query=(
                f"SELECT {enumeration_queries.DEFAULT_ORIGINAL_NODE_ID_FIELD}, "
                f"{enumeration_queries.DEFAULT_ENUMERATED_NODE_ID_FIELD} FROM "
                f"`{person_enumerated_node_type_metadata.bq_unique_node_ids_enumerated_table_name}`"
            ),
            labels=get_resource_config().get_resource_labels(),
        )
        num_rows = 0
        for row in result:
            num_rows += 1
            node_int_id = row[enumeration_queries.DEFAULT_ENUMERATED_NODE_ID_FIELD]
            node_original_id = row[enumeration_queries.DEFAULT_ORIGINAL_NODE_ID_FIELD]
            int_to_orig_node_id_map[node_int_id] = node_original_id
            self.assertLess(node_int_id, len(_PERSON_NODES))
        self.assertEqual(num_rows, len(_PERSON_NODES))
        # Enumerated ids are exactly 0..N-1, and the map is a bijection.
        self.assertEqual(set(int_to_orig_node_id_map), set(range(len(_PERSON_NODES))))
        self.assertEqual(set(int_to_orig_node_id_map.values()), set(_PERSON_NODES))

        return int_to_orig_node_id_map

    def assert_enumerated_node_features_correctness(
        self,
        int_to_orig_node_id_map: dict[int, str],
        map_enum_node_type_metadata: dict[NodeType, EnumeratorNodeTypeMetadata],
    ):
        person_enumerated_node_type_metadata = map_enum_node_type_metadata[
            _PERSON_NODE_TYPE
        ]

        node_id_field = _PERSON_NODE_IDENTIFIER_FIELD
        expected_node_id_fields = _PERSON_NODE_FEATURE_FLOAT_FIELDS

        self.__assert_bq_table_schema_contains_all_fields(
            table_name=person_enumerated_node_type_metadata.enumerated_node_data_reference.reference_uri,
            expected_fields=expected_node_id_fields + [node_id_field],
        )

        # Check that all the rows have unique ids and feature values.
        result = self.__bq_utils.run_query(
            query=f"""SELECT {node_id_field}, {", ".join(expected_node_id_fields)}
            FROM `{person_enumerated_node_type_metadata.enumerated_node_data_reference.reference_uri}`
            """,
            labels=get_resource_config().get_resource_labels(),
        )

        # Create a set composed of hashes of each of the original node features rows
        expected_row_hash_set = set(
            [
                hash(
                    tuple(  # List is not hashable, so we convert to tuple
                        [person_node_feature_record[node_id_field]]
                        + [
                            person_node_feature_record[field]
                            for field in expected_node_id_fields
                        ]
                    )
                )
                for person_node_feature_record in _PERSON_NODE_FEATURE_RECORDS
            ]
        )
        # Create a set composed of hashes of each of the enumerated node features rows
        row_hash_set = set(
            [
                hash(
                    tuple(  # List is not hashable, so we convert to tuple
                        [int_to_orig_node_id_map[row[node_id_field]]]
                        + [row[field] for field in expected_node_id_fields]
                    )
                )
                for row in result
            ]
        )

        self.assertEqual(
            row_hash_set,
            expected_row_hash_set,
            f"Expected {expected_row_hash_set}, got {row_hash_set}",
        )

    def assert_enumerated_edge_features_correctness(
        self,
        int_to_orig_node_id_map: dict[int, str],
        map_enum_edge_type_metadata: dict[
            tuple[EdgeType, EdgeUsageType], EnumeratorEdgeTypeMetadata
        ],
    ):
        main_enumerated_edge_type_metadata = map_enum_edge_type_metadata[
            (_MESSAGES_EDGE_TYPE, EdgeUsageType.MAIN)
        ]
        positive_enumerated_edge_type_metadata = map_enum_edge_type_metadata[
            (_MESSAGES_EDGE_TYPE, EdgeUsageType.POSITIVE)
        ]
        negative_enumerated_edge_type_metadata = map_enum_edge_type_metadata[
            (_MESSAGES_EDGE_TYPE, EdgeUsageType.NEGATIVE)
        ]

        self.assertIsNotNone(main_enumerated_edge_type_metadata)
        self.assertIsNotNone(positive_enumerated_edge_type_metadata)
        self.assertIsNotNone(negative_enumerated_edge_type_metadata)

        # Check that the schema of the enumerated edge tablescontains all the expected fields.

        self.__assert_bq_table_schema_contains_all_fields(
            table_name=main_enumerated_edge_type_metadata.enumerated_edge_data_reference.reference_uri,
            expected_fields=_MESSAGE_EDGE_FEATURE_INT_FIELDS
            + [
                _MESSAGES_EDGE_SRC_IDENTIFIER_FIELD,
                _MESSAGES_EDGE_DST_IDENTIFIER_FIELD,
            ],
        )
        self.__assert_bq_table_schema_contains_all_fields(
            table_name=positive_enumerated_edge_type_metadata.enumerated_edge_data_reference.reference_uri,
            expected_fields=_POSITIVE_EDGE_FEATURE_INT_FIELDS
            + [
                _MESSAGES_EDGE_SRC_IDENTIFIER_FIELD,
                _MESSAGES_EDGE_DST_IDENTIFIER_FIELD,
            ],
        )
        self.__assert_bq_table_schema_contains_all_fields(
            table_name=negative_enumerated_edge_type_metadata.enumerated_edge_data_reference.reference_uri,
            expected_fields=[
                _MESSAGES_EDGE_SRC_IDENTIFIER_FIELD,
                _MESSAGES_EDGE_DST_IDENTIFIER_FIELD,
            ],
        )

        # Check that all the rows have unique ids and feature values.
        def __assert_enumerated_table_rows_match_original_rows(
            table_name: str,
            expected_edge_feature_fields: list[str],
            original_edge_feature_records: list[dict[str, Any]],
        ):
            result = list(
                self.__bq_utils.run_query(
                    query=f"""SELECT {_MESSAGES_EDGE_SRC_IDENTIFIER_FIELD},
                    {_MESSAGES_EDGE_DST_IDENTIFIER_FIELD},
                    {", ".join(expected_edge_feature_fields)}
                    FROM `{table_name}`""",
                    labels=get_resource_config().get_resource_labels(),
                )
            )

            # Create a set composed of hashes of each of the original node features rows
            expected_row_hash_set = set(
                [
                    hash(
                        tuple(  # List is not hashable, so we convert to tuple
                            [
                                record[_MESSAGES_EDGE_SRC_IDENTIFIER_FIELD],
                                record[_MESSAGES_EDGE_DST_IDENTIFIER_FIELD],
                            ]
                            + [record[field] for field in expected_edge_feature_fields]
                        )
                    )
                    for record in original_edge_feature_records
                ]
            )
            # Create a set composed of hashes of each of the enumerated node features rows
            row_hash_set = set(
                [
                    hash(
                        tuple(  # List is not hashable, so we convert to tuple
                            [
                                int_to_orig_node_id_map[
                                    row[_MESSAGES_EDGE_SRC_IDENTIFIER_FIELD]
                                ],
                                int_to_orig_node_id_map[
                                    row[_MESSAGES_EDGE_DST_IDENTIFIER_FIELD]
                                ],
                            ]
                            + [row[field] for field in expected_edge_feature_fields]
                        )
                    )
                    for row in result
                ]
            )

            self.assertEqual(
                row_hash_set,
                expected_row_hash_set,
                f"Expected {expected_row_hash_set}, got {row_hash_set}",
            )

        __assert_enumerated_table_rows_match_original_rows(
            table_name=main_enumerated_edge_type_metadata.enumerated_edge_data_reference.reference_uri,
            expected_edge_feature_fields=_MESSAGE_EDGE_FEATURE_INT_FIELDS,
            original_edge_feature_records=_MESSAGE_EDGE_FEATURE_RECORDS,
        )
        __assert_enumerated_table_rows_match_original_rows(
            table_name=positive_enumerated_edge_type_metadata.enumerated_edge_data_reference.reference_uri,
            expected_edge_feature_fields=_POSITIVE_EDGE_FEATURE_INT_FIELDS,
            original_edge_feature_records=_POSITIVE_EDGE_FEATURE_RECORDS,
        )
        __assert_enumerated_table_rows_match_original_rows(
            table_name=negative_enumerated_edge_type_metadata.enumerated_edge_data_reference.reference_uri,
            expected_edge_feature_fields=[],
            original_edge_feature_records=_NEGATIVE_EDGE_FEATURE_RECORDS,
        )

    def _run_enumeration_test_and_validate(
        self,
        applied_task_identifier: str,
        node_data_references: list[BigqueryNodeDataReference],
        edge_data_references: list[BigqueryEdgeDataReference],
        hashed_node_enumeration: bool = True,
    ) -> dict[int, str]:
        """Helper method to run enumeration test and validate results.
        Args:
            applied_task_identifier (str): Applied task identifier for the current test
            node_data_references (list[BigqueryNodeDataReference]): List of node data references
            edge_data_references (list[BigqueryEdgeDataReference]): List of edge data references
            hashed_node_enumeration (bool): Whether the nodes are enumerated in hashed or sorted order
        Returns:
            dict[int, str]: The enumerated id to original id map, after validating it.
        """
        enumerator = Enumerator()
        list_enumerator_node_type_metadata: list[EnumeratorNodeTypeMetadata]
        list_enumerator_edge_type_metadata: list[EnumeratorEdgeTypeMetadata]
        (
            list_enumerator_node_type_metadata,
            list_enumerator_edge_type_metadata,
        ) = enumerator.run(
            applied_task_identifier=AppliedTaskIdentifier(
                applied_task_identifier,
            ),
            node_data_references=node_data_references,
            edge_data_references=edge_data_references,
            gcp_project=get_resource_config().project,
            hashed_node_enumeration=hashed_node_enumeration,
        )

        # Add the created tables to cleanup list
        for node_metadata in list_enumerator_node_type_metadata:
            self.__bq_tables_to_cleanup_on_teardown.append(
                node_metadata.enumerated_node_data_reference.reference_uri
            )
            self.__bq_tables_to_cleanup_on_teardown.append(
                node_metadata.bq_unique_node_ids_enumerated_table_name
            )
        for edge_metadata in list_enumerator_edge_type_metadata:
            self.__bq_tables_to_cleanup_on_teardown.append(
                edge_metadata.enumerated_edge_data_reference.reference_uri
            )

        map_enum_node_type_metadata: dict[NodeType, EnumeratorNodeTypeMetadata] = {
            node_type_metadata.enumerated_node_data_reference.node_type: node_type_metadata
            for node_type_metadata in list_enumerator_node_type_metadata
        }

        map_enum_edge_type_metadata: dict[
            tuple[EdgeType, EdgeUsageType], EnumeratorEdgeTypeMetadata
        ] = {
            (
                edge_type_metadata.enumerated_edge_data_reference.edge_type,
                edge_type_metadata.enumerated_edge_data_reference.edge_usage_type,
            ): edge_type_metadata
            for edge_type_metadata in list_enumerator_edge_type_metadata
        }

        # Queries the BigQuery enumerated node ID table to reconstruct the integer-to-original ID mapping.
        # Under the hood executes "SELECT original_node_id, enumerated_node_id FROM bq_unique_node_ids_enumerated_table"
        # to build a dict[int -> str] mapping. Also validates enumeration correctness by checking that
        # integer IDs are sequential (0 to n-1), within bounds, and that row count matches expected node count.
        int_to_orig_node_id_map: dict[int, str] = (
            self.fetch_enumerated_node_map_and_assert_correctness(
                map_enum_node_type_metadata=map_enum_node_type_metadata
            )
        )

        # Validates that node features are preserved during enumeration by:
        # 1. Querying the enumerated node feature table in BigQuery to retrieve all node records
        # 2. Converting enumerated integer node IDs back to original string IDs using int_to_orig_node_id_map
        # 3. Creating hash sets of (original_node_id, feature_values) tuples for both:
        #    - Original test data: _PERSON_NODE_FEATURE_RECORDS (Alice, Bob, Charlie with height/age/weight)
        #    - Enumerated data: Retrieved from BigQuery after reverse-mapping integer IDs to original IDs
        # 4. Asserting that both hash sets are identical.
        self.assert_enumerated_node_features_correctness(
            int_to_orig_node_id_map=int_to_orig_node_id_map,
            map_enum_node_type_metadata=map_enum_node_type_metadata,
        )

        # Validates edge enumeration correctness by comparing original vs enumerated edge data.
        # Under the hood queries each enumerated edge table to fetch all rows, converts integer
        # node IDs back to original string IDs using the mapping, then creates hash sets of both
        # original and enumerated edge records to verify exact data preservation. Checks main,
        # positive, and negative edge types separately.
        self.assert_enumerated_edge_features_correctness(
            int_to_orig_node_id_map=int_to_orig_node_id_map,
            map_enum_edge_type_metadata=map_enum_edge_type_metadata,
        )
        return int_to_orig_node_id_map

    def test_full_enumeration(self):
        """Test that full table enumeration, hashed by default, works correctly for both node and edge data."""
        int_to_orig_node_id_map = self._run_enumeration_test_and_validate(
            applied_task_identifier=f"{self.__applied_task_identifier}_full_table_enumeration",
            node_data_references=self.node_data_references,
            edge_data_references=self.edge_data_references,
        )
        self.assertEqual(
            [int_to_orig_node_id_map[i] for i in range(len(_PERSON_NODES))],
            _PERSON_NODES_IN_HASHED_ORDER,
        )
        self.assertNotEqual(_PERSON_NODES_IN_HASHED_ORDER, sorted(_PERSON_NODES))

    def test_full_enumeration_sorted(self):
        """Test that disabling hashed enumeration enumerates nodes in the sorted order of their original ids."""
        int_to_orig_node_id_map = self._run_enumeration_test_and_validate(
            applied_task_identifier=f"{self.__applied_task_identifier}_sorted_enumeration",
            node_data_references=self.node_data_references,
            edge_data_references=self.edge_data_references,
            hashed_node_enumeration=False,
        )
        self.assertEqual(
            [int_to_orig_node_id_map[i] for i in range(len(_PERSON_NODES))],
            sorted(_PERSON_NODES),
        )

    def test_int64_node_ids_enumeration(self):
        """Test that hashed enumeration of INT64 node ids (including one above 2**53) is a bijection onto 0..N-1."""
        project = get_resource_config().project
        temp_bq_dataset = get_resource_config().temp_assets_bq_dataset_name
        int64_node_reference = BigqueryNodeDataReference(
            reference_uri=BqUtils.join_path(
                project,
                temp_bq_dataset,
                f"int64_nodes_{self.__applied_task_identifier}",
            ),
            node_type=_PERSON_NODE_TYPE,
            identifier=_PERSON_NODE_IDENTIFIER_FIELD,
        )
        int64_edge_reference = BigqueryEdgeDataReference(
            reference_uri=BqUtils.join_path(
                project,
                temp_bq_dataset,
                f"int64_edges_{self.__applied_task_identifier}",
            ),
            edge_type=_MESSAGES_EDGE_TYPE,
            edge_usage_type=EdgeUsageType.MAIN,
            src_identifier=_MESSAGES_EDGE_SRC_IDENTIFIER_FIELD,
            dst_identifier=_MESSAGES_EDGE_DST_IDENTIFIER_FIELD,
        )
        self.__bq_tables_to_cleanup_on_teardown.extend(
            [int64_node_reference.reference_uri, int64_edge_reference.reference_uri]
        )
        self.__upload_records_to_bq(
            data_reference=int64_node_reference,
            records=[
                {_PERSON_NODE_IDENTIFIER_FIELD: i, "height": 1.0}
                for i in _INT64_NODE_IDS
            ],
        )
        self.__upload_records_to_bq(
            data_reference=int64_edge_reference,
            records=[
                {
                    _MESSAGES_EDGE_SRC_IDENTIFIER_FIELD: src,
                    _MESSAGES_EDGE_DST_IDENTIFIER_FIELD: dst,
                }
                for src, dst in zip(_INT64_NODE_IDS, _INT64_NODE_IDS[1:])
            ],
        )

        node_metadata, edge_metadata = Enumerator().run(
            applied_task_identifier=AppliedTaskIdentifier(
                f"{self.__applied_task_identifier}_int64"
            ),
            node_data_references=[int64_node_reference],
            edge_data_references=[int64_edge_reference],
            gcp_project=project,
            hashed_node_enumeration=True,
        )
        for metadata in node_metadata:
            self.__bq_tables_to_cleanup_on_teardown.append(
                metadata.enumerated_node_data_reference.reference_uri
            )
            self.__bq_tables_to_cleanup_on_teardown.append(
                metadata.bq_unique_node_ids_enumerated_table_name
            )
        for metadata in edge_metadata:
            self.__bq_tables_to_cleanup_on_teardown.append(
                metadata.enumerated_edge_data_reference.reference_uri
            )

        rows = self.__bq_utils.run_query(
            query=(
                f"SELECT {enumeration_queries.DEFAULT_ORIGINAL_NODE_ID_FIELD}, "
                f"{enumeration_queries.DEFAULT_ENUMERATED_NODE_ID_FIELD} FROM "
                f"`{node_metadata[0].bq_unique_node_ids_enumerated_table_name}`"
            ),
            labels=get_resource_config().get_resource_labels(),
        )
        int_to_orig = {
            row[enumeration_queries.DEFAULT_ENUMERATED_NODE_ID_FIELD]: row[
                enumeration_queries.DEFAULT_ORIGINAL_NODE_ID_FIELD
            ]
            for row in rows
        }
        self.assertEqual(sorted(int_to_orig), list(range(len(_INT64_NODE_IDS))))
        self.assertCountEqual(int_to_orig.values(), _INT64_NODE_IDS)
        self.assertNotEqual(
            [int_to_orig[i] for i in range(len(_INT64_NODE_IDS))],
            sorted(_INT64_NODE_IDS),
        )

    def test_hashed_enumeration_is_deterministic(self):
        """Test that two hashed enumerations of the same nodes give the same map."""
        maps = [
            self._run_enumeration_test_and_validate(
                applied_task_identifier=f"{self.__applied_task_identifier}_deterministic_{run}",
                node_data_references=self.node_data_references,
                edge_data_references=self.edge_data_references,
            )
            for run in range(2)
        ]
        self.assertEqual(maps[0], maps[1])

    def test_sharded_enumeration(self):
        """Test that sharded enumeration works correctly for both node and edge data."""
        sharded_node_references: list[BigqueryNodeDataReference] = []
        sharded_edge_references: list[BigqueryEdgeDataReference] = []

        for node_ref in self.node_data_references:
            assert node_ref.identifier is not None
            sharded_node_references.append(
                BigqueryNodeDataReference(
                    reference_uri=node_ref.reference_uri,
                    node_type=node_ref.node_type,
                    identifier=node_ref.identifier,
                    sharded_read_config=BigQueryShardedReadConfig(
                        shard_key=node_ref.identifier,
                        num_shards=self._node_num_shards,
                        project_id=get_resource_config().project,
                        temp_dataset_name=get_resource_config().temp_assets_bq_dataset_name,
                    ),
                )
            )

        for edge_ref in self.edge_data_references:
            assert edge_ref.src_identifier is not None
            sharded_edge_references.append(
                BigqueryEdgeDataReference(
                    reference_uri=edge_ref.reference_uri,
                    edge_type=edge_ref.edge_type,
                    edge_usage_type=edge_ref.edge_usage_type,
                    src_identifier=edge_ref.src_identifier,
                    dst_identifier=edge_ref.dst_identifier,
                    sharded_read_config=BigQueryShardedReadConfig(
                        shard_key=edge_ref.src_identifier,
                        num_shards=self._edge_num_shards,
                        project_id=get_resource_config().project,
                        temp_dataset_name=get_resource_config().temp_assets_bq_dataset_name,
                    ),
                )
            )

        self._run_enumeration_test_and_validate(
            applied_task_identifier=f"{self.__applied_task_identifier}_sharded_table_enumeration",
            node_data_references=sharded_node_references,
            edge_data_references=sharded_edge_references,
        )

    def tearDown(self) -> None:
        for table_name in self.__bq_tables_to_cleanup_on_teardown:
            self.__bq_utils.delete_bq_table_if_exist(bq_table_path=table_name)
