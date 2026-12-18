from gigl.src.data_preprocessor.lib.enumerate.queries import (
    format_unique_node_enumeration_query,
)
from tests.test_assets.test_case import TestCase


class UniqueNodeEnumerationQueryTest(TestCase):
    def test_hashed_query_orders_by_fingerprint_then_original_id(self) -> None:
        query = format_unique_node_enumeration_query(
            bq_source_table_name="project.dataset.table",
            bq_source_table_node_id_col_name="user_id",
            hashed=True,
        )
        self.assertIn("FARM_FINGERPRINT", query)
        self.assertIn("`project.dataset.table`", query)
        self.assertIn("user_id", query)
        # The original id is the second sort key, so the order is total even on a hash collision.
        self.assertRegex(query, r"ORDER BY\s+FARM_FINGERPRINT\([^\n]*\),\s*node_id")

    def test_sorted_query_has_no_hash(self) -> None:
        query = format_unique_node_enumeration_query(
            bq_source_table_name="project.dataset.table",
            bq_source_table_node_id_col_name="user_id",
            hashed=False,
        )
        self.assertNotIn("FARM_FINGERPRINT", query)
        self.assertIn("ORDER BY node_id)", query)
