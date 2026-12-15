import os
from unittest import mock

from absl.testing import absltest
from parameterized import parameterized

from gigl.distributed.constants import HOT_FEATURE_ROWS_ENV, resolve_hot_feature_rows
from tests.test_assets.test_case import TestCase


class HotFeatureRowsSettingTest(TestCase):
    def test_unset_and_empty_are_off(self) -> None:
        with mock.patch.dict(os.environ, clear=False) as environment:
            environment.pop(HOT_FEATURE_ROWS_ENV, None)
            self.assertEqual(resolve_hot_feature_rows(), {})
        for value in ["", " , "]:
            with mock.patch.dict(os.environ, {HOT_FEATURE_ROWS_ENV: value}):
                self.assertEqual(resolve_hot_feature_rows(), {})

    def test_counts_and_all(self) -> None:
        with mock.patch.dict(
            os.environ, {HOT_FEATURE_ROWS_ENV: "item=1000000, category=ALL"}
        ):
            result = resolve_hot_feature_rows()
        self.assertEqual(result, {"item": 1000000, "category": None})
        self.assertEqual(list(result), ["item", "category"])

    @parameterized.expand(
        [
            ("no_equals", "item"),
            ("no_name", "=5"),
            ("no_count", "item="),
            ("zero", "item=0"),
            ("negative", "item=-1"),
            ("not_a_number", "item=x"),
            ("duplicate", "item=1,item=2"),
            ("underscore", "item=1_0"),
            ("plus_sign", "item=+5"),
        ]
    )
    def test_invalid_values_raise(self, _name: str, value: str) -> None:
        with mock.patch.dict(os.environ, {HOT_FEATURE_ROWS_ENV: value}):
            with self.assertRaises(ValueError):
                resolve_hot_feature_rows()


if __name__ == "__main__":
    absltest.main()
