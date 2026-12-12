from gigl.src.data_preprocessor.lib.types import (
    DATA_PREPROCESSOR_HASHED_NODE_ENUMERATION_FLAG,
    FeatureQuantizationSpec,
    parse_hashed_node_enumeration_flag,
)
from tests.test_assets.test_case import TestCase


class FeatureQuantizationSpecTest(TestCase):
    def test_rejects_empty_feature_keys(self) -> None:
        with self.assertRaises(ValueError):
            FeatureQuantizationSpec(feature_keys=[], bits=2)

    def test_rejects_duplicate_feature_keys(self) -> None:
        with self.assertRaises(ValueError):
            FeatureQuantizationSpec(feature_keys=["feature", "feature"], bits=2)

    def test_rejects_unsupported_bit_width(self) -> None:
        with self.assertRaises(ValueError):
            FeatureQuantizationSpec(feature_keys=["feature"], bits=3)


class ParseHashedNodeEnumerationFlagTest(TestCase):
    def test_defaults_to_on_when_flag_absent(self) -> None:
        self.assertTrue(parse_hashed_node_enumeration_flag(feature_flags={}))

    def test_parses_true_and_false(self) -> None:
        for value, expected in [
            ("true", True),
            ("True", True),
            ("false", False),
            ("False", False),
        ]:
            with self.subTest(value=value):
                self.assertEqual(
                    parse_hashed_node_enumeration_flag(
                        feature_flags={
                            DATA_PREPROCESSOR_HASHED_NODE_ENUMERATION_FLAG: value
                        }
                    ),
                    expected,
                )

    def test_rejects_invalid_value(self) -> None:
        for value in ["", "maybe", "hashed", " true"]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_hashed_node_enumeration_flag(
                        feature_flags={
                            DATA_PREPROCESSOR_HASHED_NODE_ENUMERATION_FLAG: value
                        }
                    )
