from gigl.src.common.types.pb_wrappers.gbml_config import GbmlConfigPbWrapper
from gigl.src.data_preprocessor.lib.types import (
    DATA_PREPROCESSOR_HASHED_NODE_ENUMERATION_FLAG,
)
from snapchat.research.gbml import gbml_config_pb2
from tests.test_assets.test_case import TestCase


def _wrapper_with_feature_flags(feature_flags: dict[str, str]) -> GbmlConfigPbWrapper:
    return GbmlConfigPbWrapper(
        gbml_config_pb=gbml_config_pb2.GbmlConfig(feature_flags=feature_flags)
    )


class ShouldUseHashedNodeEnumerationTest(TestCase):
    def test_defaults_to_off_when_flag_absent(self) -> None:
        self.assertFalse(
            _wrapper_with_feature_flags({}).should_use_hashed_node_enumeration
        )

    def test_parses_true_and_false(self) -> None:
        for value, expected in [
            ("true", True),
            ("True", True),
            ("false", False),
            ("False", False),
        ]:
            with self.subTest(value=value):
                wrapper = _wrapper_with_feature_flags(
                    {DATA_PREPROCESSOR_HASHED_NODE_ENUMERATION_FLAG: value}
                )
                self.assertEqual(wrapper.should_use_hashed_node_enumeration, expected)

    def test_rejects_invalid_value(self) -> None:
        for value in ["", "maybe", "hashed", " true"]:
            with self.subTest(value=value):
                wrapper = _wrapper_with_feature_flags(
                    {DATA_PREPROCESSOR_HASHED_NODE_ENUMERATION_FLAG: value}
                )
                with self.assertRaises(ValueError):
                    wrapper.should_use_hashed_node_enumeration


class ShouldUseGltBackendTest(TestCase):
    def test_defaults_to_on_when_flag_absent(self) -> None:
        self.assertTrue(_wrapper_with_feature_flags({}).should_use_glt_backend)

    def test_explicit_value_overrides_default(self) -> None:
        for value, expected in [("True", True), ("False", False)]:
            with self.subTest(value=value):
                wrapper = _wrapper_with_feature_flags({"should_run_glt_backend": value})
                self.assertEqual(wrapper.should_use_glt_backend, expected)
