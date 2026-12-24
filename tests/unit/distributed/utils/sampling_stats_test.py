import os
import re
import threading
from unittest import mock

import torch

from gigl.distributed.constants import (
    SAMPLING_FRONTIER_STATS_ENV,
    SAMPLING_STATS_EVERY_N_BATCHES_ENV,
    SAMPLING_STATS_TAGS_ENV,
)
from gigl.distributed.utils.sampling_stats import (
    FRONTIER_MAX_ITERATION_INDEX,
    FrontierStats,
    SamplingStats,
    parse_sampling_stats_tags,
    power_of_two_bucket,
    sampling_frontier_stats_enabled,
    sampling_stats_every_n_batches,
    tensor_map_bytes,
)
from tests.test_assets.test_case import TestCase


def _fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"(\S+)=(\S+)", line))


def _window_line(stats: SamplingStats) -> str:
    line = stats.batch_done()
    assert line is not None
    return line


class SamplingStatsTest(TestCase):
    def test_window_reports_per_batch_means_then_resets(self) -> None:
        lines: list[str] = []
        stats = SamplingStats(
            "GLT_SAMPLING_STATS",
            every_n_batches=2,
            scope="worker=3",
            log_fn=lines.append,
        )

        stats.add("rpc_count", 3)
        with stats.timer("send_ms"):
            pass
        self.assertIsNone(stats.batch_done())
        self.assertEqual(lines, [])

        stats.add("rpc_count", 5)
        line = _window_line(stats)
        self.assertEqual(lines, [line])
        self.assertEqual(stats.last_report, line)
        self.assertTrue(line.startswith("GLT_SAMPLING_STATS worker=3 batches=2 "))
        fields = _fields(line)
        self.assertEqual(fields["rpc_count"], "4.00")
        self.assertGreaterEqual(float(fields["send_ms"]), 0.0)
        for key in ("wall_s", "batches_per_s", "proc_cpu_s", "loop_cpu_s"):
            self.assertIn(key, fields)
        self.assertLessEqual(float(fields["t_start"]), float(fields["t_end"]))

        # The next window starts empty: keys from the previous window are gone.
        stats.add("other", 1)
        stats.batch_done()
        second = _window_line(stats)
        self.assertNotIn("rpc_count", _fields(second))
        self.assertEqual(_fields(second)["other"], "0.50")

    def test_reporters_append_preformatted_fields_and_run_every_window(self) -> None:
        stats = SamplingStats("P", every_n_batches=1, scope="s", log_fn=lambda _: None)
        stats.register_reporter(lambda: {"gauge": "7.50"})
        self.assertEqual(_fields(_window_line(stats))["gauge"], "7.50")
        self.assertEqual(_fields(_window_line(stats))["gauge"], "7.50")

    def test_last_report_is_none_until_a_window_closes(self) -> None:
        stats = SamplingStats("P", every_n_batches=2, scope="s", log_fn=lambda _: None)
        self.assertIsNone(stats.last_report)
        stats.batch_done()
        self.assertIsNone(stats.last_report)

    def test_concurrent_adds_are_not_lost(self) -> None:
        stats = SamplingStats("P", every_n_batches=1, scope="s", log_fn=lambda _: None)

        def worker() -> None:
            for _ in range(1000):
                stats.add("calls", 1)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(_fields(_window_line(stats))["calls"], "8000.00")

    def test_rejects_non_positive_window(self) -> None:
        with self.assertRaises(ValueError):
            SamplingStats("P", every_n_batches=0, scope="s")

    def test_tensor_map_bytes_counts_tensor_storage_only(self) -> None:
        message = {
            "ids": torch.zeros(10, dtype=torch.int64),
            "nfeats": torch.zeros(10, 4, dtype=torch.float32),
            "#META.flag": "not a tensor",
        }
        self.assertEqual(tensor_map_bytes(message), 10 * 8 + 10 * 4 * 4)


class SamplingStatsEnvTest(TestCase):
    def test_unset_zero_and_invalid_values_disable_stats(self) -> None:
        for value in (None, "0", "", "abc", "-5"):
            env = {}
            if value is not None:
                env = {SAMPLING_STATS_EVERY_N_BATCHES_ENV: value}
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(sampling_stats_every_n_batches(), 0, msg=repr(value))

    def test_positive_value_enables_stats(self) -> None:
        with mock.patch.dict(
            os.environ, {SAMPLING_STATS_EVERY_N_BATCHES_ENV: "50"}, clear=True
        ):
            self.assertEqual(sampling_stats_every_n_batches(), 50)


class SamplingStatsTagsTest(TestCase):
    def test_parser_accepts_valid_pairs(self) -> None:
        self.assertEqual(parse_sampling_stats_tags(""), "")
        self.assertEqual(parse_sampling_stats_tags("phase=a"), "phase=a")
        self.assertEqual(
            parse_sampling_stats_tags("phase=baseline_a,seed=3,v=1.5-x"),
            "phase=baseline_a seed=3 v=1.5-x",
        )

    def test_parser_ignores_invalid_input(self) -> None:
        for raw in ("phase", "phase=", "=a", "phase=a b", "phase=a,,b=1", "p=a,b"):
            self.assertEqual(parse_sampling_stats_tags(raw), "", msg=raw)

    def test_stats_line_carries_the_tags_after_the_scope(self) -> None:
        with mock.patch.dict(
            os.environ, {SAMPLING_STATS_TAGS_ENV: "phase=a,seed=3"}, clear=True
        ):
            stats = SamplingStats(
                "GLT_SAMPLING_STATS",
                every_n_batches=1,
                scope="worker=0",
                log_fn=lambda _: None,
            )
        line = _window_line(stats)
        self.assertTrue(
            line.startswith("GLT_SAMPLING_STATS worker=0 phase=a seed=3 batches=1 ")
        )

    def test_stats_line_without_valid_tags_is_unchanged(self) -> None:
        with mock.patch.dict(
            os.environ, {SAMPLING_STATS_TAGS_ENV: "not valid"}, clear=True
        ):
            stats = SamplingStats(
                "P", every_n_batches=1, scope="worker=0", log_fn=lambda _: None
            )
        self.assertTrue(_window_line(stats).startswith("P worker=0 batches=1 "))


class FrontierStatsTest(TestCase):
    def test_power_of_two_buckets(self) -> None:
        self.assertEqual(
            [power_of_two_bucket(count) for count in (0, 1, 2, 3, 4, 7, 8, 1024)],
            [0, 1, 2, 2, 3, 3, 4, 11],
        )

    def test_window_line_reports_histograms_and_resets(self) -> None:
        stats = SamplingStats(
            "P", every_n_batches=1, scope="worker=0", log_fn=lambda _: None
        )
        frontier = FrontierStats(stats)
        frontier.record_request(0)
        frontier.record_request(5)
        frontier.record_request(6)
        frontier.record_round(2, 10)
        frontier.record_iteration(0, 100)
        frontier.record_iteration(FRONTIER_MAX_ITERATION_INDEX + 5, 3)
        frontier.record_walk(4)
        _window_line(stats)

        report = frontier.last_report
        assert report is not None
        self.assertTrue(report.startswith("GLT_FRONTIER_STATS worker=0 "))
        fields = _fields(report)
        self.assertEqual(fields["request_ids"], "0:1,7:2")
        self.assertEqual(fields["round_remote_partitions"], "3:1")
        self.assertEqual(fields["round_local_ids"], "15:1")
        self.assertEqual(fields["iteration_frontier"], "3:1,127:1")
        self.assertEqual(fields["iteration_frontier.0"], "127:1")
        self.assertEqual(
            fields[f"iteration_frontier.{FRONTIER_MAX_ITERATION_INDEX}"], "3:1"
        )
        self.assertEqual(fields["walk_iterations"], "7:1")

        _window_line(stats)
        self.assertNotIn("request_ids", _fields(frontier.last_report or ""))

    def test_enabled_needs_a_truthy_value_and_a_positive_window(self) -> None:
        for frontier_value, every_n, expected in (
            ("1", "5", True),
            ("TRUE", "5", True),
            ("1", "0", False),
            ("yes", "5", False),
            ("", "5", False),
        ):
            with mock.patch.dict(
                os.environ,
                {
                    SAMPLING_FRONTIER_STATS_ENV: frontier_value,
                    SAMPLING_STATS_EVERY_N_BATCHES_ENV: every_n,
                },
                clear=True,
            ):
                self.assertEqual(sampling_frontier_stats_enabled(), expected)
