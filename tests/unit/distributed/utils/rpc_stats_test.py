import asyncio
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import torch
from absl.testing import absltest
from graphlearn_torch.sampler import NeighborOutput

from gigl.distributed.constants import (
    SAMPLING_RPC_STATS_ENV,
    SAMPLING_STATS_EVERY_N_BATCHES_ENV,
)
from gigl.distributed.utils.rpc_stats import (
    LOOP_LAG_MAX_RETAINED_SAMPLES,
    EventLoopLagProbe,
    payload_bytes,
    sampling_rpc_stats_enabled,
    timed_run_in_executor,
)
from gigl.distributed.utils.sampling_stats import SamplingStats
from tests.test_assets.test_case import TestCase


def _parse_line(line: str) -> dict[str, str]:
    return dict(tok.partition("=")[::2] for tok in line.split() if "=" in tok)


def _window_line(stats: SamplingStats) -> str:
    line = stats.batch_done()
    assert line is not None
    return line


class PayloadAndEnabledTest(TestCase):
    def test_payload_bytes_counts_tensors_and_neighbor_outputs(self) -> None:
        ids = torch.zeros(5, dtype=torch.int64)
        output = NeighborOutput(ids, ids, None)
        self.assertEqual(payload_bytes((ids, 3, None)), 40)
        self.assertEqual(payload_bytes(output), 80)
        self.assertEqual(payload_bytes([(ids, ids, ids), (ids, ids, ids)]), 240)

    def test_enabled_needs_both_variables(self) -> None:
        for rpc_value, every_n, expected in (
            ("1", "0", False),
            ("true", "5", True),
            ("yes", "5", False),
            ("", "5", False),
        ):
            with mock.patch.dict(
                os.environ,
                {
                    SAMPLING_RPC_STATS_ENV: rpc_value,
                    SAMPLING_STATS_EVERY_N_BATCHES_ENV: every_n,
                },
            ):
                self.assertEqual(sampling_rpc_stats_enabled(), expected)


class EventLoopLagProbeTest(TestCase):
    def _probe(self, **kwargs) -> tuple[EventLoopLagProbe, SamplingStats]:
        stats = SamplingStats("S", every_n_batches=1, scope="x", log_fn=lambda _: None)
        return EventLoopLagProbe(stats, **kwargs), stats

    def test_window_statistics_and_reset(self) -> None:
        probe, stats = self._probe()
        for overshoot_ms in range(1, 101):
            probe.record(float(overshoot_ms))
        fields = _parse_line(_window_line(stats))
        self.assertEqual(fields["loop_lag_samples"], "100")
        self.assertEqual(fields["loop_lag_mean_ms"], "50.500")
        self.assertEqual(fields["loop_lag_p50_ms"], "50.000")
        self.assertEqual(fields["loop_lag_p99_ms"], "99.000")
        self.assertEqual(fields["loop_lag_max_ms"], "100.000")
        self.assertNotIn("loop_lag_samples", _parse_line(_window_line(stats)))

    def test_retained_samples_are_bounded_but_counts_and_max_are_exact(self) -> None:
        probe, stats = self._probe()
        for _ in range(LOOP_LAG_MAX_RETAINED_SAMPLES):
            probe.record(1.0)
        probe.record(500.0)
        fields = _parse_line(_window_line(stats))
        self.assertEqual(
            fields["loop_lag_samples"], str(LOOP_LAG_MAX_RETAINED_SAMPLES + 1)
        )
        self.assertEqual(fields["loop_lag_max_ms"], "500.000")
        self.assertEqual(fields["loop_lag_p99_ms"], "1.000")

    def test_probe_samples_a_busy_loop_and_stops_cleanly(self) -> None:
        probe, stats = self._probe(interval_seconds=0.002)
        loop = asyncio.new_event_loop()
        loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
        loop_thread.start()
        probe.start(loop)

        async def block_the_loop() -> None:
            time.sleep(0.1)

        asyncio.run_coroutine_threadsafe(block_the_loop(), loop).result()
        time.sleep(0.05)
        probe.stop()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=5)
        self.assertFalse(loop_thread.is_alive())
        self.assertEqual(
            [task for task in asyncio.all_tasks(loop) if not task.done()], []
        )
        loop.close()
        fields = _parse_line(_window_line(stats))
        self.assertGreater(int(fields["loop_lag_samples"]), 1)
        # The 100 ms block delays the sleep that was pending when it began by most of that.
        self.assertGreater(float(fields["loop_lag_max_ms"]), 50.0)

    def test_stop_without_a_running_loop_returns(self) -> None:
        probe, _ = self._probe()
        probe.stop()
        loop = asyncio.new_event_loop()
        probe.start(loop)
        probe.stop()
        loop.close()


class TimedRunInExecutorTest(TestCase):
    def _run(self, func, *args) -> tuple[object, dict[str, str]]:
        stats = SamplingStats("S", every_n_batches=1, scope="x", log_fn=lambda _: None)

        async def main() -> object:
            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor(max_workers=1) as executor:
                loop.set_default_executor(executor)
                return await timed_run_in_executor(stats, loop, func, *args)

        result = asyncio.run(main())
        return result, _parse_line(_window_line(stats))

    def test_returns_result_and_records_queue_run_and_resume(self) -> None:
        def sleepy(value: int) -> int:
            time.sleep(0.05)
            return value + 1

        result, fields = self._run(sleepy, 1)
        self.assertEqual(result, 2)
        self.assertEqual(fields["ppr_exec_calls"], "1.00")
        self.assertGreaterEqual(float(fields["ppr_exec_run_ms"]), 45.0)
        self.assertGreaterEqual(float(fields["ppr_exec_queue_ms"]), 0.0)
        self.assertGreaterEqual(float(fields["ppr_exec_resume_ms"]), 0.0)
        self.assertLess(float(fields["ppr_exec_queue_ms"]), 45.0)

    def test_queue_delay_counts_waiting_for_a_busy_executor_thread(self) -> None:
        stats = SamplingStats("S", every_n_batches=1, scope="x", log_fn=lambda _: None)

        async def main() -> None:
            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor(max_workers=1) as executor:
                loop.set_default_executor(executor)
                await asyncio.gather(
                    timed_run_in_executor(stats, loop, time.sleep, 0.1),
                    timed_run_in_executor(stats, loop, time.sleep, 0.0),
                )

        asyncio.run(main())
        fields = _parse_line(_window_line(stats))
        self.assertEqual(fields["ppr_exec_calls"], "2.00")
        # Per-batch total: the second call queued for about the first call's 100 ms.
        self.assertGreaterEqual(float(fields["ppr_exec_queue_ms"]), 90.0)

    def test_failing_function_still_records_and_raises(self) -> None:
        def boom() -> None:
            raise RuntimeError("boom")

        stats = SamplingStats("S", every_n_batches=1, scope="x", log_fn=lambda _: None)

        async def main() -> None:
            await timed_run_in_executor(stats, asyncio.get_running_loop(), boom)

        with self.assertRaisesRegex(RuntimeError, "boom"):
            asyncio.run(main())
        self.assertEqual(_parse_line(_window_line(stats))["ppr_exec_calls"], "1.00")


if __name__ == "__main__":
    absltest.main()
