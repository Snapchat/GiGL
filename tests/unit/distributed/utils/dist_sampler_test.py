import multiprocessing
import os
import subprocess
import sys
import time
from typing import Optional
from unittest.mock import MagicMock, patch

import torch
from absl.testing import absltest

from gigl.distributed.constants import (
    FEATURE_TRANSPORT_ENV,
    PPR_NEIGHBOR_TRANSPORT_ENV,
    FeatureTransport,
    NeighborTransport,
)
from gigl.distributed.sampler_options import (
    KHopNeighborSamplerOptions,
    PPRSamplerOptions,
)
from gigl.distributed.utils.dist_sampler import (
    create_dist_sampler,
    join_workers_with_shared_deadline,
)
from tests.test_assets.test_case import TestCase


class JoinWorkersWithSharedDeadlineTest(TestCase):
    def test_unresponsive_workers_share_one_deadline(self) -> None:
        # Fork, not spawn: a spawned child re-imports the test runner, which takes seconds.
        context = multiprocessing.get_context("fork")
        # Like sampling workers blocked on a full channel: they never exit on their own.
        workers = [
            context.Process(target=time.sleep, args=(600,), daemon=True)
            for _ in range(4)
        ]
        for worker in workers:
            worker.start()
            self.addCleanup(worker.join)
            self.addCleanup(worker.terminate)

        start = time.monotonic()
        join_workers_with_shared_deadline(workers, timeout=0.5)
        elapsed = time.monotonic() - start

        # A wait for each worker would take 4 * 0.5 = 2 seconds.
        self.assertGreaterEqual(elapsed, 0.5)
        self.assertLess(elapsed, 1.5)
        self.assertTrue(all(worker.is_alive() for worker in workers))


class CreateDistSamplerTransportTest(TestCase):
    def setUp(self) -> None:
        super().setUp()
        self._data = MagicMock()
        self._channel = MagicMock()
        self._sampling_config = MagicMock(seed=7)
        self._worker_options = MagicMock(worker_concurrency=1)
        self._degree_tensors = torch.ones(3, dtype=torch.int32)

    def _create(
        self,
        sampler_options: KHopNeighborSamplerOptions | PPRSamplerOptions,
        neighbor_transport: Optional[NeighborTransport] = None,
        feature_transport: Optional[FeatureTransport] = None,
    ) -> None:
        create_dist_sampler(
            data=self._data,
            sampling_config=self._sampling_config,
            worker_options=self._worker_options,
            channel=self._channel,
            sampler_options=sampler_options,
            degree_tensors=self._degree_tensors,
            current_device=torch.device("cpu"),
            neighbor_transport=neighbor_transport,
            feature_transport=feature_transport,
        )

    def test_create_dist_sampler_builds_the_native_fetch_sampler_only_when_asked(
        self,
    ) -> None:
        with (
            patch(
                "gigl.distributed.utils.dist_sampler.DistPPRNeighborSampler"
            ) as python_sampler,
            patch(
                "gigl.distributed.native_fetch_ppr_sampler.NativeFetchDistPPRNeighborSampler"
            ) as native_sampler,
            patch(
                "gigl.distributed.utils.dist_sampler.DistNeighborSampler"
            ) as khop_sampler,
        ):
            self._create(PPRSamplerOptions())
            python_sampler.assert_called_once()
            native_sampler.assert_not_called()
            python_kwargs = python_sampler.call_args.kwargs

            python_sampler.reset_mock()
            self._create(PPRSamplerOptions(), neighbor_transport=NeighborTransport.TCP)
            python_sampler.assert_not_called()
            native_sampler.assert_called_once()
            self.assertEqual(native_sampler.call_args.kwargs, python_kwargs)

            native_sampler.reset_mock()
            with patch.dict(os.environ, {PPR_NEIGHBOR_TRANSPORT_ENV: "tcp"}):
                self._create(PPRSamplerOptions())
            python_sampler.assert_called_once()
            native_sampler.assert_not_called()

            python_sampler.reset_mock()
            self._create(
                KHopNeighborSamplerOptions(num_neighbors=[2]),
                neighbor_transport=NeighborTransport.TCP,
            )
            python_sampler.assert_not_called()
            native_sampler.assert_not_called()
            khop_sampler.assert_called_once()

    def test_create_dist_sampler_passes_the_feature_transport_only_when_set(
        self,
    ) -> None:
        for sampler_options, sampler_path in (
            (
                KHopNeighborSamplerOptions(num_neighbors=[2]),
                "gigl.distributed.utils.dist_sampler.DistNeighborSampler",
            ),
            (
                PPRSamplerOptions(),
                "gigl.distributed.utils.dist_sampler.DistPPRNeighborSampler",
            ),
        ):
            with patch(sampler_path) as sampler_class:
                self._create(sampler_options)
                default_kwargs = sampler_class.call_args.kwargs
                self.assertNotIn("feature_transport", default_kwargs)

                sampler_class.reset_mock()
                with patch.dict(os.environ, {FEATURE_TRANSPORT_ENV: "tcp"}):
                    self._create(sampler_options)
                self.assertEqual(sampler_class.call_args.kwargs, default_kwargs)

                sampler_class.reset_mock()
                self._create(sampler_options, feature_transport=FeatureTransport.TCP)
                self.assertIs(
                    sampler_class.call_args.kwargs["feature_transport"],
                    FeatureTransport.TCP,
                )

    def test_create_dist_sampler_passes_the_feature_transport_to_the_native_fetch_ppr_sampler(
        self,
    ) -> None:
        with patch(
            "gigl.distributed.native_fetch_ppr_sampler.NativeFetchDistPPRNeighborSampler"
        ) as native_sampler:
            self._create(
                PPRSamplerOptions(),
                neighbor_transport=NeighborTransport.TCP,
                feature_transport=FeatureTransport.TCP,
            )
        self.assertIs(
            native_sampler.call_args.kwargs["feature_transport"], FeatureTransport.TCP
        )

    def test_importing_the_factory_and_loader_does_not_load_the_native_extension(
        self,
    ) -> None:
        code = (
            "import sys\n"
            "import torch\n"
            "import gigl.distributed.utils.dist_sampler\n"
            "import gigl.distributed.base_dist_loader\n"
            "assert 'gigl_core.neighbor_fetch' not in sys.modules\n"
            "assert 'gigl.distributed.native_fetch_ppr_sampler' not in sys.modules\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    absltest.main()
