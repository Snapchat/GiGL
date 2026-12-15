"""Class for interacting with Vertex AI.

Below are some brief definitions of the terminology used by Vertex AI Pipelines:

Resource name: A globally unique identifier for the pipeline, follows https://google.aip.dev/122 and is of the form projects/<project-id>/locations/<location>/pipelineJobs/<job-name>
Job name: aka job_id aka PipelineJob.name the name of a pipeline run, must be unique for a given project and location
Display name: AFAICT purely cosmetic name for a pipeline, can be filtered on but does not show up in the UI
Pipeline name: The name for the pipeline supplied by the pipeline definition (pipeline.yaml).

And a walkthrough to explain how the terminology is used:
```py
@kfp.dsl.component
def source() -> int:
    return 42

@kfp.dsl.component
def doubler(a: int) -> int:
    return a * 2

@kfp.dsl.component
def adder(a: int, b: int) -> int:
    return a + b

@kfp.dsl.pipeline
def get_pipeline() -> int: # NOTE: `get_pipeline` here is  the Pipeline name
    source_task = source()
    double_task = doubler(a=source_task.output)
    adder_task = adder(a=source_task.output, b=double_task.output)
    return adder_task.output

tempdir = tempfile.TemporaryDirectory()
tf = os.path.join(tempdir.name, "pipeline.yaml")
print(f"Writing pipeline definition to {tf}")
kfp.compiler.Compiler().compile(get_pipeline, tf)
job = aip.PipelineJob(
        display_name="this_is_our_pipeline_display_name",
        template_path=tf,
        pipeline_root="gs://my-bucket/pipeline-root",
)
    job.submit(service_account="my-sa@my-project.gserviceaccount.com")
```

Which outputs the following:
Creating PipelineJob
PipelineJob created. Resource name: projects/my-project-id/locations/us-central1/pipelineJobs/get-pipeline-20250226170755
To use this PipelineJob in another session:
pipeline_job = aiplatform.PipelineJob.get('projects/my-project-id/locations/us-central1/pipelineJobs/get-pipeline-20250226170755')
View Pipeline Job:
https://console.cloud.google.com/agent-platform/locations/us-central1/pipelines/runs/get-pipeline-20250226170755?project=my-project-id
Associating projects/my-project-id/locations/us-central1/pipelineJobs/get-pipeline-20250226170755 to Experiment: example-experiment


And `job` has some properties set as well:

```py
print(f"{job.display_name=}") # job.display_name='this_is_our_pipeline_display_name'
print(f"{job.resource_name=}") # job.resource_name='projects/my-project-id/locations/us-central1/pipelineJobs/get-pipeline-20250226170755'
print(f"{job.name=}") # job.name='get-pipeline-20250226170755' # NOTE: by default, the "job name" is the pipeline name + datetime
```
"""

import datetime
import time
from dataclasses import dataclass
from typing import Final, Optional, Sequence, Union, cast

from google.api_core.exceptions import FailedPrecondition
from google.cloud import aiplatform
from google.cloud.aiplatform_v1.types import (
    ContainerSpec,
    DiskSpec,
    MachineSpec,
    ReservationAffinity,
    WorkerPoolSpec,
    env_var,
)

from gigl.common import GcsUri, Uri
from gigl.common.logger import Logger

logger = Logger()

LEADER_WORKER_INTERNAL_IP_FILE_PATH_ENV_KEY: Final[str] = (
    "LEADER_WORKER_INTERNAL_IP_FILE_PATH"
)


DEFAULT_PIPELINE_TIMEOUT_S: Final[int] = 60 * 60 * 36  # 36 hours
DEFAULT_CUSTOM_JOB_TIMEOUT_S: Final[int] = 60 * 60 * 24  # 24 hours
_QUEUE_POLL_INTERVAL_S: Final[float] = 15.0
# A cancel request is a no-op for runs that already stopped or are stopping.
_NON_CANCELLABLE_PIPELINE_STATES: Final[frozenset[aiplatform.gapic.PipelineState]] = (
    frozenset(
        {
            aiplatform.gapic.PipelineState.PIPELINE_STATE_CANCELLING,
            aiplatform.gapic.PipelineState.PIPELINE_STATE_CANCELLED,
            aiplatform.gapic.PipelineState.PIPELINE_STATE_SUCCEEDED,
            aiplatform.gapic.PipelineState.PIPELINE_STATE_FAILED,
        }
    )
)
_CANCELLABLE_JOB_STATES: Final[frozenset[aiplatform.gapic.JobState]] = frozenset(
    {
        aiplatform.gapic.JobState.JOB_STATE_QUEUED,
        aiplatform.gapic.JobState.JOB_STATE_PENDING,
        aiplatform.gapic.JobState.JOB_STATE_RUNNING,
    }
)
_QUEUED_JOB_STATES: Final[frozenset[aiplatform.gapic.JobState]] = frozenset(
    {
        aiplatform.gapic.JobState.JOB_STATE_QUEUED,
        aiplatform.gapic.JobState.JOB_STATE_PENDING,
    }
)


class PipelineRunStoppedError(RuntimeError):
    """A pipeline run reached FAILED or CANCELLED.

    Raised by :meth:`VertexAIService.wait_for_run_completion`.

    Other errors from that wait, such as a timeout or a failed status request, are
    not this type.
    """

    def __init__(self, message: str, state: aiplatform.gapic.PipelineState) -> None:
        """
        Args:
            message: The error message.
            state: The state the run stopped in.
        """
        super().__init__(message)
        self.state = state


@dataclass
class VertexAiJobConfig:
    """Configuration for a Vertex AI CustomJob worker pool.

    Each field maps to a property on the ``WorkerPoolSpec`` /
    ``MachineSpec`` / ``DiskSpec`` / ``ContainerSpec`` protos that Vertex AI
    uses to describe a CustomJob.

    Example:
        >>> from google.cloud.aiplatform_v1.types import ReservationAffinity
        >>> reservation = ReservationAffinity(
        ...     reservation_affinity_type=ReservationAffinity.Type.SPECIFIC_RESERVATION,
        ...     key="compute.googleapis.com/reservation-name",
        ...     values=["projects/p/zones/us-central1-a/reservations/r"],
        ... )

    See https://docs.cloud.google.com/vertex-ai/docs/training/use-reservations
    for reservation prerequisites.

    Args:
        job_name: Display name and base ID used for the Vertex AI CustomJob.
        container_uri: Docker image URI containing the job binary.
        command: Entrypoint command executed inside the container.
        args: Optional command-line arguments appended after ``command``.
        environment_variables: Optional env vars injected into each worker
            replica.
        machine_type: Compute Engine machine type (e.g. ``n1-standard-4``).
        accelerator_type: Accelerator type string (e.g.
            ``NVIDIA_TESLA_A100``). ``ACCELERATOR_TYPE_UNSPECIFIED`` — the
            default — means CPU-only.
        accelerator_count: Number of accelerators per replica. Set to 0 for
            CPU-only jobs.
        replica_count: Number of worker replicas in the pool.
        boot_disk_type: Boot disk type for each replica (e.g. ``pd-ssd``).
        boot_disk_size_gb: Boot disk size in GB for each replica.
        labels: Optional key/value labels attached to the job (e.g. for
            billing / cost attribution).
        timeout_s: Optional job timeout in seconds. Falls back to
            ``DEFAULT_CUSTOM_JOB_TIMEOUT_S`` when ``None``.
            Vertex AI applies this to run time only, not to time spent
            waiting for capacity.
        queue_timeout_s: Optional bound, in seconds, on how long the job may
            sit in ``JOB_STATE_QUEUED`` or ``JOB_STATE_PENDING`` before it is
            cancelled client-side and a ``RuntimeError`` is raised.
            ``None`` — the default — waits for Vertex AI to resolve the job,
            which can take about 96 minutes when a region has no capacity.
        enable_web_access: Enables interactive shell access to workers via
            the Vertex AI web console.
        scheduling_strategy: Optional
            ``aiplatform.gapic.Scheduling.Strategy`` (e.g. spot,
            flex-start). ``None`` uses the Vertex AI default.
        reservation_affinity: Optional ``ReservationAffinity`` that maps to
            ``MachineSpec.reservation_affinity``. ``None`` uses the Vertex
            AI default (no reservation).
    """

    job_name: str
    container_uri: str
    command: list[str]
    args: Optional[list[str]] = None
    environment_variables: Optional[list[env_var.EnvVar]] = None
    machine_type: str = "n1-standard-4"
    accelerator_type: str = "ACCELERATOR_TYPE_UNSPECIFIED"
    accelerator_count: int = 0
    replica_count: int = 1
    boot_disk_type: str = "pd-ssd"
    boot_disk_size_gb: int = 100
    labels: Optional[dict[str, str]] = None
    timeout_s: Optional[int] = None
    queue_timeout_s: Optional[float] = None
    enable_web_access: bool = True
    scheduling_strategy: Optional[aiplatform.gapic.Scheduling.Strategy] = None
    reservation_affinity: Optional[ReservationAffinity] = None


class VertexAIService:
    """
    A class representing a Vertex AI service.

    Args:
        project (str): The project ID.
        location (str): The location of the service.
        service_account (str): The service account to use for authentication.
        staging_bucket (str): The staging bucket for the service.
    """

    def __init__(
        self,
        project: str,
        location: str,
        service_account: str,
        staging_bucket: str,
    ):
        self._project = project
        self._location = location
        self._service_account = service_account
        self._staging_bucket = staging_bucket
        aiplatform.init(
            project=self._project,
            location=self._location,
            staging_bucket=self._staging_bucket,
        )

    @property
    def project(self) -> str:
        """The GCP project that is being used for this service."""
        return self._project

    def launch_job(self, job_config: VertexAiJobConfig) -> aiplatform.CustomJob:
        """
        Launch a Vertex AI CustomJob.
        See the docs for more info.
        https://cloud.google.com/python/docs/reference/aiplatform/latest/google.cloud.aiplatform.CustomJob

        Args:
            job_config (VertexAiJobConfig): The configuration for the job.

        Returns:
            The completed CustomJob.
        """
        logger.info(f"Running Vertex AI job: {job_config.job_name}")

        machine_spec = _create_machine_spec(job_config)

        # This file is used to store the leader worker's internal IP address.
        # Whenever `connect_worker_pool()` is called, the leader worker will
        # write its internal IP address to this file. The other workers will
        # read this file to get the leader worker's internal IP address.
        # See connect_worker_pool() implementation for more details.
        leader_worker_internal_ip_file_path = GcsUri.join(
            self._staging_bucket,
            job_config.job_name,
            datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
            "leader_worker_internal_ip.txt",
        )
        env_vars: list[env_var.EnvVar] = [
            env_var.EnvVar(
                name=LEADER_WORKER_INTERNAL_IP_FILE_PATH_ENV_KEY,
                value=leader_worker_internal_ip_file_path.uri,
            )
        ]
        if job_config.environment_variables:
            env_vars.extend(job_config.environment_variables)

        container_spec = _create_container_spec(job_config, env_vars)

        disk_spec = _create_disk_spec(job_config)

        assert job_config.replica_count >= 1, (
            "Replica count can be at minumum 1, i.e. leader worker"
        )

        leader_worker_spec = WorkerPoolSpec(
            machine_spec=machine_spec,
            container_spec=container_spec,
            disk_spec=disk_spec,
            replica_count=1,
        )

        worker_pool_specs: list[WorkerPoolSpec] = [leader_worker_spec]

        if job_config.replica_count > 1:
            worker_spec = WorkerPoolSpec(
                machine_spec=machine_spec,
                container_spec=container_spec,
                disk_spec=disk_spec,
                replica_count=job_config.replica_count - 1,
            )
            worker_pool_specs.append(worker_spec)

        logger.info(
            f"Running Custom job {job_config.job_name} with worker_pool_specs {worker_pool_specs}, in project: {self._project}/{self._location} using staging bucket: {self._staging_bucket}, and attached labels: {job_config.labels}"
        )

        if not job_config.timeout_s:
            logger.info(
                f"No timeout set for Vertex AI job, setting default timeout to {DEFAULT_CUSTOM_JOB_TIMEOUT_S / 60 / 60} hours"
            )
            job_config.timeout_s = DEFAULT_CUSTOM_JOB_TIMEOUT_S
        else:
            logger.info(
                f"Running Vertex AI job with timeout {job_config.timeout_s} seconds"
            )

        return self._submit_job(worker_pool_specs, job_config)

    def launch_graph_store_job(
        self,
        compute_pool_job_config: VertexAiJobConfig,
        storage_pool_job_config: VertexAiJobConfig,
    ) -> aiplatform.CustomJob:
        """Launch a Vertex AI Graph Store job.

        This launches one Vertex AI CustomJob with two worker pools, see
        https://cloud.google.com/vertex-ai/docs/training/distributed-training
        for more details.

        NOTE:
            We use the job_name, timeout, and enable_web_access from the compute pool job config.
            These fields, if set on the storage pool job config, will be ignored.
            Each pool uses the ``environment_variables`` of its own job config.

        Args:
            compute_pool_job_config (VertexAiJobConfig): The configuration for the compute pool job.
            storage_pool_job_config (VertexAiJobConfig): The configuration for the storage pool job.

        Returns:
            The completed CustomJob.
        """
        storage_machine_spec = _create_machine_spec(storage_pool_job_config)
        compute_machine_spec = _create_machine_spec(compute_pool_job_config)
        storage_disk_spec = _create_disk_spec(storage_pool_job_config)
        compute_disk_spec = _create_disk_spec(compute_pool_job_config)

        storage_container_spec = _create_container_spec(
            storage_pool_job_config, storage_pool_job_config.environment_variables
        )
        compute_container_spec = _create_container_spec(
            compute_pool_job_config, compute_pool_job_config.environment_variables
        )

        worker_pool_specs: list[Union[WorkerPoolSpec, dict]] = []

        leader_worker_spec = WorkerPoolSpec(
            machine_spec=compute_machine_spec,
            container_spec=compute_container_spec,
            disk_spec=compute_disk_spec,
            replica_count=1,
        )
        worker_pool_specs.append(leader_worker_spec)
        if compute_pool_job_config.replica_count > 1:
            worker_spec = WorkerPoolSpec(
                machine_spec=compute_machine_spec,
                container_spec=compute_container_spec,
                disk_spec=compute_disk_spec,
                replica_count=compute_pool_job_config.replica_count - 1,
            )
            worker_pool_specs.append(worker_spec)
        else:
            worker_pool_specs.append({})

        worker_spec = WorkerPoolSpec(
            machine_spec=storage_machine_spec,
            container_spec=storage_container_spec,
            disk_spec=storage_disk_spec,
            replica_count=storage_pool_job_config.replica_count,
        )
        worker_pool_specs.append(worker_spec)

        return self._submit_job(worker_pool_specs, compute_pool_job_config)

    def _submit_job(
        self,
        worker_pool_specs: Sequence[Union[WorkerPoolSpec, dict]],
        job_config: VertexAiJobConfig,
    ) -> aiplatform.CustomJob:
        """Submit a job to Vertex AI and wait for it to complete."""
        job = aiplatform.CustomJob(
            display_name=job_config.job_name,
            # CustomJob's annotation requires a homogeneous list, but runtime iterates and accepts mixed entries.
            worker_pool_specs=cast(list[WorkerPoolSpec], worker_pool_specs),
            project=self._project,
            location=self._location,
            labels=job_config.labels,
            staging_bucket=self._staging_bucket,
        )
        job.submit(
            service_account=self._service_account,
            timeout=job_config.timeout_s,
            enable_web_access=job_config.enable_web_access,
            scheduling_strategy=job_config.scheduling_strategy,
        )
        job.wait_for_resource_creation()
        logger.info(f"Created job: {job.resource_name}")
        # Copying https://github.com/googleapis/python-aiplatform/blob/v1.48.0/google/cloud/aiplatform/jobs.py#L207-L215
        # Since for some reason upgrading from VertexAI v1.27.1 to v1.48.0
        # caused the logs to occasionally not be printed.
        logger.info(
            f"See job logs at: https://console.cloud.google.com/agent-platform/locations/{self._location}/training/{job.name}?project={self._project}"
        )
        if job_config.queue_timeout_s is not None:
            _wait_for_job_to_leave_queue(job, job_config.queue_timeout_s)
        job.wait_for_completion()
        return job

    def run_pipeline(
        self,
        display_name: str,
        template_path: Uri,
        run_keyword_args: dict[str, str],
        job_id: Optional[str] = None,
        labels: Optional[dict[str, str]] = None,
        experiment: Optional[str] = None,
    ) -> aiplatform.PipelineJob:
        """
        Runs a pipeline using the Vertex AI Pipelines service.
        For more info, see the Vertex AI docs
        https://cloud.google.com/python/docs/reference/aiplatform/latest/google.cloud.aiplatform.PipelineJob#google_cloud_aiplatform_PipelineJob_submit

        Args:
            display_name (str): The display of the pipeline.
            template_path (Uri): The path to the compiled pipeline YAML.
            run_keyword_args (dict[str, str]): Runtime arguements passed to your pipeline.
            job_id (Optional[str]): The ID of the job. If not provided will be the *pipeline_name* + datetime.
                                    Note: The pipeline_name and display_name are *not* the same.
                                    Note: pipeline_name comes is defined in the `template_path` and ultimately comes from Python pipeline definition.
                                    If provided, must be unique.
            labels (Optional[dict[str, str]]): Labels to associate with the run.
            experiment (Optional[str]): The name of the experiment to associate the run with.
        Returns:
            The PipelineJob created.
        """
        job = aiplatform.PipelineJob(
            display_name=display_name,
            template_path=template_path.uri,
            parameter_values=run_keyword_args,
            job_id=job_id,
            project=self._project,
            location=self._location,
            labels=labels,
        )
        job.submit(service_account=self._service_account, experiment=experiment)
        logger.info(f"Created run: {job.resource_name}")
        if experiment:
            logger.info(
                f"Associated run {job.resource_name} with experiment: {experiment}"
            )
        if labels:
            logger.info(f"Associated run {job.resource_name} with labels: {labels}")

        # For whatever reason VAI stopped logging run URLS...
        logger.info(
            f"See run at: {VertexAIService.get_pipeline_run_url(self._project, self._location, job.name)}"
        )

        return job

    def get_pipeline_job_from_job_name(self, job_name: str) -> aiplatform.PipelineJob:
        """Fetches the pipeline job with the given job name."""
        return aiplatform.PipelineJob.get(
            f"projects/{self._project}/locations/{self._location}/pipelineJobs/{job_name}"
        )

    @staticmethod
    def get_pipeline_run_url(project: str, location: str, job_name: str) -> str:
        """Returns the URL for the pipeline run."""
        return f"https://console.cloud.google.com/agent-platform/locations/{location}/pipelines/runs/{job_name}?project={project}"

    @staticmethod
    def cancel_pipeline_run(resource_name: str) -> bool:
        """Request a cancel for a pipeline run unless it already stopped or is stopping.

        A second cancel on the same run is a no-op, so callers can cancel the same run
        from more than one place without special handling.

        Example:
            >>> VertexAIService.cancel_pipeline_run(
            ...     "projects/p/locations/us-central1/pipelineJobs/run-1"
            ... )
            True

        Args:
            resource_name: Full resource name of the pipeline run.

        Returns:
            True if a cancel was requested, False if the run was already in a
            cancelling or terminal state.
        """
        run = aiplatform.PipelineJob.get(resource_name)
        state = run.state
        state_name = state.name if state is not None else "UNKNOWN"
        if state in _NON_CANCELLABLE_PIPELINE_STATES:
            logger.info(
                f"Pipeline run {resource_name} is {state_name}; nothing to cancel."
            )
            return False
        logger.info(f"Cancelling pipeline run {resource_name} (state {state_name}).")
        try:
            run.cancel()
        except FailedPrecondition as e:
            # The run reached a terminal state between the state check and the cancel.
            logger.info(f"Pipeline run {resource_name} ended before the cancel: {e}")
            return False
        return True

    @staticmethod
    def cancel_pipeline_runs_with_label(
        project: str, location: str, label_key: str, label_value: str
    ) -> list[str]:
        """Cancel every pipeline run in a project and location that carries a label.

        Runs that already stopped or are stopping are skipped, as in
        :meth:`cancel_pipeline_run`.

        A failed cancel does not stop the loop.
        Every matching run gets a cancel request before the errors are raised.

        Example:
            >>> VertexAIService.cancel_pipeline_runs_with_label(
            ...     project="my-project",
            ...     location="us-central1",
            ...     label_key="github_run_id",
            ...     label_value="123456",
            ... )
            ['projects/my-project/locations/us-central1/pipelineJobs/run-1']

        Args:
            project: Google Cloud project of the runs.
            location: Vertex AI region of the runs.
            label_key: Label key to match.
            label_value: Label value to match.

        Returns:
            Resource names of the runs a cancel was requested for.

        Raises:
            ExceptionGroup: If one or more cancels failed.
                It holds one error for each failed run.
        """
        runs = aiplatform.PipelineJob.list(
            filter=f'labels.{label_key}="{label_value}"',
            project=project,
            location=location,
        )
        cancelled: list[str] = []
        errors: list[Exception] = []
        for run in runs:
            try:
                if VertexAIService.cancel_pipeline_run(run.resource_name):
                    cancelled.append(run.resource_name)
            except Exception as e:
                logger.warning(
                    f"Could not cancel pipeline run {run.resource_name}: {e!r}"
                )
                errors.append(e)
        if errors:
            raise ExceptionGroup(
                f"{len(errors)} pipeline run cancel(s) failed for label "
                f"{label_key}={label_value}",
                errors,
            )
        return cancelled

    def cancel_custom_jobs_with_name(self, display_names: Sequence[str]) -> list[str]:
        """Cancel the active CustomJobs with the given display names.

        Jobs that are not queued, pending, or running are logged and skipped.

        A failed lookup or cancel does not stop the loop.
        Every name is tried before the errors are raised.

        Example:
            >>> service.cancel_custom_jobs_with_name(["gigl_train_my_job"])
            ['projects/p/locations/us-central1/customJobs/123']

        Args:
            display_names: Exact display names to look up in this service's project
                and location.

        Returns:
            Resource names of the jobs a cancel was requested for.

        Raises:
            ExceptionGroup: If one or more lookups or cancels failed.
                It holds one error for each failure.
        """
        cancelled: list[str] = []
        errors: list[Exception] = []
        for display_name in display_names:
            try:
                # ``list`` is typed on the base resource class; it returns CustomJobs here.
                jobs = cast(
                    list[aiplatform.CustomJob],
                    aiplatform.CustomJob.list(
                        filter=f'display_name="{display_name}"',
                        project=self._project,
                        location=self._location,
                    ),
                )
            except Exception as e:
                logger.warning(f"Could not list custom jobs {display_name}: {e!r}")
                errors.append(e)
                continue
            for job in jobs:
                state = job.state
                if state not in _CANCELLABLE_JOB_STATES:
                    logger.info(
                        f"Custom job {job.resource_name} ({display_name}) is "
                        f"{state.name}; nothing to cancel."
                    )
                    continue
                logger.info(
                    f"Cancelling custom job {job.resource_name} ({display_name}, "
                    f"state {state.name})."
                )
                try:
                    job.cancel()
                except Exception as e:
                    logger.warning(
                        f"Could not cancel custom job {job.resource_name}: {e!r}"
                    )
                    errors.append(e)
                    continue
                cancelled.append(job.resource_name)
        if errors:
            raise ExceptionGroup(
                f"{len(errors)} custom job lookup(s) or cancel(s) failed", errors
            )
        return cancelled

    @staticmethod
    def wait_for_run_completion(
        resource_name: str,
        timeout: float = DEFAULT_PIPELINE_TIMEOUT_S,
        polling_period_s: int = 60,
    ) -> None:
        """
        Waits for a run to complete.

        Args:
            resource_name (str): The resource name of the run.
            timeout (float): The maximum time to wait for the run to complete, in seconds. Defaults to 7200.
            polling_period_s (int): The time to wait between polling the run status, in seconds. Defaults to 60.
        Returns:
            None
        Raises:
            PipelineRunStoppedError: If the run reaches FAILED or CANCELLED.
            RuntimeError: If the run does not finish before ``timeout``. The run is cancelled first.
        """
        start_time = time.time()
        logger.info(f"Waiting for run to complete: {resource_name}")
        run = aiplatform.PipelineJob.get(resource_name=resource_name)
        while start_time + timeout > time.time():
            # Note that accesses to `run.state` cause a network call under the hood.
            # We should be careful with accessing this too frequently, and "cache"
            # the state if we need to access it multiple times in short succession.
            state = run.state
            logger.info(
                f"Run {resource_name} in state: {state.name if state else state}"
            )
            if state == aiplatform.gapic.PipelineState.PIPELINE_STATE_SUCCEEDED:
                logger.info("Vertex AI finished with status Succeeded!")
                return
            elif state in (
                aiplatform.gapic.PipelineState.PIPELINE_STATE_FAILED,
                aiplatform.gapic.PipelineState.PIPELINE_STATE_CANCELLED,
            ):
                run_link = VertexAIService.get_pipeline_run_url(
                    run.project, run.location, run.name
                )
                raise PipelineRunStoppedError(
                    f"Vertex AI run {run.name} stopped with status: {state.name}. See run at: {run_link}",
                    state=state,
                )
            time.sleep(polling_period_s)

        else:
            logger.warning(
                f"Timeout ({timeout} seconds) reached. Canceling the run {run.name}."
            )
            run_link = VertexAIService.get_pipeline_run_url(
                run.project, run.location, run.name
            )
            run.cancel()
            raise RuntimeError(
                f"Vertex AI run {run.name} timed out after {timeout} seconds. Canceled the run. "
                f"Please check the Vertex AI page {run_link} to trace down the error."
            )


def _wait_for_job_to_leave_queue(
    job: aiplatform.CustomJob,
    queue_timeout_s: float,
    poll_interval_s: float = _QUEUE_POLL_INTERVAL_S,
) -> None:
    """Block until ``job`` leaves the Vertex AI queue, or cancel it at the deadline.

    Vertex AI's ``scheduling.timeout`` caps run time only.
    A job that cannot get capacity sits in ``JOB_STATE_QUEUED`` or ``JOB_STATE_PENDING``
    until Vertex AI fails it with "Resources are insufficient in region", which has
    taken about 96 minutes in us-central1.
    This gives the caller a client-side bound on that wait.

    Args:
        job: The submitted job. Its resource must already exist.
        queue_timeout_s: Seconds the job may stay queued before it is cancelled.
        poll_interval_s: Seconds between state reads. Each read is a network call.

    Raises:
        RuntimeError: If the job is still queued at the deadline. The job is cancelled first.
    """
    deadline = time.time() + queue_timeout_s
    while True:
        state = job.state
        if state not in _QUEUED_JOB_STATES:
            return
        if time.time() >= deadline:
            logger.warning(
                f"Vertex AI job {job.resource_name} is still {state.name} after "
                f"{queue_timeout_s} seconds. Cancelling it."
            )
            job.cancel()
            raise RuntimeError(
                f"Vertex AI job {job.resource_name} was still queued after {queue_timeout_s} "
                f"seconds and was cancelled. The region likely has no capacity for the "
                f"requested machine types."
            )
        time.sleep(poll_interval_s)


def _create_machine_spec(job_config: VertexAiJobConfig) -> MachineSpec:
    """Get the machine spec for a job config."""
    machine_spec = MachineSpec(
        machine_type=job_config.machine_type,
        accelerator_type=job_config.accelerator_type,
        accelerator_count=job_config.accelerator_count,
        reservation_affinity=job_config.reservation_affinity,
    )
    return machine_spec


def _create_container_spec(
    job_config: VertexAiJobConfig, env_vars: Optional[list[env_var.EnvVar]] = None
) -> ContainerSpec:
    """Get the container spec for a job config."""
    container_spec = ContainerSpec(
        image_uri=job_config.container_uri,
        command=job_config.command,
        args=job_config.args,
        env=env_vars,
    )
    return container_spec


def _create_disk_spec(job_config: VertexAiJobConfig) -> DiskSpec:
    """Get the disk spec for a job config."""
    disk_spec = DiskSpec(
        boot_disk_type=job_config.boot_disk_type,
        boot_disk_size_gb=job_config.boot_disk_size_gb,
    )
    return disk_spec
