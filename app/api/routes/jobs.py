"""Create, read and delete jobs through the FastAPI router."""
from fastapi import APIRouter, HTTPException, Response

from app.models import CreateJobRequest, JobResponse
from app.services.job_registry import (
    create_job,
    delete_job_directory,
    require_job,
)
from app.services.job_state import delete_all_job_state

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.post("", response_model=JobResponse)
async def create_job_route(req: CreateJobRequest):
    """Create a draft job and its directory tree.

    Parameters
    ----------
    req : CreateJobRequest
        Validated request model containing the fields for this endpoint.

    Returns
    -------
    dict
        Persisted draft-job metadata.
    """
    return create_job(req.job_type)


@router.get("/{job_id}", response_model=JobResponse)
async def get_job_route(job_id: str):
    """Read persisted job metadata, returning HTTP 404 when absent.

    Parameters
    ----------
    job_id : str
        UUID string identifying the job within the configured data directory.

    Returns
    -------
    dict
        Persisted job metadata.

    Raises
    ------
    HTTPException
        HTTP 404 if the job is missing.
    """
    try:
        return require_job(job_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Job not found")


@router.delete("/{job_id}", status_code=204)
async def delete_job_route(job_id: str):
    """Remove a job directory and Redis state unless queued or running.

    Parameters
    ----------
    job_id : str
        UUID string identifying the job within the configured data directory.

    Returns
    -------
    Response
        Empty HTTP 204 response after deletion.

    Raises
    ------
    HTTPException
        HTTP 404 for a missing job or 409 if the job is queued or running.
    """
    try:
        job = require_job(job_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Job not found")

    if job.get("status") in {"queued", "running"}:
        raise HTTPException(
            status_code=409,
            detail="A queued or running job cannot be deleted.",
        )

    delete_all_job_state(job_id)
    delete_job_directory(job_id)

    return Response(status_code=204)
