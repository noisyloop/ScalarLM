
from cray_infra.util.get_config import get_config
from cray_infra.util.safe_extract import safe_extractall, UnsafeArchiveError

from fastapi import Request, HTTPException, status
from starlette.requests import ClientDisconnect

from streaming_form_data.targets import FileTarget, ValueTarget
from streaming_form_data import StreamingFormDataParser
from streaming_form_data.validators import MaxSizeValidator
from streaming_form_data.validators import ValidationError

from typing import Dict

import os
import tempfile
import hashlib
import time
import json
import tarfile
import shutil

import logging

logger = logging.getLogger(__name__)

async def upload_training_data(request: Request):
    config = get_config()
    max_file_size = config["max_upload_file_size"]
    max_request_body_size = config["max_upload_file_size"] * 2

    # Each upload gets its own temp file. A shared fixed path let two
    # concurrent uploads overwrite each other's archive mid-stream.
    temp_filepath = get_temp_filepath()

    try:
        body_validator = MaxBodySizeValidator(max_request_body_size)

        file = FileTarget(temp_filepath, validator=MaxSizeValidator(max_file_size))
        params = ValueTarget()
        parser = StreamingFormDataParser(headers=request.headers)
        parser.register("file", file)
        parser.register("params", params)

        start_time = time.time()
        async for chunk in request.stream():
            body_validator(chunk)
            parser.data_received(chunk)

        end_time = time.time()

        if not file.multipart_filename:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="File is missing"
            )

        file_size = get_file_size(temp_filepath)
        elapsed = max(end_time - start_time, 1e-9)
        logger.info(f"Uploaded file in {elapsed} seconds")
        logger.info(f"Uploaded file to {temp_filepath}")
        logger.info(f"Uploaded file size: {file_size} bytes")
        logger.info(f"Transfer rate: {file_size / (1.0e6 * elapsed)} MB/sec")

        try:
            train_args = json.loads(params.value)
        except (ValueError, TypeError) as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"'params' form field must be a JSON object: {e}",
            )
        if not isinstance(train_args, dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="'params' form field must be a JSON object",
            )

        file_hash = get_file_hash(temp_filepath)

        final_filepath, train_args = extract_and_prepare_job(
            temp_filepath, file_hash.hexdigest(), train_args
        )

        return final_filepath, train_args

    except HTTPException:
        raise
    except ClientDisconnect:
        logger.warning("Client Disconnected")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Client disconnected during upload"
        )
    except MaxBodySizeException as e:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Maximum request body size limit ({max_request_body_size} bytes) exceeded ({e.body_len} bytes read)",
        )
    except ValidationError:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Maximum file size limit ({max_file_size} bytes) exceeded",
        )
    except (UnsafeArchiveError, tarfile.TarError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Rejected training archive: {e}",
        )
    except Exception as e:
        # Log the backtrace
        logger.exception(e)

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"There was an error uploading the file: {e}",
        )
    finally:
        # Always remove the uploaded tarball, including on failure paths.
        if os.path.exists(temp_filepath):
            os.remove(temp_filepath)


def get_temp_filepath():
    # Unique per upload so concurrent uploads never share a file.
    fd, path = tempfile.mkstemp(prefix="training_job_", suffix=".tar.gz")
    os.close(fd)
    return path


def get_file_hash(filepath: str):
    # Get the hash of the file
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        # Read and update hash string value in blocks of 4K
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)

    return sha256_hash


class MaxBodySizeException(Exception):
    def __init__(self, body_len: str):
        self.body_len = body_len


class MaxBodySizeValidator:
    def __init__(self, max_size: int):
        self.body_len = 0
        self.max_size = max_size

    def __call__(self, chunk: bytes):
        self.body_len += len(chunk)
        if self.body_len > self.max_size:
            raise MaxBodySizeException(body_len=self.body_len)

def extract_and_prepare_job(tar_path: str, dataset_hash: str, train_args: dict):
    """Extract a training tar archive and populate train_args with paths.

    Used by both the legacy single-POST path and the chunked upload path.
    Returns (final_dataset_filepath, train_args) with job_directory and
    training_data_path injected — matching the shape launch_training_job expects.
    """
    config = get_config()

    train_args["dataset_hash"] = dataset_hash

    job_directory = get_job_directory(train_args)
    train_args["job_directory"] = job_directory
    os.makedirs(job_directory, exist_ok=True)

    final_dataset_filepath = os.path.join(job_directory, "dataset.jsonlines")
    train_args["training_data_path"] = final_dataset_filepath

    # Validates every member (no absolute paths, "..", links or special
    # files) before writing anything. Raises UnsafeArchiveError otherwise.
    safe_extractall(tar_path, job_directory)

    ml_directory = os.path.join(job_directory, "ml")
    if not os.path.exists(ml_directory):
        logger.info(f"Copying ml directory to {ml_directory}")
        shutil.copytree(
            os.path.join(config["training_job_directory"], "..", "ml"),
            ml_directory,
        )

    return final_dataset_filepath, train_args


def get_job_directory(train_args: Dict):
    contents = json.dumps(train_args)
    hash_id = hashlib.sha256(contents.encode()).hexdigest()

    config = get_config()

    job_directory = os.path.join(config["training_job_directory"], hash_id)

    return job_directory

def get_file_size(filepath: str):
    try:
        return os.path.getsize(filepath)
    except FileNotFoundError:
        return 0

