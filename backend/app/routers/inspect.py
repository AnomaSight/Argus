from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile
from starlette.concurrency import run_in_threadpool

from app.errors import ApiError
from app.schemas import InspectResponse
from app.services.inference import MAX_BYTES, decode, inspect_image
from app.services.model_registry import registry

router = APIRouter()


@router.post("/inspect", response_model=InspectResponse)
async def inspect(
    image: Annotated[UploadFile, File()], model_id: Annotated[str, Form()]
) -> InspectResponse:
    try:
        model = registry.get(model_id)
    except KeyError:
        raise ApiError(404, "model_not_found", f"No model with id '{model_id}'.") from None
    data = await image.read(MAX_BYTES + 1)  # never read more than the limit plus one byte
    img = decode(data, image.filename or "", image.content_type or "")
    try:
        return await run_in_threadpool(inspect_image, img, model)
    except (FileNotFoundError, ValueError) as e:  # bank missing or invalid on disk (C3)
        raise ApiError(503, "model_unavailable", f"Model '{model_id}' could not be loaded.") from e
