"""Profile pictures share the existing persistent image store."""
import hashlib
from io import BytesIO
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Path, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps

from demo import require_writable_journal
from storage import get_image, save_image

router = APIRouter()
PuppyID = Annotated[str, Path(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
MAX_UPLOAD = 5 * 1024 * 1024


def avatar_filename(puppy_id: str) -> str:
    digest = hashlib.sha256(puppy_id.encode()).hexdigest()
    return f"avatar-{digest}.webp"


@router.get("/puppies/{puppy_id}/avatar")
def get_avatar(puppy_id: PuppyID):
    try:
        image, media_type = get_image(avatar_filename(puppy_id))
    except FileNotFoundError as exc:
        raise HTTPException(404, "No custom avatar") from exc
    return Response(image, media_type=media_type, headers={"Cache-Control": "no-store"})


@router.put("/puppies/{puppy_id}/avatar", status_code=204)
def replace_avatar(puppy_id: PuppyID, file: Annotated[UploadFile, File()]):
    require_writable_journal(puppy_id)
    raw = file.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "Choose a photo smaller than 5 MiB.")
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as source:
            if source.width * source.height > 25_000_000:
                raise HTTPException(422, "Choose a photo under 25 megapixels.")
            portrait = ImageOps.fit(ImageOps.exif_transpose(source), (256, 256),
                                    method=Image.Resampling.LANCZOS).convert("RGB")
            portrait.info.clear()
            output = BytesIO()
            portrait.save(output, format="WEBP", quality=85)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Choose a readable JPG, PNG or WebP photo.") from exc
    save_image(avatar_filename(puppy_id), output.getvalue())
    return Response(status_code=204)
