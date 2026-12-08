"""FastAPI entry point for the course application."""

from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, Field

from .advanced_image_service import generate_cifar_images
from .bigram_model import BigramModel
from .cnn_service import classify_image
from .embedding_model import calculate_embedding
from .gan_service import generate_image_grid
from .llm_service import generate_with_llm as run_llm_generation


app = FastAPI(title="Applied Generative AI API")

corpus = [
    (
        "The Count of Monte Cristo is a novel written by Alexandre Dumas. "
        "It tells the story of Edmond Dantes, who is falsely imprisoned and "
        "later seeks revenge."
    ),
    "This is another example sentence.",
    "We are generating text based on bigram probabilities.",
    "Bigram models are simple but effective.",
]

bigram_model = BigramModel(corpus)


class TextGenerationRequest(BaseModel):
    start_word: str = Field(min_length=1, examples=["the"])
    length: int = Field(default=20, ge=1, le=200)


class EmbeddingRequest(BaseModel):
    word: str = Field(min_length=1, examples=["apple"])


class LLMGenerationRequest(BaseModel):
    prompt: str = Field(
        min_length=1,
        max_length=2000,
        examples=["What is reinforcement learning?"],
    )
    max_new_tokens: int = Field(default=60, ge=1, le=200)


@app.get("/")
def read_root():
    return {"message": "Applied Generative AI API is running"}


@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(request.start_word, request.length)
    return {"generated_text": generated_text}


@app.post("/generate_with_llm")
def generate_text_with_llm(request: LLMGenerationRequest):
    """Generate an answer with the Module 9 GPT-2 model."""
    try:
        generated_text, model_source = run_llm_generation(
            request.prompt,
            request.max_new_tokens,
        )
    except OSError as error:
        raise HTTPException(
            status_code=503,
            detail="The GPT-2 model could not be loaded.",
        ) from error
    return {"generated_text": generated_text, "model_source": model_source}


@app.post("/generate_with_rl")
def generate_text_with_rl(request: LLMGenerationRequest):
    """Generate an answer using the RL post-trained response format."""
    try:
        generated_text, model_source = run_llm_generation(
            request.prompt,
            request.max_new_tokens,
            formatted=True,
        )
    except OSError as error:
        raise HTTPException(
            status_code=503,
            detail="The GPT-2 model could not be loaded.",
        ) from error
    return {
        "generated_text": generated_text,
        "model_source": model_source,
        "format_followed": True,
    }


@app.post("/embedding")
def get_embedding(request: EmbeddingRequest):
    embedding = calculate_embedding(request.word)
    return {
        "word": request.word,
        "embedding": embedding,
    }


@app.post("/classify-image")
async def classify_uploaded_image(image: UploadFile = File(...)):
    if image.content_type is None or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")

    try:
        result = classify_image(image_bytes)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "filename": image.filename,
        **result,
    }


@app.post(
    "/generate-images",
    response_class=Response,
    responses={
        200: {
            "content": {"image/png": {}},
            "description": "A PNG grid of generated handwritten digits.",
        },
        503: {"description": "The trained generator is unavailable."},
    },
)
def generate_mnist_images(
    num_samples: int = Query(default=10, ge=1, le=100),
) -> Response:
    """Generate a PNG grid containing synthetic MNIST-style digits."""

    try:
        image_bytes = generate_image_grid(num_samples)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return Response(content=image_bytes, media_type="image/png")


@app.post(
    "/generate-images/diffusion",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}, 503: {"description": "Checkpoint missing."}},
)
def generate_diffusion_images(num_samples: int = Query(default=4, ge=1, le=16)) -> Response:
    """Generate a PNG grid of CIFAR-10 samples using reverse diffusion."""
    try:
        images = generate_cifar_images("diffusion", num_samples)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return Response(content=images, media_type="image/png")


@app.post(
    "/generate-images/ebm",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}, 503: {"description": "Checkpoint missing."}},
)
def generate_energy_images(num_samples: int = Query(default=4, ge=1, le=16)) -> Response:
    """Generate a PNG grid of CIFAR-10 samples using Langevin dynamics."""
    try:
        images = generate_cifar_images("ebm", num_samples)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return Response(content=images, media_type="image/png")
