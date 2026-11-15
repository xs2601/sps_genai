from fastapi import FastAPI, UploadFile, File, Response
from pydantic import BaseModel
from PIL import Image
from io import BytesIO

from app.bigram_model import BigramModel
from app.embedding_model import calculate_embedding
from app.image_classifier import classify_image
from app.gan_generator import generate_gan_image
from app.energy_generator import generate_energy_image
from app.diffusion_generator import generate_diffusion_image

app = FastAPI()


# Sample corpus for the bigram model
corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. "
    "It tells the story of Edmond Dantes, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective"
]


bigram_model = BigramModel(corpus)


class TextGenerationRequest(BaseModel):
    start_word: str
    length: int


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(
        request.start_word,
        request.length
    )

    return {
        "generated_text": generated_text
    }


@app.get("/embedding")
def get_embedding(word: str):
    embedding = calculate_embedding(word)

    return {
        "word": word,
        "embedding": embedding
    }


@app.post("/classify-image")
async def classify_uploaded_image(
    file: UploadFile = File(...)
):
    image_bytes = await file.read()

    image = Image.open(
        BytesIO(image_bytes)
    )

    predicted_class = classify_image(image)

    return {
        "filename": file.filename,
        "predicted_class": predicted_class
    }


@app.get("/generate-image")
def generate_image():
    image_bytes = generate_gan_image()

    return Response(
        content=image_bytes,
        media_type="image/png"
    )


@app.get("/generate-energy-image")
def generate_energy():
    image_bytes = generate_energy_image()

    return Response(
        content=image_bytes,
        media_type="image/png"
    )


@app.get("/generate-diffusion-image")
def generate_diffusion():
    image_bytes = generate_diffusion_image()

    return Response(
        content=image_bytes,
        media_type="image/png"
    )
