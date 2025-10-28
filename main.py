import json
import logging
import os
from typing import Any

import json_repair
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
from PIL import Image

from timing import timing_logger
from utils import ERROR_MESSAGE, plot_bounding_boxes

os.environ["TOKENIZERS_PARALLELISM"] = "false"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@timing_logger("model loading")
def load_model(model_path: str) -> tuple[Any, Any, Any]:
    """Load the MLX-VLM model, processor, and config."""
    model, processor = load(model_path)
    config = load_config(model_path)
    return model, processor, config


@timing_logger("response generation")
def generate_response(
    model: Any,
    processor: Any,
    config: Any,
    images: list[Image.Image],
    prompt: str,
    max_tokens: int = 1000,
    temperature: float = 0.7,
) -> str:
    """Generate model response for the given images and prompt."""
    formatted_prompt = apply_chat_template(
        processor, config, prompt, num_images=len(images)
    )

    result = generate(
        model,
        processor,
        formatted_prompt,
        images,
        max_tokens=max_tokens,
        temperature=temperature,
        verbose=False,
    )
    return str(result.text)


def main(images: list[Image.Image], prompt: str) -> str:
    # Load the model
    model_path = "./checkpoints"
    model, processor, config = load_model(model_path)

    # Generate response
    response_text = generate_response(
        model, processor, config, images, prompt, max_tokens=1000, temperature=0.7
    )

    bounding_boxes = json_repair.loads(response_text)
    if not bounding_boxes or not isinstance(bounding_boxes, list):
        return ERROR_MESSAGE

    # Visualize
    for image in images:
        plot_bounding_boxes(image, bounding_boxes)
    return json.dumps(bounding_boxes, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    result = main(
        images=[Image.open("./assets/image1.jpg")],
        prompt="Review whether there is a doctor in the image. Report bbox coordinates in JSON format.",
    )
    logger.info(f"Parsed Result: {result}")
