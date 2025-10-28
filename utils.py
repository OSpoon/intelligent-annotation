import logging
from typing import TypedDict

from PIL import Image, ImageDraw

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BoundingBox(TypedDict):
    """
    TypedDict representing a bounding box with coordinates and optional label.

    Attributes:
        bbox_2d: List of 4 integers [x1, y1, x2, y2] in normalized coordinates (0-1000).
                 (x1, y1) is the top-left corner, (x2, y2) is the bottom-right corner.
        label: Optional string label describing the object in the bounding box.
    """

    bbox_2d: list[int]
    label: str | None


ERROR_MESSAGE = "No valid bounding boxes found in output."


def plot_bounding_boxes(
    im: Image.Image,
    bounding_boxes: list[BoundingBox],
    box_color: str = "red",
    isSave: bool = True,
    isDisplay: bool = True,
) -> None:
    """
    Draw bounding boxes on an image with labels and display or save the result.

    This function takes normalized coordinates (0-1000 range) and converts them to
    absolute pixel coordinates based on the image dimensions. It draws rectangles
    around detected objects and annotates them with labels.

    Args:
        im: PIL Image object to annotate.
        bounding_boxes: List of BoundingBox dicts, each containing:
            - bbox_2d: [x1, y1, x2, y2] in normalized coordinates (0-1000)
            - label: Optional string label for the object
        box_color: Color for the bounding box outline and label text.
                   Default is "red". Supports PIL color names or hex codes.
        isSave: Whether to save the annotated image to "output_with_bboxes.jpg".
                Default is True.
        isDisplay: Whether to display the annotated image in a window.
                   Default is True.

    Returns:
        None. Modifies the input image in-place.

    Example:
        >>> from PIL import Image
        >>> img = Image.open("photo.jpg")
        >>> boxes = [{"bbox_2d": [100, 200, 300, 400], "label": "person"}]
        >>> plot_bounding_boxes(img, boxes, box_color="green")

    Note:
        - Coordinates are automatically swapped if x1 > x2 or y1 > y2
        - Labels are drawn at the top-left corner of each box with a small offset
        - The input image is modified in-place; create a copy if you need the original
    """

    # Load the image
    img = im
    width, height = img.size
    # Create a drawing object
    draw = ImageDraw.Draw(img)

    # Iterate over the bounding boxes
    for bounding_box in bounding_boxes:
        # Convert normalized coordinates to absolute coordinates
        abs_y1 = int(bounding_box["bbox_2d"][1] / 1000 * height)
        abs_x1 = int(bounding_box["bbox_2d"][0] / 1000 * width)
        abs_y2 = int(bounding_box["bbox_2d"][3] / 1000 * height)
        abs_x2 = int(bounding_box["bbox_2d"][2] / 1000 * width)

        if abs_x1 > abs_x2:
            abs_x1, abs_x2 = abs_x2, abs_x1

        if abs_y1 > abs_y2:
            abs_y1, abs_y2 = abs_y2, abs_y1

        # Draw the bounding box
        draw.rectangle(((abs_x1, abs_y1), (abs_x2, abs_y2)), outline=box_color, width=3)

        # Draw the text
        if "label" in bounding_box:
            label_text = (
                bounding_box["label"] if bounding_box["label"] is not None else ""
            )
            draw.text((abs_x1 + 8, abs_y1 + 6), label_text, fill=box_color)
    # Save the image
    if isSave:
        img.save("output_with_bboxes.jpg")
    # Display the image
    if isDisplay:
        img.show()
