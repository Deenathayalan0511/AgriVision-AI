from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from collections import Counter
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator
import cv2
import os
import shutil

app = FastAPI()

UPLOAD_FOLDER = "uploads"
PREDICTIONS_FOLDER = "predictions"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PREDICTIONS_FOLDER, exist_ok=True)

# Mount static directories
app.mount("/uploads", StaticFiles(directory=UPLOAD_FOLDER), name="uploads")
app.mount("/static/predictions", StaticFiles(directory=PREDICTIONS_FOLDER), name="predictions")

templates = Jinja2Templates(directory="templates")


def boundingboxPredicted(results, model, image_path: str) -> str:
    image = cv2.imread(image_path)

    for r in results:
        annotator = Annotator(image)
        boxes = r.boxes
        for box in boxes:
            b = box.xyxy[0]  # (left, top, right, bottom)
            c = box.cls
            annotator.box_label(b, model.names[int(c)])

        img = annotator.result()
        output_image_path = os.path.join(PREDICTIONS_FOLDER, "predictions.jpg")
        cv2.imwrite(output_image_path, img)
        print(f"Predictions saved in {PREDICTIONS_FOLDER}")
        return output_image_path

    return ""


def run_object_detection(image_path: str):
    model_path = "best.pt"
    
    infer = YOLO(model_path)
    result = infer.predict(image_path)
    item_counts = Counter(infer.names[int(c)] for r in result for c in r.boxes.cls)
    object_list = list(item_counts.keys())

    fertilizer_info = {
        "Bacterial Leaf Blight": "For bacterial leaf blight, apply copper-based fungicides.",
        "Brown Spot": "For brown spot disease, apply nitrogen-rich fertilizers such as urea.",
        "Healthy": "No specific fertilizer recommendation for healthy plants.",
        "Leaf Blast": "For leaf blast disease, apply potassium-rich fertilizers.",
        "Leaf Blight": "For leaf blight disease, apply fungicides containing copper or chlorothalonil.",
        "Leaf Scald": "For leaf scald disease, apply nitrogen-rich fertilizers in moderation.",
        "Leaf Smut": "For leaf smut disease, apply phosphorus-rich fertilizers.",
        "Narrow Brown Spot": "For narrow brown spot disease, apply nitrogen-rich fertilizers such as urea.",
    }

    fertilizer_list = [fertilizer_info[obj] for obj in object_list]
    return object_list, result, infer, fertilizer_list


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/process_image", response_class=HTMLResponse)
async def process_image(request: Request, image: UploadFile = File(...)):
    # Validate file presence
    if not image or image.filename == "":
        return templates.TemplateResponse(
            "result.html", {"request": request, "error": "No selected file"}
        )

    # Validate file extension
    allowed_extensions = {"png", "jpg", "jpeg", "gif"}
    ext = image.filename.rsplit(".", 1)[-1].lower() if "." in image.filename else ""
    if ext not in allowed_extensions:
        return templates.TemplateResponse(
            "result.html", {"request": request, "error": "Invalid file type"}
        )

    # Save uploaded file
    image_path = os.path.join(UPLOAD_FOLDER, image.filename)
    with open(image_path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)

    print(f"Image saved at: {image_path}")

    # Run detection
    object_list, result, infer, fertilizer_list = run_object_detection(image_path)
    predicted_image_path = boundingboxPredicted(result, infer, image_path)

    return templates.TemplateResponse(
        "result.html",
        {
            "request": request,
            "image_filename": image.filename,
            "object_list": object_list,
            "predicted_image_path": predicted_image_path,
            "fertilizer_list": fertilizer_list,
        },
    )


# Run with: uvicorn main:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)