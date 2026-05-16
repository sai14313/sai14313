import cv2
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from ultralytics import YOLO
import uvicorn


app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Load the YOLOv8 nano model (fastest, downloads automatically on first run)
model = YOLO('yolov8n.pt')

def generate_frames():
    # Initialize webcam (0 is usually the default laptop webcam)
    # Note: For IP CCTV cameras, replace 0 with the RTSP URL (e.g. 'rtsp://admin:pass@192.168.1.100:554/stream')
    cap = cv2.VideoCapture(0)
    
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
            
            # Run YOLOv8 inference on the frame
            # classes=0 filters the AI to ONLY detect 'person'
            results = model(frame, classes=0, conf=0.5, verbose=False)
            
            # Draw bounding boxes on the frame
            annotated_frame = results[0].plot()

            # Encode the frame as JPEG
            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            frame_bytes = buffer.tobytes()

            # Yield the frame in byte format for HTTP streaming
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        cap.release()

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.get("/video_feed")
def video_feed():
    # Stream the generator to the frontend
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
