import os
import warnings

# Tắt các cảnh báo không cần thiết của TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' 
warnings.filterwarnings('ignore', category=UserWarning)


# === CÁC IMPORT CŨ CỦA BẠN BẮT ĐẦU TỪ ĐÂY ===
import uvicorn
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse  # Thư viện để trả về file HTML
from tensorflow.keras.models import load_model
from PIL import Image
import io

# import os # Đã được import ở trên

# --- 1. KHỞI TẠO ỨNG DỤNG ---

app = FastAPI(title="Acne Classification API (Tiếng Việt)")

# Cấu hình CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. TẢI MÔ HÌNH (Đã cập nhật đường dẫn) ---
MODEL_PATH = os.path.join("model", "my_acne_classifier_v2.keras")

try:
    model = load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# --- 3. ĐỊNH NGHĨA CÁC LỚP (CLASSES) ---

# Tên lớp gốc (Tiếng Anh) - Phải khớp với thứ tự khi train
CLASS_NAMES = ['Blackheads', 'Cysts', 'Papules', 'Pustules', 'Whiteheads']

# TẠO BẢN ĐỒ DỊCH SANG TIẾNG VIỆT
VIETNAMESE_MAP = {
    'Blackheads': 'Mụn đầu đen',
    'Cysts': 'Mụn bọc (hoặc Mụn nang)',
    'Papules': 'Mụn sẩn (Không mủ)',
    'Pustules': 'Mụn mủ',
    'Whiteheads': 'Mụn đầu trắng'
}


# --- 4. HÀM TIỀN XỬ LÝ ẢNH (Giữ nguyên) ---

def preprocess_image(image: Image.Image):
    image = image.resize((224, 224))
    image_array = np.array(image)
    if image_array.shape[2] == 4:
        image_array = image_array[:, :, :3]
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

# --- 5. ĐỊNH NGHĨA API ENDPOINTS ---

@app.get("/")
async def get_html():
    """
    Phục vụ file index.html từ thư mục 'template'.
    """
    html_path = os.path.join("template", "index.html")
    if not os.path.exists(html_path):
        return {"error": "index.html not found"}
    return FileResponse(html_path)

# Endpoint dự đoán (ĐÃ CẬP NHẬT TRẢ VỀ TIẾNG VIỆT)
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not model:
        return {"error": "Model is not loaded."}

    contents = await file.read()
    
    try:
        image = Image.open(io.BytesIO(contents))
    except Exception as e:
        return {"error": f"Invalid image file: {e}"}

    processed_image = preprocess_image(image)
    predictions = model.predict(processed_image)
    
    score = np.max(predictions)
    predicted_class_index = np.argmax(predictions)
    
    # Lấy tên Tiếng Anh
    predicted_class_name_en = CLASS_NAMES[predicted_class_index]
    
    # Dịch sang Tiếng Việt
    predicted_class_name_vi = VIETNAMESE_MAP.get(predicted_class_name_en, predicted_class_name_en)
    
    return {
        # Trả về tên Tiếng Việt
        "predicted_class": predicted_class_name_vi, 
        "confidence": float(score)
    }

# --- 6. CHẠY SERVER ---
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)