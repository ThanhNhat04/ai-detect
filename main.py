import os
import warnings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' 

warnings.filterwarnings('ignore', category=UserWarning)

import uvicorn
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from tensorflow.keras.models import load_model
from PIL import Image
import io

# --- 1. KHỞI TẠO ỨNG DỤNG ---
app = FastAPI(title="Acne Classification API (6 Classes)")

# Cấu hình CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- LOAD MÔ HÌNH ---
MODEL_FILENAME = "my_acne_classifier_v2.keras" 
MODEL_PATH = os.path.join("model", MODEL_FILENAME)

try:
    model = load_model(MODEL_PATH)
    print(f"Đã tải mô hình thành công từ: {MODEL_PATH}")
except Exception as e:
    print(f"Lỗi tải mô hình: {e}")
    print("Hãy kiểm tra lại xem file .keras đã ở trong thư mục 'model' chưa?")
    model = None

# --- Định nghĩa các class ---
CLASS_NAMES = ['Blackheads', 'Cyst', 'Normal', 'Papules', 'Pustules', 'Whiteheads']

# BẢN ĐỒ DỊCH SANG TIẾNG VIỆT
VIETNAMESE_MAP = {
    'Blackheads': 'Mụn đầu đen',
    'Cyst': 'Mụn bọc (Mụn nang)',
    'Normal': 'Da thường (Khỏe mạnh)',
    'Papules': 'Mụn sẩn (Viêm đỏ)',
    'Pustules': 'Mụn mủ',
    'Whiteheads': 'Mụn đầu trắng (Mụn cám)'
}

# --- 4. HÀM TIỀN XỬ LÝ ẢNH ---
def preprocess_image(image: Image.Image):
    image = image.resize((224, 224))
    image_array = np.array(image)
    if image_array.shape[2] == 4:
        image_array = image_array[:, :, :3]
    image_array = np.expand_dims(image_array, axis=0)
    return image_array



@app.get("/")
async def get_html():
    """
    Phục vụ file index.html từ thư mục 'template'.
    """
    html_path = os.path.join("template", "index.html")
    if not os.path.exists(html_path):
        return {"error": "File template/index.html không tồn tại!"}
    return FileResponse(html_path)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not model:
        return {"error": "Mô hình chưa được tải (Model not loaded)."}

    # Đọc ảnh từ client gửi lên
    contents = await file.read()
    
    try:
        image = Image.open(io.BytesIO(contents))
    except Exception as e:
        return {"error": f"File ảnh lỗi: {e}"}

    # Xử lý và dự đoán
    processed_image = preprocess_image(image)
    predictions = model.predict(processed_image)
    
    # Lấy kết quả cao nhất
    score = np.max(predictions)
    predicted_class_index = np.argmax(predictions)
    
    # Lấy tên tiếng Anh
    predicted_class_name_en = CLASS_NAMES[predicted_class_index]
    
    # Dịch sang tiếng Việt
    predicted_class_name_vi = VIETNAMESE_MAP.get(predicted_class_name_en, predicted_class_name_en)
    
    return {
        "predicted_class": predicted_class_name_vi, 
        "original_class": predicted_class_name_en,
        "confidence": float(score)
    }

# --- CHẠY SERVER ---
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8222)