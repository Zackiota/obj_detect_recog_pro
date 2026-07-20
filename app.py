import streamlit as st
from PIL import Image
import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
import os
import glob
from datetime import datetime

st.set_page_config(page_title="OCR Demo", layout="wide")
st.title("🔤 DỰ ÁN NHẬN DIỆN CHỮ BẰNG ẢNH VỚI YOLO+EASYOCR - Scene Text Recognition")
st.write("**YOLO Detection + EasyOCR Recognition** - ICDAR 2003")

# Load models
@st.cache_resource
def load_models():
    yolo = YOLO('best_yolo_text.pt')
    reader = easyocr.Reader(['en'], gpu=False)
    return yolo, reader

yolo_model, reader = load_models()

# Clear button
if st.button("🔄 Clear & Chọn ảnh mới"):
    if 'selected_sample' in st.session_state:
        del st.session_state.selected_sample
    st.rerun()

# ====================== GALLERY DEMO (Dropdown) ======================
st.subheader("📸 Chọn ảnh mẫu")
sample_dir = "data/samples_img"
sample_images = []
if os.path.exists(sample_dir):
    sample_images = glob.glob(f"{sample_dir}/*.jpg") + glob.glob(f"{sample_dir}/*.png")
    sample_names = [os.path.basename(p) for p in sample_images]
    
    selected_sample = st.selectbox("Chọn ảnh demo", ["-- Chọn ảnh --"] + sample_names)
    if selected_sample != "-- Chọn ảnh --":
        st.session_state.selected_sample = os.path.join(sample_dir, selected_sample)
else:
    st.info("Tạo thư mục `data/samples_img/` và thêm ảnh demo.")

# ====================== UPLOAD ======================
uploaded_file = st.file_uploader("Upload ảnh từ máy tính", type=["jpg", "png", "jpeg"])

if 'selected_sample' in st.session_state:
    uploaded_file = st.session_state.selected_sample

if uploaded_file is not None:
    if isinstance(uploaded_file, str):
        image = Image.open(uploaded_file).convert('RGB')
    else:
        image = Image.open(uploaded_file).convert('RGB')
    
    st.image(image, caption="Ảnh gốc", use_container_width=True)
    
    temp_path = "temp.jpg"
    image.save(temp_path)
    
    # Tạo thư mục crop
    crop_dir = "data/cropped_img"
    os.makedirs(crop_dir, exist_ok=True)
    
    with st.spinner("Đang xử lý OCR..."):
        try:
            results = yolo_model.predict(temp_path, conf=0.25, verbose=False)
            
            all_texts = []
            all_conf = []
            
            # Vẽ bounding box
            img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            for r in results:
                for box, conf in zip(r.boxes.xyxy, r.boxes.conf):
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    all_conf.append(float(conf))
            
            st.image(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB), caption="Ảnh với Bounding Box (YOLO)", use_container_width=True)
            
            # EasyOCR + Save crop
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            for i, r in enumerate(results):
                boxes = r.boxes.xyxy.cpu().numpy()
                for j, box in enumerate(boxes):
                    x1, y1, x2, y2 = map(int, box)
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(image.width, x2)
                    y2 = min(image.height, y2)
                    
                    if x2 > x1 and y2 > y1:
                        crop = image.crop((x1, y1, x2, y2))
                        crop_path = os.path.join(crop_dir, f"crop_{timestamp}_{i}_{j}.jpg")
                        crop.save(crop_path)
                        
                        result = reader.readtext(crop_path)
                        for detection in result:
                            text = detection[1].strip()
                            if text:
                                all_texts.append(text)
                                st.success(f"**Nhận diện:** {text}")
            
            if all_texts:
                avg_conf = np.mean(all_conf) if all_conf else 0
                st.progress(avg_conf)
                st.write(f"**Độ chính xác trung bình:** {avg_conf*100:.1f}%")
                st.download_button("📥 Tải kết quả TXT", "\n".join(all_texts), "ocr_result.txt")
            else:
                st.warning("Không nhận diện được chữ nào.")
                
        except Exception as e:
            st.error(f"Lỗi xử lý: {str(e)}")