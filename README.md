<div align="center">
  
# 🚗 Vehicle Classification using Computer Vision & ML
  
**Phân loại hình ảnh phương tiện giao thông sử dụng Handcrafted Features và Machine Learning cổ điển**

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-orange.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-latest-green.svg)
![License](https://img.shields.io/badge/license-MIT-lightgrey.svg)
  
</div>

---

## 📖 Giới thiệu (Introduction)

Dự án này thực hiện **phân loại hình ảnh các loại phương tiện giao thông** thông qua sự kết hợp mạnh mẽ giữa các kỹ thuật xử lý ảnh thủ công (handcrafted features) của **Computer Vision** và các mô hình **Machine Learning** cổ điển.

Thay vì sử dụng các mạng học sâu (Deep Learning/CNN) nặng nề, cách tiếp cận này tập trung vào việc tự động trích xuất các đặc trưng bề mặt như màu sắc, hình học, kết cấu (texture) và góc cạnh (edges), sau đó đưa vào các bộ phân loại Machine Learning truyền thống.

---

## 📊 Tập dữ liệu (Dataset)

Dữ liệu được chia thành **8 phân lớp** các phương tiện giao thông phổ biến. Dưới đây là danh sách các nhãn:

| 🚲 Nhãn (Label) | 📝 Mô tả | | 🚁 Nhãn (Label) | 📝 Mô tả |
|:---:|:---|---|:---:|:---|
| **`bicycle`** | Xe đạp | | **`bus`** | Xe buýt |
| **`motorcycle`** | Xe máy | | **`helicopter`**| Trực thăng |
| **`boat`** | Thuyền/Tàu thủy| | **`train`** | Tàu hỏa |
| **`car`** | Ô tô | | **`truck`** | Xe tải |

> **⚠️ Lưu ý:** Cấu trúc thư mục dữ liệu yêu cầu các ảnh được đặt trong các thư mục con tương ứng với tên từng class.

---

## ⚙️ Quy trình xử lý (Pipeline)

Quy trình giải quyết bài toán được chia làm 3 bước cốt lõi:

### 1️⃣ Tiền xử lý ảnh (Image Preprocessing)
- 📐 **Chuẩn hóa kích thước:** Đưa toàn bộ ảnh về chuẩn `128x128` pixels.
- 🖼️ **Hỗ trợ định dạng cao cấp:** Xử lý tốt các ảnh `AVIF`/`HEIF` (thông qua `pillow_heif`) và ảnh PNG chứa kênh alpha (transparency).
- 🎯 **Phân đoạn đối tượng (Segmentation):** Áp dụng không gian màu HSV và phương pháp **Otsu Thresholding** để tạo Mask, qua đó tách đối tượng chính (phương tiện) ra khỏi nền. Lọc và chỉ giữ lại đối tượng lớn nhất.

### 2️⃣ Trích xuất đặc trưng (Feature Extraction)
Từ ảnh đã xử lý, một vector siêu đặc trưng gồm **1830 chiều** sẽ được trích xuất:
- 🎨 **Màu sắc (Color):** Giá trị Mean, Std của RGB & HSV Histogram.
- 📐 **Không gian & Hình học (Shape & Geometry):** Diện tích, chu vi, tỷ lệ khung hình (aspect ratio), độ kéo dài, bounding box...
- 🔪 **Góc cạnh (Edge):** Mật độ cạnh tính toán qua **Canny Edge Detection**.
- 🧶 **Kết cấu (Texture):** Ma trận đồng mức xám **GLCM** (Độ tương phản, Năng lượng, Đồng nhất) & **LBP** (Local Binary Pattern).
- 🦓 **Hình dáng cục bộ (HOG):** Trích xuất **Histogram of Oriented Gradients** để nhận dạng hình dáng đặc thù.

### 3️⃣ Mô hình học máy (Machine Learning)
Áp dụng kho vũ khí mạnh mẽ từ thư viện `scikit-learn`:
- **Giảm chiều dữ liệu:** `StandardScaler` + `PCA` (Principal Component Analysis).
- **Thuật toán phân loại:** 
  - 🥇 `SVC` (Support Vector Classifier)
  - 🥈 `GaussianNB` (Naive Bayes)
  - 🥉 `MLPClassifier` (Mạng Neural Network truyền thống)
- **Tối ưu hóa (Ensemble):** Kết hợp các mô hình trên với `VotingClassifier` và `CalibratedClassifierCV` để tối đa hóa khả năng dự đoán chính xác.

---

## 🚀 Hướng dẫn Cài đặt & Chạy mô hình

### Yêu cầu thư viện (Dependencies)
Mở Terminal / Command Prompt và chạy lệnh sau để cài đặt toàn bộ môi trường:

```bash
pip install numpy pandas matplotlib seaborn opencv-python scikit-image scikit-learn pillow pillow-heif tqdm joblib
```

### Cách sử dụng (Usage)

1. **Chuẩn bị dự án:** Clone hoặc tải mã nguồn về máy tính cá nhân.
2. **Cấu hình dữ liệu:** Giải nén tập dữ liệu ảnh và thiết lập đường dẫn chính xác cho biến `DATASET_DIR` bên trong file `G2.ipynb`.
3. **Mở Notebook:** Mở file `G2.ipynb` bằng **Jupyter Notebook** hoặc **Visual Studio Code**.
4. **Huấn luyện (Training):** Chạy tuần tự (Run All) các khối lệnh (Cells) để tiến hành:
   - Đọc ảnh & trích xuất vector đặc trưng.
   - Chia tập huấn luyện / kiểm thử (Train/Test split).
   - Bắt đầu đào tạo (Train) mô hình.
   - In ra kết quả đánh giá: *Accuracy, Classification Report, Confusion Matrix*.
5. **Lưu trữ:** Lưu lại mô hình để tái sử dụng bằng thư viện `joblib`.

---

<div align="center">
  <i>Được thiết kế và tối ưu cho bài toán Phân loại phương tiện qua góc nhìn Machine Learning truyền thống 🧠</i>
</div>
