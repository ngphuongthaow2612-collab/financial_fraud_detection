import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================
# 1. ĐỌC DỮ LIỆU
# =========================================
# Lấy đường dẫn thư mục hiện tại của file main.py
current_dir = os.path.dirname(os.path.abspath(__file__))

# Cấu hình đường dẫn tới file csv trong thư mục data
file_path = os.path.join(current_dir, "data", "financial_anomaly_data.csv")

# Kiểm tra xem file dữ liệu có tồn tại hay không trước khi đọc
if not os.path.exists(file_path):
    print(f"Lỗi: Không tìm thấy file dữ liệu tại đường dẫn: {file_path}")
    print("Vui lòng kiểm tra lại thư mục 'data' và tên file cấu hình.")
    exit()

# Tiến hành đọc file dữ liệu
df = pd.read_csv(file_path)

# =========================================
# 2. PHÂN TÍCH DỮ LIỆU (EDA) & TIỀN XỬ LÝ
# =========================================
print("===== 1. KIỂM TRA THÔNG TIN DỮ LIỆU GỐC =====")
print(df.info())

print("\n===== KIỂM TRA GIÁ TRỊ THIẾU (NULL) =====")
print(df.isnull().sum())

# 2.1 Mã hóa dữ liệu dạng Text (Chuyển chữ thành số bằng LabelEncoder)
text_columns = ["Merchant", "TransactionType", "Location"]
for col in text_columns:
    if col in df.columns:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col])

# 2.2 Xử lý định dạng thời gian và trích xuất đặc trưng Giờ (Hour)
if "Timestamp" in df.columns:
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="%d-%m-%Y %H:%M")
    df["Hour"] = df["Timestamp"].dt.hour

# =========================================
# 3. CHỌN FEATURE VÀ CHUẨN HÓA ĐỒNG ĐỀU (FEATURE SCALING)
# =========================================
# Danh sách các đặc trưng đưa vào huấn luyện mô hình AI
feature_cols = ["Amount", "Merchant", "TransactionType", "Location", "Hour"]
X = df[feature_cols].copy()

# Chuẩn hóa Z-score (StandardScaler) giúp đưa các cột về cùng thang đo (trung bình = 0, độ lệch chuẩn = 1)
# Bước này giúp thuật toán cây phân tách dữ liệu chính xác hơn, không bị lệch bởi cột Amount quá lớn
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================================
# 4. XÂY DỰNG VÀ HUẤN LUYỆN MÔ HÌNH ISOLATION FOREST
# =========================================
# Giả định tỷ lệ giao dịch bất thường trong hệ thống là 2%
contamination_rate = 0.02

# Khởi tạo mô hình
model = IsolationForest(
    contamination=contamination_rate,
    random_state=42,
    n_estimators=100
)

# Tiến hành dự đoán: 
#  1: Giao dịch bình thường (Inliers)
# -1: Giao dịch bất thường (Outliers)
df["Anomaly"] = model.fit_predict(X_scaled)

# Lấy thêm điểm quyết định (Decision Score) phục vụ mục đích đánh giá đồ thị
# Điểm số càng âm/thấp chứng tỏ điểm dữ liệu đó càng dễ bị cô lập (bất thường)
df["Anomaly_Score"] = model.decision_function(X_scaled) 

# Phân tách tập dữ liệu thành 2 nhóm riêng biệt để phân tích mô tả
anomalies = df[df["Anomaly"] == -1]
normal = df[df["Anomaly"] == 1]

# =========================================
# 5. ĐÁNH GIÁ KẾT QUẢ & THỐNG KÊ CHI TIẾT
# =========================================
total_transactions = len(df)
anomaly_count = len(anomalies)
anomaly_percent = (anomaly_count / total_transactions) * 100

print("\n===== 2. KẾT QUẢ PHÁT HIỆN BẤT THƯỜNG =====")
print(f"Tổng số giao dịch phân tích: {total_transactions}")
print(f"Số giao dịch bất thường phát hiện: {anomaly_count}")
print(f"Tỷ lệ bất thường thực tế từ mô hình: {anomaly_percent:.2f}%")

# Thống kê mô tả số tiền (Amount) để so sánh hành vi giữa 2 nhóm thường và bất thường
print("\n===== THỐNG KÊ GIÁ TRỊ GIAO DỊCH BÌNH THƯỜNG =====")
print(normal["Amount"].describe())

print("\n===== THỐNG KÊ GIÁ TRỊ GIAO DỊCH BẤT THƯỜNG =====")
print(anomalies["Amount"].describe())

# =========================================
# 6. TRỰC QUAN HÓA ĐỒ THỊ VỚI MATPLOTLIB & SEABORN
# =========================================
plt.figure(figsize=(14, 6))

# Đồ thị 1: Biểu đồ Scatter phân định ranh giới các điểm giao dịch
plt.subplot(1, 2, 1)
plt.scatter(normal.index, normal["Amount"], color="royalblue", s=15, alpha=0.6, label="Bình thường")
plt.scatter(anomalies.index, anomalies["Amount"], color="crimson", s=30, alpha=0.9, marker="X", label="Bất thường")
plt.title("Biểu đồ Phân Định Giao Dịch Bất Thường")
plt.xlabel("Chỉ số giao dịch (Index)")
plt.ylabel("Số tiền (Amount)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)

# Đồ thị 2: Biểu đồ Histogram phân phối điểm Anomaly Score để đánh giá độ tin cậy
plt.subplot(1, 2, 2)
sns.histplot(data=df, x="Anomaly_Score", hue="Anomaly", kde=True, palette={1: "royalblue", -1: "crimson"}, bins=30)
plt.title("Phân Phối Điểm Quyết Định (Decision Score)")
plt.xlabel("Điểm số (Càng thấp càng dễ là bất thường)")
plt.ylabel("Số lượng")

# Tối ưu khoảng cách giữa các đồ thị con và lưu file ảnh chất lượng cao
plt.tight_layout()
plt.savefig("bieu_do_fraud.png", dpi=300)
print("\n-> Đã tạo và lưu biểu đồ nâng cấp thành công vào file 'bieu_do_fraud.png'")
plt.show()

# =========================================
# 7. XUẤT BÁO CÁO KẾT QUẢ ĐÁNH GIÁ RA FILE TEXT
# =========================================
output_path = os.path.join(current_dir, "data", "bao_cao_ket_qua.txt")

with open(output_path, "w", encoding="utf-8") as f:
    f.write("==================================================\n")
    f.write("    BÁO CÁO PHÁT HIỆN GIAO DỊCH BẤT THƯỜNG KHĐL\n")
    f.write("==================================================\n\n")
    
    f.write("1. THÔNG SỐ CƠ BẢN CỦA MÔ HÌNH:\n")
    f.write(f" - Tổng số lượng giao dịch: {total_transactions}\n")
    f.write(f" - Số lượng bất thường tìm thấy: {anomaly_count}\n")
    f.write(f" - Tỷ lệ nhiễm bẩn định cấu hình (contamination): {contamination_rate * 100}%\n")
    f.write(f" - Tỷ lệ bất thường mô hình thực tế tìm được: {anomaly_percent:.2f}%\n\n")
    
    f.write("2. ĐÁNH GIÁ SỰ KHÁC BIỆT HÀNH VI (GIÁ TRỊ TRUNG BÌNH):\n")
    f.write(f" - Mức chi tiêu trung bình giao dịch BÌNH THƯỜNG: {normal['Amount'].mean():.2f}\n")
    f.write(f" - Mức chi tiêu trung bình giao dịch BẤT THƯỜNG: {anomalies['Amount'].mean():.2f}\n")
    
    # Nhận xét tự động dựa trên kết quả tính toán thực tế
    if anomalies['Amount'].mean() > normal['Amount'].mean():
        f.write(" -> Nhận xét: Các giao dịch bất thường có xu hướng giá trị cao vượt trội so với mức bình thường.\n\n")
    else:
        f.write(" -> Nhận xét: Các giao dịch bất thường có xu hướng phân bố dị biệt về mặt thời gian hoặc địa điểm.\n\n")
    
    f.write("3. DANH SÁCH 10 GIAO DỊCH BẤT THƯỜNG ĐẦU TIÊN ĐỂ KIỂM TRA:\n")
    display_cols = ["TransactionID", "Amount", "Location", "TransactionType", "Hour", "Anomaly_Score"]
    # Chỉ bốc các cột thực sự tồn tại trong DataFrame để tránh lỗi hiển thị
    existing_cols = [c for c in display_cols if c in anomalies.columns]
    f.write(anomalies[existing_cols].head(10).to_string(index=False))
    
print(f"-> Đã xuất báo cáo phân tích khoa học thành công vào '{output_path}'")