import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

# =========================================
# 1. ĐỌC DỮ LIỆU
# =========================================

# Lấy đường dẫn thư mục hiện tại
current_dir = os.path.dirname(os.path.abspath(__file__))

# Nối đường dẫn tới file CSV trong thư mục data
file_path = os.path.join(
    current_dir,
    "data",
    "financial_anomaly_data.csv"
)

# Đọc dữ liệu
df = pd.read_csv(file_path)

# =========================================
# 2. HIỂN THỊ DỮ LIỆU
# =========================================

print("===== 5 DÒNG ĐẦU =====")
print(df.head())

print("\n===== THÔNG TIN DỮ LIỆU =====")
print(df.info())

print("\n===== THỐNG KÊ DỮ LIỆU =====")
print(df.describe())

# =========================================
# 3. CHUYỂN DỮ LIỆU TEXT THÀNH SỐ
# =========================================

# Các cột dạng text
text_columns = [
    "Merchant",
    "TransactionType",
    "Location"
]

# Tạo encoder
encoder = LabelEncoder()

# Chuyển từng cột text sang số
for col in text_columns:
    df[col] = encoder.fit_transform(df[col])

# =========================================
# 4. XỬ LÝ THỜI GIAN
# =========================================

# Chuyển Timestamp sang dạng datetime
df["Timestamp"] = pd.to_datetime(df["Timestamp"])

# Tạo cột Hour lấy giờ giao dịch
df["Hour"] = df["Timestamp"].dt.hour

# =========================================
# 5. CHỌN DỮ LIỆU ĐẦU VÀO
# =========================================

X = df[
    [
        "Amount",
        "Merchant",
        "TransactionType",
        "Location",
        "Hour"
    ]
]

# =========================================
# 6. TẠO MODEL ISOLATION FOREST
# =========================================

model = IsolationForest(
    contamination=0.02,
    random_state=42
)

# =========================================
# 7. HUẤN LUYỆN MODEL
# =========================================

df["Anomaly"] = model.fit_predict(X)

# =========================================
# 8. LẤY GIAO DỊCH BẤT THƯỜNG
# =========================================

anomalies = df[df["Anomaly"] == -1]

print("\n===== DANH SÁCH GIAO DỊCH BẤT THƯỜNG =====")
print(anomalies.head(10))

# =========================================
# 9. ĐẾM SỐ GIAO DỊCH BẤT THƯỜNG
# =========================================

print("\n===== THỐNG KÊ =====")

print("Tổng số giao dịch:",
      len(df))

print("Số giao dịch bất thường:",
      len(anomalies))

# =========================================
# 10. VẼ BIỂU ĐỒ
# =========================================

plt.figure(figsize=(12,6))

# Giao dịch bình thường
plt.scatter(
    df.index,
    df["Amount"],
    label="Normal"
)

# Giao dịch bất thường
plt.scatter(
    anomalies.index,
    anomalies["Amount"],
    label="Anomaly"
)

# Tiêu đề
plt.title("Financial Fraud Detection")

# Tên trục
plt.xlabel("Transaction")

plt.ylabel("Amount")

# Chú thích
plt.legend()

# Lưu biểu đồ
plt.savefig("bieu_do_fraud.png")

# Hiển thị biểu đồ
plt.show()

# =========================================
# 11. LƯU KẾT QUẢ RA FILE TXT
# =========================================

output_path = os.path.join(
    current_dir,
    "data",
    "bao_cao_ket_qua.txt"
)

with open(output_path, "w", encoding="utf-8") as f:

    f.write("===== BAO CAO PHAT HIEN GIAO DICH BAT THUONG =====\n\n")

    f.write(f"Tong so giao dich: {len(df)}\n")

    f.write(f"So giao dich bat thuong: {len(anomalies)}\n\n")

    f.write("===== 10 GIAO DICH BAT THUONG DAU TIEN =====\n\n")

    f.write(anomalies.head(10).to_string())

print("\nĐã lưu báo cáo vào file bao_cao_ket_qua.txt")