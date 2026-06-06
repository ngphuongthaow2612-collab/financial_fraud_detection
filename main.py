import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================
# 1. ĐỌC DỮ LIỆU
# ==========================

current_dir = os.path.dirname(os.path.abspath(__file__))

file_path = os.path.join(
    current_dir,
    "data",
    "financial_anomaly_data.csv"
)

df = pd.read_csv(file_path)

print("Kích thước dữ liệu:", df.shape)

# ==========================
# 2. KHÁM PHÁ DỮ LIỆU
# ==========================

print("\n5 dòng đầu:")
print(df.head())

print("\nThống kê dữ liệu:")
print(df.describe())

# ==========================
# 3. LÀM SẠCH DỮ LIỆU
# ==========================

# Xóa dữ liệu trùng
df.drop_duplicates(inplace=True)

# Xóa dữ liệu trống
df.dropna(inplace=True)

# ==========================
# 4. CHUYỂN ĐỔI DỮ LIỆU
# ==========================

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    format="%d-%m-%Y %H:%M"
)

for col in ["Merchant", "TransactionType", "Location"]:
    df[col] = LabelEncoder().fit_transform(df[col])

# ==========================
# 5. TRÍCH XUẤT ĐẶC TRƯNG
# ==========================

df["Hour"] = df["Timestamp"].dt.hour

# ==========================
# 6. CHỌN ĐẶC TRƯNG
# ==========================

features = [
    "Amount",
    "Merchant",
    "TransactionType",
    "Location",
    "Hour"
]

X = df[features]

# ==========================
# 7. XÂY DỰNG MÔ HÌNH
# ==========================

model = IsolationForest(
    contamination=0.02,
    random_state=42
)

# ==========================
# 8. PHÁT HIỆN BẤT THƯỜNG
# ==========================

df["Anomaly"] = model.fit_predict(X)

df["Decision_Score"] = model.decision_function(X)

anomalies = df[df["Anomaly"] == -1]
normal = df[df["Anomaly"] == 1]

total = len(df)
fraud = len(anomalies)

print("\n===== KẾT QUẢ =====")
print("Tổng giao dịch:", total)
print("Giao dịch bất thường:", fraud)
print(f"Tỷ lệ bất thường: {fraud/total*100:.2f}%")

print("\n10 giao dịch bất thường đầu tiên:")
print(
    anomalies[
        [
            "TransactionID",
            "Amount",
            "Location",
            "TransactionType"
        ]
    ].head(10)
)

# ==========================
# 9. TRỰC QUAN HÓA
# ==========================

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

# Biểu đồ giao dịch

ax1.scatter(
    normal.index,
    normal["Amount"],
    s=10,
    label="Normal"
)

ax1.scatter(
    anomalies.index,
    anomalies["Amount"],
    s=20,
    color="red",
    label="Anomaly"
)

ax1.set_title("Financial Fraud Detection")
ax1.set_xlabel("Transaction Index")
ax1.set_ylabel("Amount")
ax1.legend()
ax1.grid()

# Biểu đồ Decision Score

sns.histplot(
    data=df,
    x="Decision_Score",
    hue="Anomaly",
    bins=30,
    kde=True,
    ax=ax2
)

ax2.set_title("Decision Score Distribution")
ax2.set_xlabel("Decision Score")
ax2.grid()

plt.tight_layout()

plt.savefig(
    os.path.join(
        current_dir,
        "bieu_do_fraud.png"
    )
)

plt.show()

# ==========================
# LƯU KẾT QUẢ
# ==========================
plt.show()

print("\n===== HOÀN THÀNH PHÂN TÍCH =====")
print("Đã lưu biểu đồ: bieu_do_fraud.png")