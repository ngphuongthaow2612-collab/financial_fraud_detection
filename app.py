import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
div[data-testid="metric-container"]{
border:1px solid #e5e7eb;
border-radius:10px;
padding:10px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='text-align:center;color:#1E3A8A'>🛡️ HỆ THỐNG PHÁT HIỆN GIAO DỊCH BẤT THƯỜNG</h1>", unsafe_allow_html=True)
st.caption("Đồ án Khoa học Dữ liệu - Isolation Forest")

st.sidebar.header("⚙️ Cấu hình")
contamination = st.sidebar.slider("Tỷ lệ bất thường", 0.005, 0.05, 0.02, 0.005)

file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "financial_anomaly_data.csv")

if not os.path.exists(file_path):
    st.error("Không tìm thấy file dữ liệu")
    st.stop()

df_raw = pd.read_csv(file_path)
df = df_raw.copy()

df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

encoders = {}
for col in ["Merchant", "TransactionType", "Location"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
df["Hour"] = df["Timestamp"].dt.hour.fillna(0)

X = df[["Amount", "Merchant", "TransactionType", "Location", "Hour"]]

model = IsolationForest(contamination=contamination, random_state=42)
df["Anomaly"] = model.fit_predict(X)
df["Score"] = model.decision_function(X)

anomalies = df[df["Anomaly"] == -1]
normal = df[df["Anomaly"] == 1]

tab1, tab2 = st.tabs(["📊 Tổng quan", "🔍 Kiểm tra giao dịch"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Tổng giao dịch", len(df))
    c2.metric("Bất thường", len(anomalies))
    c3.metric("Bình thường", len(normal))

    st.markdown("---")

    st.subheader("📋 10 giao dịch đầu tiên")
    st.dataframe(df_raw.head(10), width="stretch")

    st.markdown("---")

    st.subheader("📈 Thông tin mô hình")
    st.info("Isolation Forest sử dụng các thuộc tính: Amount, Merchant, TransactionType, Location, Hour để phát hiện giao dịch bất thường.")

    st.subheader("📊 Biểu đồ phân tích")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.scatter(normal.index, normal["Amount"], s=8, label="Normal")
    ax1.scatter(anomalies.index, anomalies["Amount"], s=15, color="red", label="Anomaly")
    ax1.set_title("Fraud Detection")
    ax1.legend()

    sns.histplot(data=df, x="Score", hue="Anomaly", bins=30, kde=True, ax=ax2)
    ax2.set_title("Decision Score Distribution")

    st.pyplot(fig)

    st.subheader("🚨 Top 30 giao dịch bất thường")
    st.dataframe(anomalies.sort_values("Score")[["TransactionID", "Amount", "Location", "TransactionType", "Score"]].head(30),
                 width="stretch"
    )

with tab2:
    st.subheader("🔍 Kiểm tra giao dịch")

    c1, c2, c3, c4, c5 = st.columns(5)

    amount = c1.number_input("Amount", min_value=1.0, value=1000.0)
    merchant = c2.selectbox("Merchant", df_raw["Merchant"].unique())
    transaction_type = c3.selectbox("Type", df_raw["TransactionType"].unique())
    location = c4.selectbox("Location", df_raw["Location"].unique())
    hour = c5.slider("Hour", 0, 23, 12)

    if st.button("Kiểm tra"):
        user_data = np.array([[
            amount,
            encoders["Merchant"].transform([merchant])[0],
            encoders["TransactionType"].transform([transaction_type])[0],
            encoders["Location"].transform([location])[0],
            hour
        ]])

        pred = model.predict(user_data)[0]
        score = model.decision_function(user_data)[0]

        if pred == -1:
            st.error(f"🚨 Giao dịch bất thường | Score = {score:.4f}")
        else:
            st.success(f"✅ Giao dịch bình thường | Score = {score:.4f}")

        # --- PHẦN TÍCH HỢP AI ĐƯỢC ĐƯA VÀO ĐÂY ĐỂ ĐẢM BẢO ĐÃ CÓ PRED VÀ SCORE ---
        st.markdown("---")
        st.subheader("🤖 Trợ lý AI Phân tích Giao dịch")

        from google import genai
        client = genai.Client(api_key="AIzaSyCrJGzaQU7JL_rpBj1IiyWjjDXQZ-ERh_k")

        trang_thai = "Bất thường (Nghi vấn gian lận)" if pred == -1 else "Bình thường"

        prompt_gui_ai = f"""
        Bạn là một chuyên gia kiểm toán và phân tích rủi ro gian lận tài chính.
        Hãy phân tích giao dịch sau đây dựa trên kết quả từ mô hình Machine Learning và giải thích bằng tiếng Việt:
        
        Thông tin chi tiết giao dịch:
        - Số tiền: {amount}
        - Cửa hàng (Merchant): {merchant}
        - Loại giao dịch: {transaction_type}
        - Địa điểm: {location}
        - Giờ giao dịch: {hour} giờ
        
        Kết quả từ mô hình phát hiện:
        - Trạng thái mô hình đánh giá: {trang_thai}
        - Điểm số rủi ro (Decision Score): {score:.4f}
        
        Yêu cầu:
        1. Đưa ra nhận xét ngắn gọn về độ bất thường (ví dụ về mặt thời gian, số tiền hoặc địa điểm nếu có rủi ro).
        2. Gợi ý 2 hành động tiếp theo cho kế toán/kiểm toán viên xử lý ca này.
        """
        
        with st.spinner("🤖 AI đang phân tích sâu chứng từ..."):
            try:
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=prompt_gui_ai,
                )
                st.info(response.text)
                
            except Exception as e:
                st.error(f"Lỗi kết nối AI: {e}")