import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import seaborn as sns
import requests

# 1. CẤU HÌNH BAN ĐẦU
st.set_page_config(page_title="Hệ Thống Kiểm Soát Gian Lận Toàn Diện", layout="wide", page_icon="🛡️")

# CSS tùy biến giao diện cho chuyên nghiệp hơn
st.markdown("""
    <style>
    .main-title {font-size:38px !important; font-weight: bold; color: #1E3A8A; text-align: center; margin-bottom: 20px;}
    .metric-box {background-color: #F3F4F6; padding: 20px; border-radius: 10px; text-align: center; box-shadow: 2px 2px 5px rgba(0,0,0,0.05);}
    .stTabs [data-baseweb="tab"] {font-size: 18px; font-weight: bold; padding: 10px 20px;}
    </style>
""", unsafe_allow_html=True)

# ĐÃ SỬA THÀNH unsafe_allow_html Ở DÒNG NÀY ĐỂ HẾT LỖI DÒNG 23
st.markdown('<div class="main-title">🛡️ HỆ THỐNG PHÂN TÍCH & GIÁM SÁT RỦI RO TÀI CHÍNH TOÀN DIỆN</div>', unsafe_allow_html=True)

# 2. ĐỌC DỮ LIỆU (FILE TẢI LÊN HOẶC FILE MẶC ĐỊNH)
current_dir = os.path.dirname(os.path.abspath(__file__))
default_file_path = os.path.join(current_dir, "data", "financial_anomaly_data.csv")

# Thanh Sidebar bên trái
st.sidebar.header("🔑 Cấu Hình Hệ Thống")
uploaded_file = st.sidebar.file_uploader("📤 Tải lên file dữ liệu mới (.csv)", type=["csv"])

# Nhập API Key OpenAI để kích hoạt tính năng phân tích thông minh
openai_key = st.sidebar.text_input("🤖 OpenAI API Key (Tùy chọn)", type="password", help="Dán API Key OpenAI của bạn vào để kích hoạt trợ lý ảo phân tích kết quả.")

st.sidebar.markdown("---")
st.sidebar.header("⚙️ Cấu Hình Mô Hình AI")
contamination = st.sidebar.slider("Tỷ lệ bất thường giả định (Contamination)", 0.005, 0.05, 0.02, step=0.005)

# Đọc file dữ liệu dựa trên lựa chọn của người dùng
if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file)
    st.sidebar.success("🎉 Đã tải lên file của bạn thành công!")
else:
    if os.path.exists(default_file_path):
        df_raw = pd.read_csv(default_file_path)
        st.sidebar.info("📂 Đang sử dụng cơ sở dữ liệu mẫu của hệ thống.")
    else:
        df_raw = None
        st.error("❌ Không tìm thấy nguồn dữ liệu nào. Vui lòng tải file .csv ở sidebar.")

# 3. XỬ LÝ KHI CÓ DỮ LIỆU
if df_raw is not None:
    
    # --- TIỀN XỬ LÝ & HUÂN LUYỆN MÔ HÌNH ---
    df = df_raw.copy()
    encoders = {}
    text_columns = ["Merchant", "TransactionType", "Location"]
    for col in text_columns:
        if col in df.columns:
            encoder = LabelEncoder()
            df[col] = encoder.fit_transform(df[col].astype(str))
            encoders[col] = encoder

    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors='coerce')
        df["Hour"] = df["Timestamp"].dt.hour
    else:
        if "Hour" not in df.columns:
            df["Hour"] = 12 # Giá trị mặc định nếu file tải lên không có thời gian
            
    feature_cols = ["Amount", "Merchant", "TransactionType", "Location", "Hour"]
    # Kiểm tra xem file tải lên có đủ các cột cần thiết không
    if all(col in df.columns for col in feature_cols):
        X = df[feature_cols].copy()
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = IsolationForest(contamination=contamination, random_state=42, n_estimators=100)
        df_raw["Anomaly"] = model.fit_predict(X_scaled)
        df_raw["Anomaly_Score"] = model.decision_function(X_scaled)

        anomalies = df_raw[df_raw["Anomaly"] == -1]
        normal = df_raw[df_raw["Anomaly"] == 1]
        
        # --- CHIA TÊN CÁC TAB CHỨC NĂNG CHUYÊN NGHIỆP ---
        tab1, tab2, tab3 = st.tabs(["📊 Tổng Overview & Quét AI", "🔍 Kiểm Tra Giao Dịch Live", "🤖 Trợ Lý Báo Cáo GPT"])

        # =========================================================
        # TAB 1: TỔNG QUAN VÀ THỐNG KÊ TOÀN CỤC
        # =========================================================
        with tab1:
            st.write("### 📈 Kết quả phân tích rủi ro hệ thống")
            
            # Sử dụng đúng unsafe_allow_html cho các hộp Metric
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f'<div class="metric-box">🔹 <b>TỔNG GIAO DỊCH QUÉT</b><br><span style="font-size:24px;color:#1E3A8A;font-weight:bold;">{len(df_raw):,}</span></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-box">🚨 <b>PHÁT HIỆN NGHI VẤN</b><br><span style="font-size:24px;color:#DC2626;font-weight:bold;">{len(anomalies):,}</span> ({contamination*100:.1f}%)</div>', unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="metric-box">✅ <b>GIAO DỊCH AN TOÀN</b><br><span style="font-size:24px;color:#16A34A;font-weight:bold;">{len(normal):,}</span></div>', unsafe_allow_html=True)
            
            st.write("#### 📊 Biểu đồ phân định vùng rủi ro")
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.5))
            ax1.scatter(normal.index[:5000], normal["Amount"][:5000], color="#3B82F6", s=10, alpha=0.4, label="An toàn")
            ax1.scatter(anomalies.index[:500], anomalies["Amount"][:500], color="#EF4444", s=25, marker="X", label="Gian lận")
            ax1.set_title("Vùng phân bổ dòng tiền giao dịch")
            ax1.legend()
            
            sns.histplot(data=df_raw, x="Anomaly_Score", hue="Anomaly", kde=True, palette={1: "#3B82F6", -1: "#EF4444"}, bins=30, ax=ax2)
            ax2.set_title("Biểu đồ mật độ điểm bảo mật mật thiết")
            st.pyplot(fig)

            st.write("#### 🚨 Top 50 giao dịch rủi ro cao nhất cần kiểm toán gấp")
            st.dataframe(anomalies.sort_values(by="Anomaly_Score")[["TransactionID", "Amount", "Location", "TransactionType", "Anomaly_Score"]].head(50), use_container_width=True)

        # =========================================================
        # TAB 2: KIỂM TRA LIVE TỪNG GIAO DỊCH
        # =========================================================
        with tab2:
            st.write("### 🔍 Nhập thông tin để kiểm tra điểm bảo mật tức thì")
            st.info("Nhập các thông số giao dịch độc lập để kiểm định phản hồi của lõi AI Isolation Forest.")
            
            col_in1, col_in2, col_in3, col_in4, col_in5 = st.columns(5)
            with col_in1:
                input_amount = st.number_input("Số tiền ($)", min_value=1.0, value=2500.0)
            with col_in2:
                input_merchant = st.selectbox("Đối tác (Merchant)", list(df_raw["Merchant"].unique()))
            with col_in3:
                input_type = st.selectbox("Loại hình giao dịch", list(df_raw["TransactionType"].unique()))
            with col_in4:
                input_location = st.selectbox("Địa điểm thực hiện", list(df_raw["Location"].unique()))
            with col_in5:
                input_hour = st.slider("Khung giờ (Giờ)", 0, 23, 2)

            if st.button("💻 Kích hoạt kiểm tra thời gian thực", type="primary"):
                try:
                    u_merchant = encoders["Merchant"].transform([input_merchant])[0]
                    u_type = encoders["TransactionType"].transform([input_type])[0]
                    u_location = encoders["Location"].transform([input_location])[0]
                    
                    user_vector = np.array([[input_amount, u_merchant, u_type, u_location, input_hour]])
                    user_vector_scaled = scaler.transform(user_vector)
                    
                    live_pred = model.predict(user_vector_scaled)[0]
                    live_score = model.decision_function(user_vector_scaled)[0]
                    
                    st.write("#### Kết quả định vị hành vi:")
                    if live_pred == -1:
                        st.error(f"🚨 **PHÁT HIỆN DẤU HIỆU GIAN LẬN!** (Mức độ an toàn: {live_score:.4f})")
                        st.write("⚠️ **Khuyến nghị:** Giao dịch này có hành vi lệch chuẩn nghiêm trọng. Hệ thống đề xuất TẠM KHÓA.")
                    else:
                        st.success(f"✅ **GIAO DỊCH AN TOÀN CHUẨN XÁC.** (Mức độ an toàn: {live_score:.4f})")
                except Exception as e:
                    st.error(f"Mã hóa lỗi do dữ liệu file mới không tương thích: {e}")

        # =========================================================
        # TAB 3: TRỢ LÝ AI GPT BÁO CÁO (KẾT NỐI API KEY)
        # =========================================================
        with tab3:
            st.write("### 🤖 Trợ lý phân tích rủi ro cấp cao (Được vận hành bởi GPT)")
            st.write("Tính năng này sẽ gom dữ liệu 5 giao dịch nguy hiểm nhất gửi lên OpenAI để AI tự động viết văn bản báo cáo giải trình lý do bất thường.")
            
            if not openai_key:
                st.warning("🔑 Vui lòng nhập OpenAI API Key của bạn ở thanh thanh công cụ bên trái để mở khóa tính năng cao cấp này nhé!")
            else:
                if st.button("✍️ Yêu cầu Trợ lý AI lập báo cáo giám định", type="primary"):
                    with st.spinner("🤖 Trợ lý AI đang nghiên cứu dữ liệu và soạn thảo văn bản..."):
                        sample_data = anomalies.sort_values(by="Anomaly_Score").head(5)[["TransactionID", "Amount", "Location", "TransactionType"]].to_string()
                        
                        headers = {
                            "Authorization": f"Bearer {openai_key}",
                            "Content-Type": "application/json"
                        }
                        
                        payload = {
                            "model": "gpt-4o-mini",
                            "messages": [
                                {
                                    "role": "system", 
                                    "content": "Bạn là một chuyên gia kiểm toán tài chính và phân tích dữ liệu hàng đầu hệ thống ngân hàng."
                                },
                                {
                                    "role": "user", 
                                    "content": f"Hãy viết một đoạn báo cáo phân tích ngắn gọn, chuyên nghiệp bằng tiếng Việt nhận xét về danh sách các giao dịch bị thuật toán AI đánh dấu là gian lận sau đây. Đưa ra cảnh báo cho ban giám đốc ngân hàng:\n{sample_data}"
                                }
                            ],
                            "temperature": 0.7
                        }
                        
                        try:
                            response = requests.post("https://api.openai.com/v1/chat/completions", json=payload, headers=headers)
                            result = response.json()
                            ai_report = result["choices"][0]["message"]["content"]
                            
                            st.write("#### 📝 BÁO CÁO TỪ TRỢ LÝ KIỂM TOÁN AI:")
                            st.info(ai_report)
                        except Exception as e:
                            st.error(f"Không thể kết nối API hoặc API Key của bạn bị sai/hết hạn. Chi tiết: {e}")
    else:
        st.error("❌ Cấu trúc các cột trong file .csv mới không khớp với bộ thuộc tính Feature cũ của mô hình. Vui lòng kiểm tra lại cột Amount, Merchant, TransactionType, Location!")