# DỰ ÁN PHÁT HIỆN GIAN LẬN TÀI CHÍNH

---

# 1. Giới thiệu dự án

Dự án này được xây dựng nhằm phát hiện các giao dịch tài chính bất thường bằng kỹ thuật Machine Learning trong Python.

Hệ thống sẽ phân tích dữ liệu giao dịch và xác định các giao dịch đáng ngờ dựa trên hành vi bất thường.

Trong dự án, thuật toán Isolation Forest được sử dụng để phát hiện anomaly (giao dịch bất thường).

Isolation Forest được lựa chọn vì đây là thuật toán rất phù hợp cho bài toán phát hiện gian lận tài chính và dữ liệu bất thường. Thuật toán có khả năng phát hiện các điểm dữ liệu khác biệt mà không cần dữ liệu gắn nhãn trước.

Ngoài ra, Isolation Forest có các ưu điểm:

- Xử lý tốt dữ liệu lớn
- Tốc độ chạy nhanh
- Không cần dữ liệu train có nhãn
- Hiệu quả cao trong anomaly detection
- Phù hợp với dữ liệu giao dịch tài chính

Trong bài toán này, các giao dịch bất thường thường có:

- Số tiền khác thường
- Thời gian giao dịch bất thường
- Địa điểm giao dịch lạ
- Loại giao dịch hiếm gặp

Isolation Forest sẽ giúp cô lập các giao dịch khác biệt đó để xác định các giao dịch đáng ngờ.

---

# 2. Mục tiêu dự án

Mục tiêu của dự án:

- Đọc và phân tích dữ liệu giao dịch tài chính
- Tiền xử lý dữ liệu
- Phát hiện giao dịch bất thường
- Trực quan hóa dữ liệu bằng biểu đồ
- Áp dụng Machine Learning vào bài toán thực tế

---

# 3. Thông tin Dataset

Dataset chứa dữ liệu giao dịch tài chính với các cột:

| Tên cột | Ý nghĩa |
|---|---|
| Timestamp | Thời gian giao dịch |
| TransactionID | Mã giao dịch |
| AccountID | Mã tài khoản |
| Amount | Số tiền giao dịch |
| Merchant | Tên cửa hàng/đơn vị |
| TransactionType | Loại giao dịch |
| Location | Địa điểm giao dịch |

---

# 4. Công nghệ sử dụng

Dự án sử dụng:

- Python
- Pandas
- Matplotlib
- Scikit-learn
- Anaconda
- VS Code
- GitHub

---

# 5. Thuật toán sử dụng

## Isolation Forest

Isolation Forest là thuật toán Machine Learning dùng để phát hiện dữ liệu bất thường (anomaly detection).

Thuật toán hoạt động bằng cách cô lập các điểm dữ liệu khác biệt so với dữ liệu bình thường.

Trong dự án này, thuật toán được dùng để phát hiện các giao dịch tài chính đáng ngờ.

---

# 6. Cấu trúc Project

```plaintext
financial_fraud_detection/
│
├── data/
│   └── financial_anomaly_data.csv
│
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
└── .env