# BÁO CÁO DỰ ÁN PHÁT HIỆN GIAO DỊCH GIAN LẬN TÀI CHÍNH BẰNG MACHINE LEARNING

## 1. Giới thiệu đề tài

Trong lĩnh vực tài chính, số lượng giao dịch phát sinh mỗi ngày rất lớn nên việc kiểm tra thủ công các giao dịch gian lận gặp nhiều khó khăn.

Vì vậy, em thực hiện dự án xây dựng hệ thống phát hiện giao dịch bất thường bằng Machine Learning nhằm hỗ trợ nhận diện sớm các giao dịch có dấu hiệu rủi ro.

Hệ thống được xây dựng bằng Python và triển khai giao diện Web bằng Streamlit.

---

## 2. Mục tiêu dự án

* Phân tích dữ liệu giao dịch tài chính.
* Xây dựng mô hình phát hiện giao dịch bất thường.
* Trực quan hóa kết quả bằng biểu đồ.
* Xây dựng website demo hỗ trợ kiểm tra giao dịch theo thời gian thực.

---

## 3. Chuẩn bị môi trường và công cụ

### Tạo môi trường ảo

Để quản lý thư viện và tránh xung đột phiên bản, em tạo môi trường ảo bằng Anaconda:

```bash
conda create -n fraud_env_th5 python=3.11
conda activate fraud_env_th5
```

Sau đó kết nối môi trường ảo với VS Code để lập trình và chạy dự án.

### Công cụ sử dụng

* Python
* VS Code
* Anaconda
* Pandas
* Scikit-learn
* Matplotlib
* Seaborn
* Streamlit
* GitHub

---

## 4. Dataset sử dụng

Bộ dữ liệu gồm các thông tin giao dịch tài chính:

| Cột dữ liệu     | Ý nghĩa             |
| --------------- | ------------------- |
| Timestamp       | Thời gian giao dịch |
| TransactionID   | Mã giao dịch        |
| AccountID       | Mã tài khoản        |
| Amount          | Số tiền giao dịch   |
| Merchant        | Đơn vị giao dịch    |
| TransactionType | Loại giao dịch      |
| Location        | Địa điểm giao dịch  |

Bộ dữ liệu được lựa chọn vì chứa các đặc trưng thường được sử dụng trong bài toán phát hiện gian lận tài chính.

---

## 5. Xây dựng mô hình

### Tiền xử lý dữ liệu

Trước khi huấn luyện mô hình, em thực hiện:

* Xóa dữ liệu trùng lặp.
* Xóa dữ liệu bị thiếu.
* Chuyển đổi các cột dạng chữ sang dạng số bằng LabelEncoder.
* Chuyển đổi cột Timestamp sang định dạng thời gian.
* Trích xuất thêm thuộc tính Hour (giờ giao dịch).

### Chọn đặc trưng

Các đặc trưng được sử dụng:

* Amount
* Merchant
* TransactionType
* Location
* Hour

### Thuật toán sử dụng

Em sử dụng thuật toán Isolation Forest.

Lý do lựa chọn:

* Không cần dữ liệu gắn nhãn.
* Phù hợp với bài toán Anomaly Detection.
* Tốc độ xử lý nhanh.
* Hiệu quả trên tập dữ liệu lớn.

Isolation Forest hoạt động bằng cách cô lập các điểm dữ liệu khác biệt. Những điểm càng dễ bị cô lập thì càng có khả năng là giao dịch bất thường.

---

## 6. Kết quả thực nghiệm

Sau khi huấn luyện mô hình:

* Tổng số giao dịch: 217.441
* Giao dịch bất thường phát hiện được: khoảng 4.348
* Tỷ lệ bất thường: khoảng 2%

Kết quả cho thấy mô hình có khả năng xác định các giao dịch có hành vi khác biệt so với phần lớn dữ liệu còn lại.

---

## 7. Trực quan hóa kết quả

Hệ thống xây dựng hai biểu đồ:

### Biểu đồ phân loại giao dịch

* Màu xanh: giao dịch bình thường.
* Màu đỏ: giao dịch bất thường.

Giúp quan sát trực quan các giao dịch bị mô hình đánh dấu.

### Biểu đồ Decision Score

Thể hiện mức độ rủi ro của từng giao dịch.

* Điểm càng thấp → khả năng gian lận càng cao.
* Điểm càng cao → giao dịch càng an toàn.

---

## 8. Xây dựng Website Demo

Sau khi hoàn thành mô hình Machine Learning, em triển khai giao diện Web bằng Streamlit.

Website gồm ba chức năng chính:

### Tổng quan hệ thống

Hiển thị:

* Tổng số giao dịch.
* Số giao dịch bất thường.
* Số giao dịch bình thường.
* Các biểu đồ trực quan.
* Danh sách giao dịch rủi ro cao.

### Kiểm tra giao dịch

Người dùng nhập:

* Số tiền giao dịch.
* Merchant.
* Loại giao dịch.
* Địa điểm.
* Thời gian giao dịch.

Hệ thống sẽ dự đoán giao dịch là bình thường hay bất thường và hiển thị mức độ rủi ro tương ứng.

### Tích hợp " Trợ lý AI "

Ngoài việc sử dụng thuật toán Machine Learning để phát hiện các giao dịch bất thường, hệ thống còn được tích hợp thêm mô hình Trí tuệ Nhân tạo (AI) nhằm hỗ trợ giải thích và đánh giá kết quả phân tích.

* Mục đích:

Hỗ trợ người dùng hiểu rõ hơn nguyên nhân giao dịch bị đánh dấu là bất thường.
Đưa ra nhận xét và cảnh báo dưới dạng ngôn ngữ tự nhiên.
Tăng khả năng hỗ trợ ra quyết định cho người dùng.

* Cách thức hoạt động:

Sau khi người dùng nhập thông tin giao dịch và hệ thống thực hiện dự đoán bằng thuật toán Isolation Forest, các thông tin liên quan sẽ được gửi đến mô hình AI thông qua API.

Các dữ liệu được gửi bao gồm:

Số tiền giao dịch (Amount)
 Đơn vị giao dịch (Merchant)
 Loại giao dịch (Transaction Type)
 Địa điểm giao dịch (Location)
 Thời gian giao dịch
 Kết quả dự đoán từ mô hình Machine Learning
 Điểm rủi ro (Decision Score)

Dựa trên các dữ liệu này, AI sẽ phân tích và đưa ra nhận xét chi tiết về mức độ rủi ro của giao dịch.

Hệ thống sử dụng API Key để kết nối với mô hình AI thông qua giao thức HTTP Request.

Quá trình xử lý gồm các bước:

1. Người dùng nhập thông tin giao dịch.
2. Mô hình Isolation Forest đưa ra kết quả dự đoán.
3. Dữ liệu giao dịch được gửi đến AI thông qua API Key.
4. AI phân tích và sinh nội dung đánh giá.
5. Website hiển thị kết quả cho người dùng.

* Lợi ích: Việc kết hợp giữa Machine Learning và AI mang lại nhiều lợi ích:

 Không chỉ phát hiện giao dịch bất thường mà còn giải thích nguyên nhân.
 Hỗ trợ người dùng không có kiến thức chuyên sâu về dữ liệu.
 Nâng cao tính trực quan và khả năng sử dụng của hệ thống.
 Tăng độ tin cậy trong quá trình đánh giá rủi ro giao dịch.

---

## 9. Kết luận

Dự án đã xây dựng thành công hệ thống phát hiện giao dịch bất thường bằng thuật toán Isolation Forest.

Kết quả cho thấy mô hình có khả năng tự động phát hiện các giao dịch nghi vấn mà không cần dữ liệu gắn nhãn trước.

Bên cạnh đó, Website Streamlit không chỉ hỗ trợ phát hiện giao dịch bất thường bằng thuật toán Isolation Forest mà còn tích hợp AI thông qua API Key để phân tích, giải thích và đưa ra nhận xét chi tiết về mức độ rủi ro của từng giao dịch. Điều này giúp người dùng hiểu rõ hơn nguyên nhân dẫn đến cảnh báo và hỗ trợ quá trình ra quyết định hiệu quả hơn.