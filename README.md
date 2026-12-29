# RAG tra cứu chương trình Công nghệ thông tin K21 và K25

Hệ thống hỏi đáp bằng tiếng Việt trên hai chương trình đào tạo tiếng Anh. Mỗi câu trả lời có thể kèm tên tệp, số trang và mã đoạn để đối chiếu. Dự án chạy trên CPU. Lần đầu cần Internet để tải trọng số EasyOCR, multilingual-e5-small, mmarco-mMiniLMv2-L12-H384-v1 và Qwen2.5-0.5B-Instruct.

## Đọc mã nguồn theo giai đoạn

**Offline** tạo kho tìm kiếm từ PDF. **Online** tra cứu kho khi có câu hỏi. **Evaluation** chạy lại các tình huống và so với đáp án chuẩn.

| Giai đoạn | Mở tệp | Công việc |
|---|---|---|
| 1. Nạp dữ liệu | [build_index.py](offline/build_index.py) | Điều phối nạp K25 rồi bổ sung K21, tái sử dụng vectơ K25. |
| 2. Phân tích trang | [layout_parser.py](offline/layout_parser.py) | PyMuPDF đọc chữ và tọa độ. OpenCV tìm lưới bảng. |
| 3. Xử lý từng vùng | [region_router.py](offline/region_router.py) | Ghép ô theo hàng, xử lý văn bản và đọc chữ trong ảnh bằng EasyOCR. |
| 4. Chia đoạn | [documents.py](offline/documents.py) | `pages()` đọc PDF. Sau phân vùng, `chunks()` tạo đoạn tối đa 100 đơn vị cách nhau bằng khoảng trắng, chồng lấn 15 khi cần. |
| 5. Mã hóa và lập chỉ mục | [models.py](shared/models.py) · [engine.py](shared/engine.py) | `encode()` tạo vectơ E5 cho đoạn và câu hỏi. `build()` lưu chỉ mục, `restore()` đọc lại. |
| 6. Quản lý phiên bản | [snapshot.py](offline/snapshot.py) | Lưu, kiểm tra và khôi phục G0 (889 đoạn K25) và G1 (1.386 đoạn hai khóa) theo số liệu gốc. |
| 7. Hiểu câu hỏi | [query.py](online/query.py) | Chuẩn hóa chữ và xác định trường cần tìm như tín chỉ hay mã môn. |
| 8. Truy xuất và xếp hạng lại | [retrieval.py](online/retrieval.py) · [engine.py](shared/engine.py) | Xử lý câu nối tiếp, lọc nguồn theo khóa bằng SQLite, gộp BM25 và tìm kiếm vectơ bằng RRF rồi xếp hạng lại bằng cross-encoder. |
| 9. Sinh và dẫn nguồn | [answer.py](online/answer.py) | `prompt()` tạo lời nhắc, Qwen sinh câu trả lời, `verify_answer()` kiểm tra giá trị và gắn tên tệp, trang, mã đoạn. |
| 10. Đánh giá | [evaluate80.py](evaluation/evaluate80.py) · [grade80.py](evaluation/grade80.py) | Chạy [80 tình huống](evaluation/holdout80.json) rồi chấm câu trả lời và bằng chứng. |

Để theo dõi một câu hỏi từ đầu đến cuối, bắt đầu ở [online/answer.py](online/answer.py), theo `Rag.prepare()` đến `Search.turn()` trong [online/retrieval.py](online/retrieval.py), rồi quay lại `verify_answer()`.

## Cài đặt

Mở PowerShell trong thư mục dự án. Dùng Python 64 bit và môi trường ảo riêng.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

## Chạy ngay với dữ liệu có sẵn

Kho Git đã có [hai PDF gốc](input/), [G0](snapshots/G0/) gồm 889 đoạn K25 và [G1](snapshots/G1/) gồm 1.386 đoạn K25 và K21 theo vùng. Chương trình hỏi đáp dùng G1. Sau khi cài thư viện, bạn có thể chạy trực tiếp. Lần đầu vẫn cần Internet để tải các mô hình chưa có trên máy.

~~~powershell
.\.venv\Scripts\python.exe -m offline.snapshot verify G1
.\Chay-RAG.cmd
~~~

Trên Linux hoặc macOS, kích hoạt môi trường ảo rồi chạy `python -m online.answer` từ thư mục dự án.

Thử nhập lần lượt

~~~text
/trace
K25 mã học phần Deep Learning là gì?
K21 học Internship được mấy tín chỉ?
Còn K25 thì sao?
/new
/exit
~~~

/trace bật hoặc tắt phần bằng chứng và bản sinh. /new xóa ngữ cảnh hội thoại. /exit kết thúc phiên.

## Kiểm tra và dựng lại kho

Chạy `python -m offline.build_index` trong môi trường ảo đã kích hoạt. Khi G0 và G1 đã có sẵn, lệnh kiểm tra bản lưu và đối chiếu PDF trong `input/`. Để chạy lại từ đầu, dùng một bản sao dự án riêng và đổi tên thư mục `snapshots` trong bản sao trước khi chạy lệnh. Giữ nguyên tên hai PDF có ký hiệu K21 và K25.

Lệnh `python -m offline.snapshot restore G0 --to restored-G0` khôi phục kho K25 vào thư mục mới. Mỗi snapshot chứa bản sao PDF để có thể khôi phục độc lập. Git lưu chung nội dung các tệp giống hệt nhau.

## Đánh giá

Chạy Do-80.cmd trên Windows hoặc dùng hai lệnh dưới trong môi trường ảo. Tên thư mục đầu ra phải mới.

~~~text
python -m evaluation.evaluate80 run80-new
python -m evaluation.grade80 run80-new
~~~

evaluation/holdout80.json chứa câu hỏi và đáp án chuẩn. Mỗi lần chạy sinh 80 nhật ký riêng, results.csv và summary.json. Hai tệp trong evaluation/ là kết quả đã lưu từ thí nghiệm gốc. Trong 72 câu có đáp án, Qwen khớp 0 câu khi thiếu tài liệu và 52 câu khi có tài liệu. Sau kiểm tra, 69 câu đúng giá trị và 68 câu đúng cả bằng chứng. Tám tình huống còn lại kiểm tra hỏi lại và từ chối.

Bản này tập trung vào hỏi đáp hai khóa và bộ 80 tình huống. Các thử nghiệm độc lập về FAISS, Qdrant, các mô hình embedding khác và các bản demo cũ nằm ngoài phạm vi gói này.
