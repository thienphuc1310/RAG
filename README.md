# RAG tra cứu chương trình Công nghệ thông tin K21 và K25

Hệ thống hỏi đáp bằng tiếng Việt trên hai chương trình đào tạo tiếng Anh. Mỗi câu trả lời có thể kèm tên tệp, số trang và mã đoạn để đối chiếu. Dự án chạy trên CPU. Lần đầu cần Internet để tải trọng số EasyOCR, multilingual-e5-small, mmarco-mMiniLMv2-L12-H384-v1 và Qwen2.5-0.5B-Instruct.

## Cài đặt

Mở PowerShell trong thư mục dự án. Dùng Python 64 bit và môi trường ảo riêng.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
mkdir input
~~~

Đặt hai PDF gốc vào thư mục input, giữ nguyên tên để nhận diện khóa và đối chiếu số liệu.

- FIE_Công nghệ thông tin 150TC_K25_English.pdf
- 9. INFORMATION TECHNOLOGY_K21.pdf

Git chỉ chứa mã nguồn, bộ câu hỏi và kết quả tham chiếu. PDF và kho đã dựng được lưu riêng. Nếu đã có bản lưu, giải nén sao cho snapshots/G1/corpus_snapshot.json nằm ngay dưới thư mục dự án theo đúng đường dẫn trên và bỏ qua lệnh build_index.py.

## Nạp tài liệu và hỏi đáp

~~~powershell
.\.venv\Scripts\python.exe build_index.py
.\.venv\Scripts\python.exe snapshot.py verify G1
.\Chay-RAG.cmd
~~~

Trên Linux hoặc macOS, kích hoạt môi trường ảo rồi chạy python build_index.py và python rag_answer.py. Luôn chạy từ thư mục gốc.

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

## Luồng xử lý

1. documents.py, layout_parser.py và region_router.py đọc PDF bằng PyMuPDF, phát hiện lưới bảng bằng OpenCV và định tuyến theo loại vùng. Cấu hình dựng kho chỉ chạy EasyOCR cho ảnh nhúng. Mỗi đoạn tối đa 100 đơn vị tách theo khoảng trắng, chồng lấn 15 đơn vị khi cần.
2. build_index.py tạo G0 từ K25 rồi ghép vectơ K21 vào G1, giữ nguyên G0. Mốc tham chiếu theo vùng là 889 và 1.386 đoạn. Phiên bản thư viện hoặc tài liệu khác có thể làm thay đổi kết quả. Bản lưu mới chứa dữ liệu và chỉ mục. Mã nguồn do Git quản lý.
3. models.py và engine.py tạo vectơ E5, kết hợp BM25 với tìm kiếm vectơ bằng RRF. online.py và g1.py xử lý câu hỏi, lọc theo khóa bằng SQLite và xếp hạng lại bằng cross-encoder.
4. rag_answer.py gửi bằng chứng cho Qwen, đối chiếu kết quả với hàng học phần và dẫn nguồn. Khi thiếu dữ liệu, hệ thống có thể hỏi lại hoặc từ chối.

Dùng python snapshot.py restore G0 --to restored-G0 trong môi trường đã kích hoạt để khôi phục ra thư mục mới. Khi thay PDF, giữ bản lưu cũ và dựng lại trong bản sao sạch để tránh ghi đè.

## Đánh giá

Chạy Do-80.cmd trên Windows hoặc dùng hai lệnh dưới trong môi trường ảo. Tên thư mục đầu ra phải mới.

~~~text
python evaluate80.py run80-new
python grade80.py run80-new
~~~

holdout80.json chứa câu hỏi và đáp án chuẩn. Mỗi lần chạy sinh 80 nhật ký riêng, results.csv và summary.json. Hai tệp trong evaluation/ là kết quả đã lưu từ thí nghiệm gốc. Trong 72 câu có đáp án, Qwen khớp 0 câu khi thiếu tài liệu và 52 câu khi có tài liệu. Sau kiểm tra, 69 câu đúng giá trị và 68 câu đúng cả bằng chứng. Tám tình huống còn lại kiểm tra hỏi lại và từ chối.

Bản này tập trung vào hỏi đáp hai khóa và bộ 80 tình huống. Các thử nghiệm độc lập về FAISS, Qdrant, các mô hình embedding khác và các bản demo cũ nằm ngoài phạm vi gói này.
