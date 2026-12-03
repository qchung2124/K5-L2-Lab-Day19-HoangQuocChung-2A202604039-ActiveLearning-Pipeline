# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số pretrained trên bộ dữ liệu COCO; cấu hình huấn luyện giữ cố định qua các vòng: `epochs=50`, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`, `lr0=0.001`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) Tổng cộng **30 ảnh** đã chốt mã băm (`d2e126c6...`) với **96 box** hợp lệ, gồm: `car`: **80** box, `truck`: **8** box, `pedestrian`: **8** box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Sử dụng lệnh `python3 tools/al.py init --seed 42` để lấy mẫu ngẫu nhiên có kiểm soát 20 khung hình từ tập pool (`d19_002.jpg` đến `d19_278.jpg`), đảm bảo các ảnh thuộc cùng một đoạn ghi cách nhau tối thiểu 3 giây. Cách chọn này giúp tập huấn luyện khởi điểm bao quát đa dạng bối cảnh đường phố, mật độ xe và điều kiện ánh sáng khác nhau mà không bị trùng lặp khung hình liên tiếp.
- **Quy ước tôi tự thêm khi gán nhãn** Tuân thủ chặt chẽ [GUIDELINE.md](docs/GUIDELINE.md) xuyên suốt tập test và cả 4 vòng train (`round0`–`round3`): loại bỏ toàn bộ box có chiều cao dưới 16 px trên ảnh gốc 480 × 300; chỉ vẽ box ôm phần đầu kéo đối với xe container/kéo rơ-moóc; phân tách `car` và `truck` dựa trên thùng hàng cao hơn cabin (đối với pickup) và cửa kính dọc thân (đối với van); không gán xe buýt, rơ-moóc rời và bóng phản chiếu trên kính lái/capo.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.709 | 0.786 | 0.802 | 0.794 | 0.876 | 0.358 | 0.893 |
| round0 | 20 | 0.711 | 0.833 | 0.833 | 0.833 | 0.904 | 0.399 | 0.830 |
| round1 | 35 | 0.788 | 0.820 | 0.854 | 0.837 | 0.937 | 0.496 | 0.932 |
| round2 | 50 | 0.748 | 0.800 | 0.875 | 0.836 | 0.937 | 0.452 | 0.857 |
| round3 | 65 | 0.746 | 0.798 | 0.865 | 0.830 | 0.935 | 0.441 | 0.864 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 44 / 13 / 0 / 6 / 6 | `d19_086.jpg` (cùng nhóm ảnh có xe nối đuôi và góc khuất): model mới học trên 20 ảnh vòng 0 nên độ tin cậy các box ở xa hoặc bị che một phần dao động quanh ngưỡng 0,5; khung vẽ còn lỏng và nhận nhầm một số vật thể ngoài tiêu chí nên cần chỉnh lại 13 box và xóa 6 box thừa. |
| round2 | 15 / 15 | 44 / 2 / 1 / 2 / 3 | `d19_088.jpg` (cùng nhóm ảnh có phương tiện dễ nhầm ranh giới lớp): model phân vân giữa `car` và `truck` trên xe dạng van/bán tải có thùng sau (thể hiện qua 1 box phải đổi lớp và 3 box thừa bị xóa), trong khi độ khớp khung box đã ổn định hơn hẳn (chỉ phải chỉnh tọa độ 2 box). |
| round3 | 15 / 15 | 24 / 0 / 0 / 2 / 0 | `d19_080.jpg` (nhóm ảnh ít vật thể hoặc đối tượng ở xa sát ngưỡng 16 px): chất lượng pre-label của model đã rất sát guideline (giữ nguyên toàn bộ 24 box gợi ý, không cần chỉnh tọa độ hay đổi lớp), model chủ yếu phân vân ở 2 đối tượng nhỏ/xa nên dự đoán dưới ngưỡng và cần vẽ bổ sung. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** Sau quá trình huấn luyện active learning (đến `round3` với 65 ảnh train), **mAP50 tăng từ `0.709` lên `0.746`** (+0,037) và đạt đỉnh **`0.788`** (+0,079) tại `round1`. **Recall chung tăng rõ rệt từ `0.802` lên `0.865`** (đạt `0.875` ở `round2`), F1 tăng từ `0.794` lên `0.830`. Xét theo từng lớp ở `round3` so với baseline: `car` tăng mạnh từ `0.876` lên **`0.935`** (+0,059), `truck` tăng từ `0.358` lên **`0.441`** (+0,083, đạt đỉnh `0.496` ở `round1`), trong khi `pedestrian` biến động nhẹ quanh mốc gốc (`0.893` so với `0.864` ở `round3`, từng đạt `0.932` ở `round1`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện ổn định nhất là `car`** (AP50 tăng +0,059, số box phát hiện đúng TP tăng từ 66 lên 74/80, bỏ sót FN giảm một nửa từ 14 xuống 6) và **tăng biên độ AP50 lớn nhất so với baseline là `truck`** (+0,083). Lý do là `car` chiếm tỷ trọng áp đảo trong dữ liệu (80/96 box test), giúp model nhanh chóng thích nghi với kích thước và góc camera đặc thù của bộ dữ liệu.
  - **Kém nhất về giá trị tuyệt đối là `truck`** (AP50 đạt `0.441` ở `round3`, Recall chỉ đạt `0.250` với 2/8 TP). Nguyên nhân gồm hai yếu tố: (1) dữ liệu mất cân bằng mạnh với chỉ 8 mẫu `truck` trong tập test và số lượng mẫu `truck` xuất hiện trong các vòng train ít; (2) sự khác biệt lớn về quy ước gán nhãn giữa COCO và bài lab — trọng số COCO gốc coi xe buýt và rơ-moóc là xe lớn nên baseline sinh tới 10 FP ở lớp `truck`, sau khi train model giảm mạnh FP xuống còn 1–3 nhưng trở nên quá thận trọng, dẫn tới bỏ sót các xe tải/đầu kéo có góc nhìn khó.
- **Lỗi theo ID ảnh** (đối chiếu từ `results/round3/test_predictions.csv` và `results/round3/preview.jpg`)
  - **Ví dụ bỏ sót (FN):** Ảnh `d19_042.jpg` — nhãn chuẩn (GT) có 4 đối tượng gồm `2 car, 1 truck, 1 pedestrian`, nhưng model `round3` chỉ phát hiện được `2 car` (độ tin cậy `0.8014` và `0.4331`), bỏ sót hoàn toàn cả `truck` lẫn `pedestrian` (tương tự ở `d19_068.jpg`, model bỏ sót 1 `car` duy nhất trong khung hình). *Giả thuyết:* Các đối tượng bị bỏ sót nằm ở cự ly xa sát ngưỡng chiều cao tối thiểu 16 px hoặc bị che khuất một phần làm giảm đặc trưng nhận diện, khiến điểm tin cậy rơi xuống dưới ngưỡng hiển thị 0,25; đồng thời số lượng mẫu `truck` ít trong tập train làm model kém nhạy với các góc chụp khó của xe tải.
  - **Ví dụ nhận nhầm (FP):** Ảnh `d19_266.jpg` (cùng nhóm ảnh vỉa hè đông người như `d19_253.jpg`, `d19_115.jpg`) — trên `preview.jpg`, model khoanh nhầm box đỏ `pedestrian` vào **người đang ngồi trên xe đạp** ở sát mép phải vỉa hè (cạnh thùng rác và cột biển báo, vốn bị loại trừ theo guideline), đồng thời sinh thêm box đỏ độ tin cậy thấp (`0.27`–`0.35`) đè lên cột/biển báo và xe bị cắt ở mép ảnh. *Giả thuyết:* Đặc trưng hình dáng người ngồi trên xe đạp và các vật thể đứng dọc ven đường rất gần với lớp `pedestrian`, trong khi số lượng mẫu phản ví dụ dạng người đi xe đạp ở các vòng train chưa đủ lớn để model học cách loại bỏ.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** 20 ảnh vòng 0 được chọn ngẫu nhiên đều theo khoảng cách thời gian nên chứa nhiều khung hình giao thông thông thoáng, dễ nhận diện (`car` rõ nét ở cự ly gần). Ngược lại, từ `round1` đến `round3`, chiến lược active learning dựa trên độ bất định $1 - |2c - 1|$ ưu tiên gom các ca biên khó: cảnh đông xe nối đuôi nhau bị che khuất một phần, xe ở xa sát ngưỡng 16 px, điều kiện ngược sáng/bóng râm hoặc phương tiện lai giữa `car` và `truck` (van, pickup). Nhờ tập trung gán nhãn vào các vùng bất định này, hiệu suất tăng vọt ngay ở `round1` (+0,077 mAP50) và số lỗi cần chỉnh sửa trên pre-label giảm dần qua từng vòng (từ 25 thao tác sửa/thêm/xóa ở `round1` xuống chỉ còn 2 thao tác thêm ở `round3`).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - **Kích thước mẫu quá nhỏ cho các lớp thiểu số:** `truck` và `pedestrian` chỉ có **8 box** mỗi lớp trên toàn bộ 30 ảnh test. Chỉ cần model phát hiện đúng hoặc nhận nhầm thêm 1–2 box là AP50 của lớp đó đã dao động từ 0,05 đến 0,10 điểm (như việc `truck` giảm từ `0.496` ở `round1` xuống `0.441` ở `round3` chỉ vì chênh lệch 1 TP và 2 FP), khiến chỉ số mAP50 dễ nhiễu và không phản ánh hết năng lực tổng quát hóa.
  - **Độ đa dạng bối cảnh hẹp:** 30 khung hình trích từ 3 đoạn ghi có sự tương đồng cao về góc máy, điều kiện thời tiết và tuyến đường, nên kết quả cao trên tập test này chưa khẳng định model sẽ hoạt động ổn định tương tự khi gặp ban đêm, mưa hoặc tuyến đường khác.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - **Vòng dừng:** Tôi dừng sau khi hoàn thành **vòng 3 (`round3`, tổng 65 ảnh train)** vì đã đi hết vòng tự chọn của bài lab và nhận thấy mức độ chỉnh sửa pre-label đã bão hòa (0 box chỉnh, 0 box đổi lớp, 0 box xóa) trong khi mAP50 không tăng thêm so với `round1`–`round2`.
  - **Nếu có thêm hai giờ:** (1) Thực hiện **lấy mẫu có mục tiêu (targeted sampling)** bổ sung thêm các khung hình chứa `truck` (đầu kéo, van thân kín, bán tải thùng cao) và `pedestrian` vào tập train để khắc phục tình trạng mất cân bằng lớp (hiện `car` gấp 10 lần `truck` và `pedestrian`); (2) rà soát lại toàn bộ nhãn `round0`–`round3` nhằm loại bỏ nhiễu gán nhãn nhất quán hơn, đồng thời thử nghiệm mở rộng thêm các lớp bị đóng băng (`freeze < 23`) hoặc áp dụng kỹ thuật tăng cường dữ liệu (data augmentation) nhẹ cho các lớp ít mẫu thay vì chỉ train phần đầu phát hiện.