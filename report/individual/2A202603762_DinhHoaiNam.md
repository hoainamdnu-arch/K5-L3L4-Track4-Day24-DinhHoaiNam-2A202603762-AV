# Báo cáo Day 24 · AV · Hợp nhất cảm biến và dự đoán chuyển động

- Họ tên: **Đinh Hoài Nam**.
- MSSV: **2A202603762**. Nhánh chính: **AV**.
- Dữ liệu: FusionNight, mô phỏng 2D 36 s, CPU, không tải dữ liệu ngoài.
- Công cụ hỗ trợ: Codex được dùng để đọc yêu cầu, triển khai TODO/BONUS, chạy thí nghiệm và soạn báo cáo. Phần bảo vệ miệng do học viên thực hiện theo quy định của lớp; báo cáo không thay thế phần này.

- Môi trường: **Python 3.13.13 · NumPy 2.5.4 · pytest 9.2.0**, Windows PowerShell.
- Dấu vân tay `solution.py`: **`00d6f5eebeb1`** (SHA-256 rút gọn do runner ghi).
- HEAD khi chạy `all`: **`4a4051f`**, với lời giải trong working tree; JSON/CSV ghi cùng fingerprint cho A–C và diagnose.
- Commit đóng băng lời giải và chẩn đoán trước reveal: **`728f9b90c76e8e6d1b9b41dc0458499c20dcbfe9`**. Không sửa code sau mốc này.
- Ngày thực hiện: **13/12/2026**, các thời điểm ghi dưới đây theo **UTC+7**.
- Tệp bài nộp đã chuẩn bị trong repo; thao tác push lên fork và nộp LMS chưa được thực hiện trong phiên này.

## Quy trình và cách đọc số liệu

Chỉ thay phần thân giữa các mốc TODO/BONUS trong `src/av/av_lab/solution.py`. Giữ nguyên test, runner, verifier, scaffold, mô phỏng và `src/day24_io.py`. Kiểm tra tự động bằng cách loại phần thân TODO/BONUS khỏi bản gốc và bản nộp cho kết quả hai phần còn lại giống nhau.

Bốn seed tuning sạch dùng cho A/B; bốn seed tuning C có lỗi công khai lần lượt radar bias, camera latency, LiDAR dropout, camera bias, onset 10 s. Bốn seed eval có lỗi ẩn. Mọi dự đoán đã được ghi bằng CLI trước lần chạy đầu tiên. Runner chọn cấu hình trên tuning, sau đó chạy duy nhất cấu hình ấy trên eval. Không dùng nhãn eval để thay thuật toán hay ngưỡng.

Các bảng tổng hợp trong báo cáo lấy **trung bình số học qua bốn seed trong cùng split**, trừ bảng kết luận verifier dùng **trung vị qua bốn seed eval** đúng như `experiments.aggregate`. Mỗi seed đóng góp trọng số bằng nhau; bảng ADE/FDE không gộp tất cả mẫu dự đoán thành một tập. Các tỉ lệ thuộc [0,1], không phải phần trăm. Số hiển thị được làm tròn; JSON/CSV giữ nguyên độ chính xác máy sinh.

Nguồn số liệu: [results.json](../../src/av/results.json), [A.csv](../../src/av/results/A.csv), [B.csv](../../src/av/results/B.csv), [C.csv](../../src/av/results/C.csv), [runs.csv](../../src/av/results/runs.csv).

## Các khối toán đã triển khai

Trạng thái `x=[x,y,vx,vy]`. CV dùng `F[:2,2:]=dt·I`, nhiễu gia tốc giữ hằng trong một bước dùng `Q=σa²·G·Gᵀ` với `G=[dt²/2·I; dt·I]`. Đo cực dùng vị trí/vận tốc tương đối với ego; Jacobian range rate có cả đạo hàm theo vị trí và vận tốc. Bearing và innovation góc luôn được gói vào `[-π,π)`.

Cập nhật dùng `K=solve(S,(P·Hᵀ)ᵀ)ᵀ`, `S=H·P·Hᵀ+R`, dạng Joseph `P⁺=(I−KH)P(I−KH)ᵀ+KRKᵀ`, rồi đối xứng hóa. Không nghịch đảo ma trận trong cập nhật hoặc phép tính NIS. NEES được bộ chấm khóa tính với ground truth; không dùng NEES làm đầu vào chẩn đoán.

`gate_and_associate` loại cạnh không hữu hạn hoặc vượt cổng χ² **trước** Hungarian. Giá phạt lớn hơn tổng chi phí hợp lệ giúp ưu tiên số cặp hợp lệ tối đa rồi giảm tổng chi phí. Hàng/cột của cặp bị loại đều trở thành chưa ghép; có xử lý ma trận rỗng và không vuông.

## A · Lag của bộ đệm và độ tươi

**Dự đoán ghi lúc 2026-12-13T01:35:45.671958+07:00** (UTC+7), SHA `383ba6c54d0c`:

> Trên tuning sạch, dùng timestamp với lag khoảng 0,10–0,15 s sẽ giảm số đo bỏ và RMSE vị trí so với lag 0; lag quá lớn làm track kém tươi, nên RMSE có thể tăng trở lại. Với ego 11 m/s, lệch 0,10 s tương ứng dịch chuyển 1,1 m nếu coi vật đứng yên.

Runner chọn cấu hình có RMSE vị trí trung bình tuning nhỏ nhất. Bảng dưới dùng cùng bốn seed tuning sạch, cùng EKF, chỉ thay nguồn thời gian và lag. `n_late` là **số detection** bị bỏ, không phải số scan; NIS/dof và các tỉ lệ đều không có đơn vị.

| Nguồn giờ | Lag (s) | RMSE vị trí (m) | NIS/dof | NIS trong dải | HOTA | Detection bỏ/seed |
| --- | --- | --- | --- | --- | --- | --- |
| stamp | 0.0000 | 0.7319 | 1.0446 | 0.9621 | 0.6764 | 0.0000 |
| stamp | 0.0500 | 0.7386 | 1.0441 | 0.9619 | 0.6718 | 0.0000 |
| stamp | 0.1000 | 0.7128 | 0.9842 | 0.9619 | 0.6750 | 0.0000 |
| stamp | 0.1500 | 0.7199 | 0.9847 | 0.9619 | 0.6690 | 0.0000 |
| stamp | 0.2500 | 0.7325 | 0.9850 | 0.9617 | 0.6576 | 0.0000 |
| stamp | 0.4000 | 0.7457 | 0.9859 | 0.9618 | 0.6356 | 0.0000 |
| arrival | 0.1500 | 0.7630 | 1.0688 | 0.9618 | 0.6252 | 0.0000 |

**Eval tại timestamp, lag 0,10 s** (cấu hình cố định từ tuning):

| Seed | RMSE vị trí (m) | NIS/dof | NIS trong dải | HOTA | Detection bỏ |
| --- | --- | --- | --- | --- | --- |
| 9809036453298846425 | 0.6621 | 1.0720 | 0.9599 | 0.6938 | 0 |
| 15267898912408281634 | 0.6357 | 1.0257 | 0.9592 | 0.7182 | 0 |
| 6282997896040996516 | 0.6043 | 0.9899 | 0.9474 | 0.6665 | 0 |
| 1054444903750434066 | 0.4875 | 1.0537 | 0.9562 | 0.7225 | 0 |

Trung bình eval: RMSE **0.5974 m**, NIS/dof **1.0353**, HOTA **0.7003**.

Dự đoán về RMSE và đánh đổi độ tươi được hỗ trợ một phần: tuning có RMSE 0,7128 m tại lag 0,10 s, so với 0,7319 m tại lag 0 và 0,7457 m tại lag 0,40 s. So với dùng giờ đến (0,7630 m), cấu hình chọn giảm RMSE khoảng 6,58%. Tuy nhiên, **dự đoán lag sẽ giảm số đo bị bỏ không được xác nhận**: `n_late=0` ở mọi cấu hình, cả lag 0. Runner gom các scan đã sẵn sàng trong từng bước 0,05 s rồi sắp timestamp; với các luồng đo thực tế của MSSV này không phát sinh cập nhật lùi thời gian. Vì vậy không quy cải thiện RMSE ở đây cho giảm detection bị bỏ. Điểm tốt nhất của lưới là 0,10 s nhưng không có một điểm gãy của `n_late`. HOTA tuning cao nhất ở lag 0 (0,6764), hơi cao hơn lag chọn (0,6750): lựa chọn tối ưu theo RMSE không đồng nghĩa tối ưu mọi metric.

Phép tính minh họa, giả định ego đi thẳng 11 m/s và mục tiêu đứng yên: `|Δx|≈v·Δt`. Với 0,05/0,10/0,15/0,40 s, độ lệch tương ứng 0,55/1,10/1,65/4,40 m. Với mục tiêu chuyển động, phải dùng **vận tốc tương đối** khi xét sai lệch của phép đo; con số 1,10 m không phải RMSE đo được.

Radar có trễ danh định 0,05 s, camera 0,08 s, LiDAR 0,10 s. Khi lag 0, radar của thời điểm mới có thể được xử lý trước LiDAR mang timestamp cũ; EKF không lùi thời gian nên bỏ số đo cũ. Có jitter và lấy mẫu 20 Hz nên điểm gãy thực nghiệm không chỉ bằng hiệu trễ danh định 0,05 s. Đệm dài giúp sắp xếp lại nhưng đầu ra hiện tại phải ngoại suy xa hơn từ trạng thái cũ, nhất là khi xe cơ động; đây là đánh đổi với độ tươi.

## B · Dự đoán quỹ đạo và quyết định cảnh báo

**Dự đoán ghi lúc 2026-12-13T01:35:47.118277+07:00** (UTC+7), SHA `58088d63502d`:

> Trên tuning sạch với lag đã chọn ở A, đa mode bám làn dự kiến giảm FDE tại 6 s so với CV khi xe đổi làn hoặc đường cong; CTRV có thể nhạy với hướng vận tốc nhiễu. Ngưỡng p* thấp giúp giảm bỏ sót nhưng tăng báo giả theo chi phí 4 lần bỏ sót cộng báo giả; minFDE thấp chưa chứng minh xác suất đã hiệu chỉnh.

CV ngoại suy tuyến tính. CTRV ước lượng tốc độ quay từ thay đổi hướng vận tốc trong cửa sổ 1 s, loại lịch sử quá ngắn hoặc tốc độ dưới 1 m/s, và tích phân điểm giữa bước tối đa 0,05 s với tốc độ quay suy giảm theo `τ=3 s`. Đa mode chiếu Frenet lên đường, đi dọc với vận tốc hiện tại, rồi dùng smoothstep bậc 5 tới tâm làn hiện tại/trái/phải. Làn không tồn tại có xác suất 0. Prior `(0,8;0,1;0,1)` nhân likelihood của vận tốc ngang với các trung bình `0,+0,6,−0,6 m/s`, độ lệch chuẩn 0,4 m/s, rồi chuẩn hóa trong miền log để tránh underflow.

ADE là trung bình khoảng cách trên đủ 12 thời điểm 0,5…6 s của **mode xác suất lớn nhất**. FDE đo tại đúng 1, 3, 6 s. Miss là tỉ lệ `FDE@6 s>2 m`. minFDE lấy mode có điểm cuối gần ground truth nhất, còn `brier-minFDE=minFDE+(1−p_best)²`. Mọi mô hình dùng cùng đầu vào track và lag đã chốt ở A, không sửa lỗi C trước B.

| Split | Mô hình | ADE (m) | FDE1 (m) | FDE3 (m) | FDE6 (m) | Miss | minFDE6 (m) | brier-minFDE6 | Tổng mẫu |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tuning | cv | 1.5120 | 0.7081 | 1.3987 | 2.5462 | 0.3467 | 2.5462 | 2.5462 | 869 |
| tuning | ctrv | 2.5090 | 0.7725 | 2.1286 | 5.0058 | 0.5996 | 5.0058 | 5.0058 | 869 |
| tuning | multi | 0.8620 | 0.4731 | 0.8233 | 1.3418 | 0.2306 | 0.8221 | 1.0081 | 869 |
| eval | cv | 1.2368 | 0.6030 | 1.1364 | 2.0700 | 0.3423 | 2.0700 | 2.0700 | 883 |
| eval | ctrv | 2.2532 | 0.6714 | 1.8772 | 4.5938 | 0.6048 | 4.5938 | 4.5938 | 883 |
| eval | multi | 0.7357 | 0.3939 | 0.6784 | 1.1991 | 0.1839 | 0.8139 | 0.9565 | 883 |

Runner chọn mô hình theo **FDE@6 s trung bình tuning**, không theo ADE. Ngưỡng cảnh báo của đa mode được chọn riêng theo chi phí `4·bỏ sót+báo giả`, với quy tắc hòa chọn p* nhỏ nhất. Chi phí này đếm số lần phát báo giả, mỗi thời điểm chỉ đếm một lần dù có nhiều track; không phải số đợt phanh độc lập.

| p* (tuning) | Seed cảnh báo đúng /4 | Seed bỏ sót /4 | Báo giả/seed | Báo giả/phút | Chi phí/seed | Lead TB khi đúng (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0500 | 4 | 0 | 10.2500 | 17.0833 | 10.2500 | 1.2375 |
| 0.1000 | 4 | 0 | 3.2500 | 5.4167 | 3.2500 | 0.2375 |
| 0.2000 | 4 | 0 | 2.7500 | 4.5833 | 2.7500 | 0.1125 |
| 0.3000 | 4 | 0 | 2.7500 | 4.5833 | 2.7500 | 0.1125 |
| 0.5000 | 3 | 1 | 2.0000 | 3.3333 | 3.0000 | 0.1333 |

**Eval đa mode tại p*=0,20**, lag 0,10 s:

| Seed | ADE (m) | FDE6 (m) | Miss | Cảnh báo đúng | Lead (s) | Báo giả | Chi phí |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 9809036453298846425 | 0.8458 | 1.3219 | 0.2150 | True | 0.1500 | 0 | 0.0000 |
| 15267898912408281634 | 0.6910 | 1.1364 | 0.1593 | True | 0.2000 | 2 | 2.0000 |
| 6282997896040996516 | 0.7215 | 1.1744 | 0.1843 | True | 0.1000 | 8 | 8.0000 |
| 1054444903750434066 | 0.6845 | 1.1637 | 0.1770 | True | 0.1000 | 2 | 2.0000 |

Trên tuning sạch, đa mode có FDE6 trung bình **1,3418 m**, thấp hơn CV **2,5462 m** và CTRV **5,0058 m**, phù hợp dự đoán ban đầu trong điều kiện này. Trên eval có lỗi ẩn, tại cùng lag, đa mode cũng có ADE/FDE6 thấp hơn hai mốc còn lại (ADE 0,7357 m, FDE6 1,1991 m); đây là kết quả báo sau khi lựa chọn đã cố định. CTRV có thể khuếch đại nhiễu hướng và giả định quay kéo dài không khớp đổi làn; đây là giải thích cơ chế, chưa có thí nghiệm tách riêng từng nguyên nhân.

Ngưỡng chọn **0,20 trùng mốc 0,20**, nên chi phí tại hai giá trị là một: tuning **2,75/seed**, không có mức cải thiện để tuyên bố. Ngưỡng 0,30 hòa chi phí 2,75; runner chọn 0,20 theo quy tắc hòa. Ngưỡng 0,05 không bỏ sót nhưng có 10,25 báo giả/seed, còn 0,50 chỉ có 2 báo giả/seed nhưng bỏ sót 1/4 seed và chi phí tăng lên 3,00. Xu hướng đánh đổi trong dự đoán được xác nhận ở hai đầu này. Eval tại p*=0,20 cảnh báo đúng **4/4 seed**, có **3,00 báo giả/seed**, tương ứng **5,00/phút**, chi phí **3,00/seed**, lead trung bình **0,1375 s**: bắt được sự kiện nhưng thời gian báo trước ngắn. Không quét p* khác trên eval để chọn lại.

Trên eval, minFDE6 đa mode **0,8139 m** thấp hơn FDE6 mode xác suất lớn nhất **1,1991 m**, cho thấy có quỹ đạo khả dĩ gần đúng nhưng chưa luôn được gán xác suất cao nhất. brier-minFDE6 **0,9565** lớn hơn minFDE6 trung bình **0,1427** do phần phạt xác suất. ADE tổng hợp đo độ gần hình học trên cả tương lai; chi phí cảnh báo phụ thuộc xác suất vượt ngưỡng, TTC, thời điểm và báo giả. Vì vậy ADE thấp không tự suy ra phanh tốt hơn trong mọi điều kiện.

Luật cảnh báo xét mode có `p≥p*`, tâm xe qua vạch làn ego trong 3 s và TTC tới vị trí xâm nhập dưới 3 s. Xe đã trong làn ego bị loại. Cảnh báo đúng phải thuộc track của xe cắt làn trong cửa sổ 3,5 s trước khi xâm nhập, kể cả đúng thời điểm xâm nhập. Do đó quỹ đạo gần ground truth ở 6 s chưa đủ đảm bảo cảnh báo đúng lúc.

Ba mode là các giả thuyết viết tay. Chuẩn hóa tổng xác suất về 1 không chứng minh hiệu chỉnh xác suất. Chưa có reliability diagram, kiểm định calibration hay học prior từ dữ liệu độc lập; không diễn giải `p=0,2` như xác suất sự kiện cắt làn đúng 20%. minFDE dùng oracle chọn mode và tăng số mode có thể giảm điểm này; chỉ so trong cùng quy ước ba mode và horizon. Độ phạt brier-minFDE còn phản ánh xác suất của mode oracle, nhưng riêng nó không xác nhận calibration.

## C · Chẩn đoán trước, mở nhãn sau

**Dự đoán ghi lúc 2026-12-13T01:35:49.117750+07:00** (UTC+7), SHA `4d8aa8302abe`:

> Trên tuning lỗi công khai, dropout tạo khoảng trống timestamp lớn hơn 1 s; bias tạo trung bình innovation bỏ-một-cảm-biến khác 0 và giảm độ trắng; latency tạo innovation đồng biến với đạo hàm theo thời gian của phép đo. Ước lượng offset bằng quét NIS dự kiến cải thiện RMSE sau bù, còn dropout bị giới hạn bởi coast 1,5 s. Chốt phương pháp trên tuning trước khi xem nhãn eval.

`diagnose` chỉ nhận luồng đo và innovation bỏ-một-cảm-biến; không nhận ground truth, seed hay tên split. Với `nn=nu/sd`, `gn=g/sd`, dùng tổng tích lũy ngược quét onset: `GLR_bias=||Σnn||²/n`; `GLR_latency=(Σgn·nn)²/Σ||gn||²`, chỉ giữ `0,1<τ̂<1 s`. Chia thống kê cho ngưỡng χ² mức `1−10⁻⁵`, rồi giữ score>1. Mỗi phía hậu onset cần ít nhất 30 dòng, điểm quét cách đầu/cuối dữ liệu ít nhất 1 s. Đây là ngưỡng thực dụng; dữ liệu ghép track có tương quan nên không diễn giải mức χ² này thành xác suất báo giả toàn hệ thống.

Khoảng trống timestamp >1 s là bằng chứng trực tiếp dropout, được ưu tiên trước các giả thuyết từ residual. Bias thường ước lượng trung bình có trọng số nghịch phương sai; camera dùng hồi quy range theo range dự đoán để ước lượng scale và giữ bearing bias cộng. Latency có thể tinh chỉnh bằng `estimate_time_offset`: chạy lại cảm biến thụ động trên lưới `0:0,05:0,60 s`, cực tiểu **trung bình NIS/dof**, rồi nội suy parabol ba điểm quanh cực tiểu nếu độ cong dương. Đây là đoạn code chọn τ̂, không dùng nhãn eval.

Scaffold giữ tối đa ba ứng viên bias/latency, chạy bù từng ứng viên và chọn fit của số đo. Vì vậy `diagnosis` và `applied` có thể khác nhau. Cấu hình `refine_tau` được chọn theo RMSE tuning. Bảng eval giữ cả hai thông tin; độ đúng chẩn đoán tính theo `diagnosis` trước bù.

| refine_tau (tuning) | RMSE trước (m) | RMSE sau (m) | NIS/dof trước | NIS/dof sau | MOTA trước | MOTA sau | Chẩn đoán đúng /4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| False | 0.9516 | 0.7466 | 1.0120 | 1.0032 | 0.6037 | 0.7666 | 4 |
| True | 0.9516 | 0.7472 | 1.0120 | 0.9999 | 0.6037 | 0.7728 | 4 |

Chọn **refine_tau=False** vì RMSE trung bình tuning nhỏ hơn; độ đúng loại lỗi là 4/4 ở cả hai cấu hình. Camera bias tuning có onset ước lượng **21,65 s**, trễ **11,65 s** so với onset công khai 10 s: phát hiện đúng loại lỗi không đồng nghĩa định vị đúng lúc bắt đầu. Với radar bias, onset 10,00 s; camera latency 9,95 s; dropout 9,90 s. Việc nội suy offset có thể tìm nghiệm NIS nhỏ hơn nhưng không bảo đảm giảm RMSE tracking; không bật refine chỉ vì đó là thuật toán tinh chỉnh.

**Bằng chứng thứ tự:** dự đoán C lúc `2026-12-13T01:35:49.117750+07:00`; chạy C lúc `2026-12-13T01:43:52.565932+07:00`; diagnose lúc **`2026-12-13T01:43:52.708837+07:00`**; commit **`728f9b90c76e8e6d1b9b41dc0458499c20dcbfe9`**; reveal lúc **`2026-12-13T01:46:32.357228+07:00`**. Nhật ký reveal ghi chính commit này. Fingerprint lời giải ở cả diagnose/reveal là `00d6f5eebeb1`. Nhãn dưới đây chỉ đọc sau commit và không dùng để sửa code.

| Seed eval | Nhãn sau reveal | Onset thật (s) | Chẩn đoán đã khóa | Onset đoán (s) | Đúng sensor/type | Sai số onset (s) | Ước lượng τ (s) hoặc bias | Sửa được áp dụng |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9809036453298846425 | lidar / latency | 11.5400 | lidar / latency | 11.7000 | True | 0.1600 | 0.3997 | lidar / latency |
| 15267898912408281634 | camera / latency | 10.9100 | camera / latency | 9.4500 | True | 1.4600 | 0.3790 | camera / latency |
| 6282997896040996516 | lidar / bias | 8.2800 | radar / bias | 9.4000 | False | — | bias=[-1.6869, 0.01, -0.1253] | lidar / bias |
| 1054444903750434066 | lidar / latency | 11.3100 | lidar / latency | 11.3000 | True | 0.0100 | 0.4301 | lidar / latency |

| Seed eval | RMSE trước (m) | RMSE sau (m) | NIS/dof trước | NIS/dof sau | MOTA trước | MOTA sau |
| --- | --- | --- | --- | --- | --- | --- |
| 9809036453298846425 | 0.6621 | 0.7493 | 1.0720 | 0.9479 | 0.8155 | 0.8029 |
| 15267898912408281634 | 0.6357 | 0.7093 | 1.0257 | 1.0148 | 0.9113 | 0.8429 |
| 6282997896040996516 | 0.6043 | 0.6242 | 0.9899 | 0.9899 | 0.6073 | 0.8285 |
| 1054444903750434066 | 0.4875 | 0.6465 | 1.0537 | 0.9643 | 0.7597 | 0.8723 |

Độ đúng sensor/type trên eval là **3/4=0,75**, vừa đạt ngưỡng. Ba trường hợp đúng có sai số onset **0,16; 1,46; 0,01 s**. Camera latency bị báo sớm 1,46 s, nên không diễn giải GLR này như bộ dò online có độ trễ luôn nhỏ. Seed `6282997896040996516` thực sự bị **LiDAR bias** nhưng chẩn đoán đứng đầu là **radar bias**. Khi bỏ radar khỏi tracker, LiDAR lỗi vẫn có thể kéo track làm residual radar có vẻ lệch: leave-one-out không bảo đảm các nguồn dựng tham chiếu đều lành. Đây là cơ chế khả dĩ cho chẩn đoán nhầm, chưa được xác nhận bằng ablation. Pipeline thử các ứng viên lại áp dụng LiDAR bias, nên MOTA tăng từ 0,6073 lên 0,8285; điều đó **không biến chẩn đoán đã khóa thành đúng**.

Trung bình qua bốn seed eval, NIS/dof giảm **1.0353→0.9792** và MOTA tăng **0.7735→0.8367**, nhưng RMSE vị trí tăng **0.5974→0.6823 m**. Thực tế RMSE tăng trên **cả bốn seed**, nên dự đoán C rằng bù sẽ cải thiện RMSE **không được xác nhận trên eval**. MOTA giảm ở hai seed đầu và tăng ở hai seed sau. Các ước lượng latency 0,3997/0,3790/0,4301 s đều thấp hơn độ trễ thật tương ứng 0,45/0,50/0,45 s; cùng sai lệch onset và mô hình đạo hàm tuyến tính, chúng là những nguồn sai số có thể có. Vì `refine_tau=False`, trường `tau_hat` trong CSV là trống; τ thực dùng nằm ở `diagnosis.estimate`. Không diễn giải ô trống là đã không bù latency.

Fit dựa vào độ khớp số đo, không tối ưu trực tiếp RMSE hay MOTA; hơn nữa RMSE chấm trên những track ghép được, còn MOTA phạt cả bỏ sót/báo giả/đổi ID. Hai metric có thể đổi theo hai hướng. Kết quả này là bằng chứng cần xem cả hai, không chọn lại phương pháp trên eval sau khi biết nhãn.

NIS của các phép đo được chấp nhận không phải mẫu χ² chưa chọn lọc: gating cắt đuôi lớn, ghép gần nhất thiên về residual nhỏ, R được nới cho đêm mưa và số liệu runner còn gộp cập nhật theo frame. Vì thế NIS/dof thấp không tự động chứng minh Joseph/Jacobian sai. Một bias được tracker hấp thụ cũng có thể làm NIS thấp trong khi sai số trạng thái còn lớn. Cần xét đồng thời RMSE, NEES, mất track và innovation bỏ-một-cảm-biến.

`innovation_whiteness` trừ trung bình và tính `rho[k]=Σe_t e_(t+k)/Σe_t²`, biên `±1,96/√N`, không trắng khi ít nhất 20% số lag vượt biên. Chẩn đoán GLR dùng innovation chuẩn hóa bỏ-một-cảm-biến và dấu theo thời gian, không trực tiếp dùng cờ `white` để ra quyết định. Test độ trắng xác nhận chuỗi trắng được chấp nhận và AR(1) bị loại. Muốn áp dụng cho dữ liệu chẩn đoán phải tách đúng một track và một thành phần theo thời gian; nối residual của nhiều track sẽ làm phép kiểm khó diễn giải.

Dropout không có số đo để bù. `fix_from` không tạo sửa cho dropout; tracker dựa vào hai cảm biến còn lại, coast tối đa 1,5 s và gating khi tái xuất hiện. Nếu không có cập nhật đủ lâu hoặc mục tiêu cơ động, sai số/hiệp phương sai tăng, có thể mất track và đổi ID. Không thể khôi phục thông tin đã mất bằng một offset/bias. Bộ dò khoảng trống hiện tại cũng không nhận ra đầy đủ dropout kéo dài tới cuối bản ghi vì cần timestamp sau khoảng trống.

Bốn seed eval lần này không có dropout. Nhận xét thực nghiệm về dropout dựa trên seed tuning công khai: RMSE trước/sau bằng nhau **0,6381 m** vì pipeline không bù loại lỗi này. Không có bằng chứng eval ở bài nộp này để khẳng định hiệu quả đối với dropout nói chung.

## Bonus · Bằng chứng kiểm tra

Cả `ci_fuse`, `oosm_reprocess`, `cusum` đều được triển khai và qua test, không bị skip. Các ví dụ dưới là **phép kiểm nhỏ xác định**, không phải kết quả eval FusionNight và không thay đổi pipeline A–C.

| Hàm | Đầu vào / điều kiện | Kết quả chạy |
|---|---|---|
| Covariance intersection | `xa=[0,0]`, `Pa=diag(1,4)`, `xb=[1,1]`, `Pb=diag(4,1)`, lưới 101 trọng số | `ω=0,5`, `x=[0.2, 0.8]`, `P=diag(1.6, 1.6)`, `trace(P)=3,2` |
| Xử lý số đo tới muộn | Lịch sử `0,10;0,20;0,30 s`, chèn scan `0,15 s` | Thứ tự cập nhật `0,10;0,15;0,20;0,30 s`; số cập nhật trong snapshot trước mỗi bước là `0;1;2;3`; lịch sử đầu vào giữ nguyên |
| CUSUM | 50 mẫu 1 rồi 20 mẫu 3, `nu=1,5`, `h=4,5` | Báo ở chỉ số **53** (đánh số từ 0), mẫu thứ tư sau đổi mức; `g=6`; 100 mẫu 1 không báo |

CI giải các hệ thông tin trên lưới, chọn trace hiệp phương sai nhỏ nhất khi không biết tương quan chéo. Với ví dụ trên, giả định độc lập cho `P_KF=diag(0,8;0,8)`; CI bảo thủ hơn. Không tuyên bố CI luôn có trace lớn hơn từng nguồn: ở đây trace 3,2 thấp hơn trace 5 của mỗi nguồn nhưng vẫn cao hơn trace 1,6 của cách gộp độc lập.

OOSM sao sâu snapshot ngay trước vị trí chèn và chạy lại mọi scan sau đó, tạo lại snapshot; scan ngoài đoạn lịch sử hợp lệ bị từ chối. Đây là đánh đổi bộ nhớ/CPU để giảm việc bỏ số đo. Chưa đo chi phí thời gian/bộ nhớ hay cải thiện RMSE trên toàn bộ FusionNight nên không gán mức cải thiện tracking cho bonus này.

CUSUM tích lũy sai lệch dương kéo dài; ví dụ bước nhảy cho thấy cơ chế và độ trễ bốn mẫu, không chứng minh ưu thế trên lỗi trôi thực tế. TN C hiện dùng GLR theo yêu cầu chính; không tuyên bố CUSUM đã được tích hợp để nâng độ đúng chẩn đoán.

## Ghi chú đọc thêm · Dự đoán học sâu

MTR mã hóa lịch sử vị trí/hướng/vận tốc của các tác nhân và bản đồ dạng polyline. Local attention tạo ngữ cảnh; các cặp truy vấn ý định và tìm kiếm tinh chỉnh nhiều quỹ đạo. Nhánh dự đoán tương lai dày cho tác nhân khác đưa tương tác tương lai vào ngữ cảnh. Đây là mô tả từ [Shi và cộng sự, MTR, mục 3](https://arxiv.org/html/2209.13508v2); không triển khai hay benchmark MTR trong bài này.

Đề xuất riêng cho FusionNight: khi xe tải che xe bên cạnh, lịch sử nhiều tác nhân và hình học làn có thể giúp phân biệt giữ làn với cắt làn. Đây là giả thuyết cần kiểm tra. Nếu đánh giá mô hình học, cần dữ liệu train/validation độc lập và giữ cùng ba mode, horizon 6 s; báo ADE/FDE/minFDE, brier-minFDE và chi phí `4·bỏ sót+báo giả`, lead time, calibration. Không suy từ kết quả của bài báo sang mức cải thiện định lượng trong mô phỏng này.

## Giới hạn và tái lập

1. **Nhiễu và mô hình cảm biến.** `scaffold.NOISE_TUNED` dùng độ lệch chuẩn theo tầm đo, nới cho đêm mưa; radar có dạng `1,1·[0,25+0,004r;0,0275;0,12]` theo đơn vị m/rad/m/s. Đây là mô hình nhiễu trong mô phỏng, không bao phủ đa đường, ghost target, tương quan theo thời gian, lệch ngoại chuẩn, dị phương sai phụ thuộc góc/phản xạ của radar thật. Không dùng các số này như đặc tả hay bảo đảm an toàn ngoài thực tế.
2. **Mô hình chuyển động và xác suất.** CV không biểu diễn gia tốc có chủ đích; CTRV suy giảm có thể nhạy với vận tốc nhiễu; đa mode chỉ có ba đích tâm làn và không học tương tác. Chưa hiệu chỉnh prior/likelihood trên dữ liệu độc lập. ADE và chi phí cảnh báo đánh giá những khía cạnh khác nhau.
3. **Dữ liệu và phát hiện lỗi.** Bốn seed mỗi split, một kịch bản và số loại lỗi hữu hạn chưa đủ để khái quát. GLR hậu nghiệm cần đủ mẫu sau onset, có thiên lệch do gating, có thể nhầm bias với latency khi đạo hàm gần hằng; onset không phải thời điểm báo động online. Bộ dò dropout cần mẫu trước/sau khoảng trống. Chưa đánh giá nhiều lỗi đồng thời hoặc dữ liệu thật.

Môi trường dùng Python 3.13.13, NumPy 2.5.4, pytest 9.2.0. Venv được tạo bằng `python -m venv .venv --system-site-packages` để dùng dependency có sẵn và chạy offline. Môi trường máy có plugin pytest ngoài lab bị thiếu `requests_toolbelt`; đặt `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` để chỉ chạy test lab, không chỉnh test hay verifier. Một test bỏ qua cần repo nguồn ngoài qua `TRACK4_SIM`; các test TODO và bonus đều thực thi.

Chạy từ `src/av/` trên PowerShell để kiểm tra bản nộp đã reveal:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.\.venv\Scripts\python.exe -X utf8 run_lab.py check --mssv 2A202603762
.\.venv\Scripts\python.exe -X utf8 verify.py --mssv 2A202603762 --rerun
```

Nếu tạo môi trường mới hoàn toàn, cài `requirements.txt` theo README trước các lệnh trên. `--rerun` kiểm lại A–C và diagnose bằng code đã nộp; không sửa CSV/JSON, dự đoán hoặc chẩn đoán sau reveal. Lịch sử chạy và commit chẩn đoán trước reveal phải được giữ trong Git.

Các chỉ số dưới theo đúng cách tổng hợp của verifier: trung vị eval của C sau bù cho tracking, trung vị eval của B cho FDE6, và tỉ lệ đúng chẩn đoán qua bốn seed. Chúng khác trung bình trong các bảng phân tích bên trên.

| Metric | Giá trị | Ngưỡng lab |
| --- | --- | --- |
| RMSE vị trí (m) | 0.6779 | ≤ 0,894 |
| MOTA | 0.8357 | ≥ 0,677 |
| HOTA | 0.6848 | ≥ 0,560 |
| IDF1 | 0.8924 | ≥ 0,703 |
| NIS/dof | 0.9771 | [0,6; 1,6] |
| NIS trong dải | 0.9584 | ≥ 0,762 |
| NEES trong dải | 0.6975 | ≥ 0,540 |
| FDE6 (m) | 1.1691 | ≤ 1,775 |
| Độ đúng chẩn đoán | 0.7500 | ≥ 0,75 |

**Verifier `--rerun`: 60/60 mục PASS, mã thoát 0; không có FAIL hoặc WARN.** A, B, C tái lập trong dung sai tuyệt đối `1e-4`; chẩn đoán chạy lại không dùng ground truth và khớp bản đã lưu. Bộ test do verifier gọi: **30 passed, 1 skipped**; test bị skip là đối chiếu metric với repo nguồn ngoài `TRACK4_SIM`, không phải bonus.

Đầu ra kiểm chứng đầy đủ: [2A202603762_verification.txt](2A202603762_verification.txt). Kết quả qua kiểm tra tự động không thay cho chấm báo cáo, bảo vệ miệng hoặc thao tác nộp LMS.
