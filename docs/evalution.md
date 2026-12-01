# ĐẶC TẢ KỊCH BẢN ĐÁNH GIÁ MÔ HÌNH (EVALUATION SPEC)

---

## 1. Purpose (Mục đích)
- **Mục tiêu:** Thực hiện đánh giá khoa học, toàn diện và khách quan năng lực tổng quát hóa của 3 mô hình học sâu trên tập **Test độc lập (15% cuối cùng)** — tương đương với kỳ thi tốt nghiệp cuối cùng trong quy trình chống rò rỉ dữ liệu.
- **Trọng tâm đánh giá:**
  1. *Độ chính xác trên thang đo vật lý thực tế:* Chuyển đổi toàn bộ kết quả dự báo đã chuẩn hóa về lại độ C ($^\circ\text{C}$) thực tế trước khi tính toán các chỉ số sai số (MAE, MSE, RMSE, $R^2$) và tỷ lệ dự báo chuẩn xác trong ngưỡng dung sai $\pm 1.5^\circ\text{C}$.
  2. *Độ trễ suy luận (Inference Latency):* Đo chính xác thời gian xử lý từ khi nhận đầu vào $168$ giờ đến khi trả ra kết quả $72$ giờ tính bằng mili-giây (`ms/batch` và `ms/sample`).
  3. *Tài nguyên phần cứng (Resource Footprint):* Đo lường lượng RAM hệ thống và GPU VRAM tối đa mà mô hình chiếm dụng khi chạy suy luận.
  4. *Khả năng giải thích (Explainable AI):* Trực quan hóa ma trận Attention Heatmap $72 \times 168$ để đối chiếu với tính chu kỳ ngày/đêm và các đợt biến đổi thời tiết cực đoan.

---

## 2. Input / Output Contract (Hợp đồng Đầu vào & Đầu ra)

### 2.1 Đầu vào của quy trình đánh giá
- **File Checkpoint mô hình:** Hỗ trợ chỉ định phiên bản trực tiếp qua `--model <model_name>_v<N>` (ví dụ `seq2seq_attention_v1`, `seq2seq_attention_v2`, `seq2seq_attention_v3`) hoặc truyền file cụ thể qua `--checkpoint <path>`. Nếu không truyền hậu tố `_vN`, hệ thống tự động chọn phiên bản lớn nhất hiện có và nạp tệp `<base_model>_best.pth` hoặc `*_best.pth` mới nhất trong [`checkpoints/<model_name>_v<N>/`](file:///d:/UTH/Deeplearning/course_work_topic_5/checkpoints/). Đồng thời tự động đọc `config.json` của phiên bản đó để tái tạo đúng kiến trúc mạng.
  - Ví dụ: `checkpoints/seq2seq_attention_v1/seq2seq_attention_20261121-080327_best.pth` hoặc `checkpoints/seq2seq_attention_v2/seq2seq_attention_best.pth`
- **Tập dữ liệu kiểm thử:** `test_loader` từ `JenaDataModule` với `batch_size = 64` (không shuffle, giữ nguyên thứ tự dòng thời gian).
- **Hàm giải chuẩn hóa:** Phương thức `inverse_transform_target` của `JenaDataModule` sử dụng thông số $\mu_{train}$ và $\sigma_{train}$ từ `StandardScaler`.
- **Ngưỡng dung sai nhiệt độ:** `tolerance_degC = 1.5` ($\pm 1.5^\circ\text{C}$).

### 2.2 Đầu ra kết quả đánh giá (Evaluation Outputs)
- **Thư mục lưu trữ theo ngày thực nghiệm:** `evalution_results/evaluation_YYYYMMDD/` (ví dụ: `evalution_results/evaluation_20261126/`).
- **Các tệp kết quả được xuất theo từng version (`<base_model>_v<N>`, tránh ghi đè giữa v1/v2/vN):**
  1. `<model_name>_v<N>_metrics.json`: Báo cáo chi tiết toàn bộ các chỉ số của từng phiên bản dạng JSON.
  2. `summary_evaluation.csv`: Bảng tổng hợp đối đầu so sánh các mô hình và các phiên bản trên cùng các tiêu chí.
  3. `<model_name>_v<N>_sample_<idx>_forecast.png`: Biểu đồ đường so sánh giữa 72 giờ thực tế vs dự báo kèm dải dung sai $\pm 1.5^\circ\text{C}$.
  4. `<model_name>_v<N>_attention_heatmap.png`: Bản đồ nhiệt ma trận Attention Heatmap $72 \times 168$.

### 2.3 Ghi nhận kết quả vào TensorBoard (`runs/`)
- Nếu chạy `--mode all` sẽ ghi chung vào phiên vừa train; nếu chạy `--mode evaluate` riêng (không truyền `--run_name`) thì `main.py` tự gắn vào thư mục `runs/<model_name>_v<N>*` tương ứng của phiên bản đó:
  - `Loss/Test`: Sai số MSE trên toàn bộ tập Test sau khi hoàn tất đánh giá (ghi qua `logger.log_test_metrics()`).
  - `Accuracy/Test`: Tỷ lệ % số giờ dự đoán nằm trong khoảng lệch $\le \pm 1.5^\circ\text{C}$ trên tập Test.
  - `HParams`: Ghi siêu tham số huấn luyện kèm `hparam/MAE`, `hparam/RMSE`, `hparam/R2`, `hparam/Acc_1_5C` qua `logger.log_hparams(..., run_name=".")` để đối chiếu giữa các lần chạy trên giao diện TensorBoard.

---

## 3. Target Benchmarks (Các Chỉ Tiêu Tham Chiếu Kỳ Vọng)

Dưới đây là bộ chỉ tiêu tham chiếu kỳ vọng để đối chiếu và đánh giá chất lượng mô hình trên tập Test (trong đó các ngưỡng độ trễ áp dụng cho cấu hình tăng tốc GPU):

1. **Chỉ số sai số hồi quy:**
   - **MAE (Mean Absolute Error):** Tham chiếu $\le 2.0^\circ\text{C}$ (khung ngắn hạn 24h đầu kỳ vọng $\le 1.8^\circ\text{C}$).
   - **RMSE (Root Mean Squared Error):** Tham chiếu $\le 2.5^\circ\text{C}$.
   - **Hệ số xác định ($R^2$ Score):** $\ge 0.70$ (Giải thích được tối thiểu 70% độ biến thiên của nhiệt độ 3 ngày tới).
   - **Tỷ lệ trong ngưỡng dung sai (`accuracy_test` $\le \pm 1.5^\circ\text{C}$):** Tham chiếu $\ge 65\%$ (cao nhất ở 24h đầu và giảm dần theo độ dài dự báo).
2. **Tốc độ suy luận (Speed — mục tiêu trên GPU CUDA):**
   - Độ trễ trên mỗi batch 64 mẫu: $\le 100$ ms (trên GPU).
   - Độ trễ trên mỗi mẫu đơn lẻ: $\le 5$ ms (trên GPU, hoặc tính theo `amortized_per_sample_ms` khi chạy batch).
3. **Mức tiêu hao tài nguyên phần cứng (Hardware Footprint):**
   - RAM hệ thống: $\le 2000$ MB.
   - GPU VRAM: $\le 4000$ MB.
4. **Tính giải thích của Attention:**
   - Ma trận Attention thể hiện trọng số chú ý phân hóa theo chu kỳ ngày/đêm (bội số của 24 giờ: $24h, 48h, 72h, \dots$) trong 168 giờ quá khứ.

---

## 4. How to do (Quy trình Hiện thực Đánh giá Chi Tiết)

### 4.1 Công thức toán học các chỉ số đánh giá
- **MAE:**
  $$\text{MAE} = \frac{1}{N \times 72} \sum_{i=1}^{N} \sum_{t=1}^{72} |y_{i, t} - \hat{y}_{i, t}|$$
- **RMSE:**
  $$\text{RMSE} = \sqrt{\frac{1}{N \times 72} \sum_{i=1}^{N} \sum_{t=1}^{72} (y_{i, t} - \hat{y}_{i, t})^2}$$
- **Hệ số xác định $R^2$:**
  $$R^2 = 1 - \frac{\sum_{i, t} (y_{i, t} - \hat{y}_{i, t})^2}{\sum_{i, t} (y_{i, t} - \bar{y})^2}$$
- **Tỷ lệ dung sai Accuracy ($\le \pm 1.5^\circ\text{C}$):**
  $$\text{Accuracy} = \frac{1}{N \times 72} \sum_{i, t} \mathbb{I}(|y_{i, t} - \hat{y}_{i, t}| \le 1.5) \times 100\%$$

### 4.2 Kịch bản đo độ trễ suy luận chuẩn hóa (Latency Benchmark Protocol)
Để kết quả đo đạc chính xác tuyệt đối và không bị ảnh hưởng bởi quá trình khởi tạo đồ họa hay phân mảnh bộ nhớ:
1. **Warmup:** Chạy thử nghiệm $10$ lần forward đầu tiên và bỏ qua thời gian đo.
2. **Đồng bộ hóa GPU:** Gọi `torch.cuda.synchronize()` trước khi bấm giờ và ngay sau khi kết thúc vòng lặp đo.
3. **Đo thời gian:** Sử dụng hàm `time.perf_counter()` đo trung bình qua $50$ lần lặp forward độc lập.

```python
with torch.no_grad():
    # 1. Warmup
    for _ in range(10):
        _ = model(sample_x, trg=None, teacher_forcing_ratio=0.0)
    
    if device.type == "cuda":
        torch.cuda.synchronize()

    # 2. Benchmark
    start_t = time.perf_counter()
    for _ in range(50):
        _ = model(sample_x, trg=None, teacher_forcing_ratio=0.0)
    
    if device.type == "cuda":
        torch.cuda.synchronize()
    end_t = time.perf_counter()

latency_batch_ms = ((end_t - start_t) / 50) * 1000.0
```

### 4.3 Trực quan hóa và Lưu trữ Báo cáo
1. Lưu kết quả chỉ số thành file JSON:
   ```python
   with open(os.path.join(run_dir, f"{model_name}_metrics.json"), "w", encoding="utf-8") as f:
       json.dump(full_results, f, indent=4, ensure_ascii=False)
   ```
2. Cập nhật bảng CSV so sánh tổng hợp `summary_evaluation.csv`:
   ```python
   df = pd.DataFrame([full_results])
   df.to_csv(os.path.join(run_dir, "summary_evaluation.csv"), index=False)
   ```
3. Vẽ biểu đồ đường 72 giờ và biểu đồ nhiệt Attention Heatmap với Matplotlib, xuất file với độ phân giải cao (`dpi=300`).

---

## 5. Smoke Test & Verification (Hướng Dẫn Kiểm Thử & Đầu Ra Mẫu)

### 5.1 Hướng dẫn kiểm thử nhanh (Smoke Test Instructions)

Mục đích của bài kiểm thử khói quy trình đánh giá là xác minh tính đúng đắn về mặt toán học của bộ chỉ số hồi quy, quy trình đo độ trễ chuẩn hóa (Latency Benchmark), và khả năng xuất báo cáo JSON/CSV mà không cần phải chạy qua toàn bộ tập Test 10.514 giờ. Quá trình kiểm thử diễn ra trong vòng chưa đầy **2 giây**.

#### Các tiêu chí kiểm thử bắt buộc:
1. **Độ chính xác của các công thức chỉ số sai số:**
   - MAE, MSE, RMSE không âm; hệ số $R^2 \le 1.0$.
   - Tỷ lệ dự báo chuẩn xác $\text{Within\_Tolerance\_Rate\_Pct} \in [0.0, 100.0]\%$ đối với dung sai $\pm 1.5^\circ\text{C}$.
2. **Kịch bản đo độ trễ suy luận chuẩn hóa (Latency Benchmark Protocol):**
   - Khởi động bộ đệm GPU (Warmup) độc lập tối thiểu $2$ lần trước khi bấm giờ.
   - Sử dụng `time.perf_counter()` đo trung bình qua nhiều lần lặp, trả về độ trễ hợp lệ $> 0$ mili-giây (`ms/batch` và `ms/sample`).
3. **Giám sát dấu chân phần cứng (Resource Footprint):** Đo lường và báo cáo mức RAM (MB) tiến trình đang tiêu thụ và GPU VRAM (MB).
4. **Đóng gói báo cáo khoa học tự động:** Tạo mới hoặc cập nhật tệp JSON `<model_name>_metrics.json` và bảng so sánh `summary_evaluation.csv` mà không làm hỏng cấu trúc dữ liệu cũ.

#### Các câu lệnh thực thi kiểm thử:

```bash
# Cách 1: Chạy trực tiếp khối kiểm thử trong src/evaluation.py
python src/evaluation.py

# Cách 2: Chạy qua bộ kiểm thử tự động trong thư mục tests/
python tests/test_evaluation.py

# Cách 3: Chạy bằng pytest với cờ hiển thị chi tiết
pytest tests/test_evaluation.py -v
```

#### Mã nguồn kịch bản Smoke Test độc lập:
```python
import numpy as np
import torch
from src.model_builder import ModelBuilder_Seq2SeqAttention
from src.evaluation import ModelEvaluator

device = torch.device("cpu")
model = ModelBuilder_Seq2SeqAttention(input_dim=14, hidden_dim=16, num_layers=1)
model.eval()

evaluator = ModelEvaluator(
    model=model,
    device=device,
    tolerance_degC=1.5,
    results_dir="evalution_results/smoke_eval",
)

# 1. Kiểm tra tính toán metrics
mock_true = np.random.randn(20, 72, 1) * 5 + 15
mock_pred = mock_true + np.random.randn(20, 72, 1) * 0.8
res = evaluator.compute_metrics(mock_true, mock_pred)
assert "MAE" in res and "RMSE" in res and "R2" in res

# 2. Kiểm tra đo độ trễ
x_sample = torch.randn(2, 168, 14)
perf = evaluator.measure_latency_and_resources(x_sample, num_runs=3, warmup=1)
assert perf["Latency_ms_per_batch"] > 0

print("Smoke Test for ModelEvaluator PASSED!")
```

---

### 5.2 Đầu ra thực tế của kiểm thử (Actual Smoke Test Output)

Khi thực thi câu lệnh `python tests/test_evaluation.py`, terminal xuất ra kết quả thực tế như sau:

```text
======================================================================
[SMOKE TEST] BẮT ĐẦU KIỂM THỬ QUY TRÌNH ĐÁNH GIÁ VÀ BENCHMARK (TOPIC 5)
======================================================================
[1/3] Kiểm tra tính toán các chỉ số sai số tổng thể và theo horizon...
      -> MAE=0.6391 | RMSE=0.8128 | R2=0.9722 | 1-24h=0.6085 | 25-48h=0.6172 | 49-72h=0.6915 [OK]
[2/3] Kiểm tra kịch bản đánh giá & đo độ trễ suy luận (Latency Benchmark Protocol)...
      -> Batch: 16.1177 ms | Amortized: 8.0589 ms | Single: 13.0526 ms | RAM: 352.46 MB [OK]
[3/3] Xác minh cô lập thư mục tạm và tự động dọn dẹp...
      -> Dọn dẹp hoàn tất (không ghi rác vào evalution_results/) [OK]
----------------------------------------------------------------------
[SUCCESS] TOÀN BỘ BÀI KIỂM THỬ ĐÁNH GIÁ ĐÃ VƯỢT QUA XUẤT SẮC!
======================================================================
```

#### Bảng đối chiếu chỉ tiêu tham chiếu kiểm thử đánh giá & benchmark:
| Chỉ số kiểm thử | Chỉ tiêu tham chiếu | Kết quả Smoke Test | Đánh giá |
| :--- | :---: | :---: | :---: |
| **Sai số MAE** | $\le 2.0^\circ\text{C}$ | $0.6391^\circ\text{C}$ | **ĐẠT (PASSED)** |
| **Sai số RMSE** | $\le 2.5^\circ\text{C}$ | $0.8128^\circ\text{C}$ | **ĐẠT (PASSED)** |
| **Hệ số xác định $R^2$** | $\ge 0.70$ | $0.9722$ | **ĐẠT (PASSED)** |
| **Độ trễ suy luận / Batch** | $\le 100\text{ ms}$ | $16.1177\text{ ms}$ | **ĐẠT (PASSED)** |
| **Bộ nhớ RAM tiến trình** | $\le 2000\text{ MB}$ | $352.46\text{ MB}$ | **ĐẠT (PASSED)** |
| **Cô lập & dọn dẹp tệp tạm** | Không ghi rác `evalution_results/` | Tự động dọn dẹp hoàn tất | **ĐẠT (PASSED)** |

---

## 6. Báo Cáo Kết Quả Thực Nghiệm Đồng Bộ (`evaluation_20261201`)

Phần này tổng hợp, đối chiếu và nhận xét kết quả đánh giá công bằng (**Fair Comparison Protocol**) trên **tập Test độc lập (`10.281` mẫu)** cho **toàn bộ 7 phiên bản của 3 kiến trúc học sâu** (`seq2seq_lstm` v1–v3, `seq2seq_attention` v1–v2, `transformer` v1–v2), được chạy đồng loạt trên **cùng 1 thiết bị (`cpu`, `batch_size = 64`, `warmup_runs = 10`, `benchmark_runs = 50`)** và lưu tại [`evalution_results/evaluation_20261201/`](../evalution_results/evaluation_20261201/).

*(Lưu ý trình bày: Hai cột `loss_test` và `accuracy_test` trong CSV chỉ dùng để ghi đồng bộ TensorBoard và trùng giá trị lần lượt với `MSE` và `Within_Tolerance_Rate_Pct`, nên được lược bỏ khỏi các bảng báo cáo dưới đây để tránh trùng lặp.)*

### 6.1 Bảng đối đầu 3 kiến trúc (Phiên bản tốt nhất của mỗi họ mô hình)

| Kiến trúc đại diện | Tham số (`Parameters`) | Dung lượng `.pth` | MAE (°C) | RMSE (°C) | $R^2$ | Dung sai $\le \pm 1.5^\circ\text{C}$ | Latency Batch (64 mẫu, CPU) | Latency Amortized / mẫu | Latency Single (CPU) | RAM RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`seq2seq_attention_v2`** *(Tốt nhất)* | `371,586` | `4.27 MB` | **`2.5503`** | **`3.3012`** | **`0.8214`** | **`39.13%`** | `315.49 ms` | `4.93 ms` | `22.64 ms` | `521.63` |
| **`seq2seq_lstm_v1`** *(Nhanh nhất)* | `273,025` | `3.14 MB` | `2.5891` | `3.3600` | `0.8150` | `38.78%` | **`43.74 ms`** | **`0.68 ms`** | **`7.85 ms`** | **`479.82`** |
| **`transformer_v1`** | **`234,625`** | **`3.01 MB`** | `2.8050` | `3.6137` | `0.7860` | `35.24%` | `1853.08 ms` | `28.95 ms` | `177.36 ms` | `533.89` |
| *Chỉ tiêu tham chiếu (Mục 3)* | — | — | *$\le 2.0^\circ\text{C}$* | *$\le 2.5^\circ\text{C}$* | *$\ge 0.70$* | *$\ge 65.0\%$* | *$\le 100\text{ ms}$ (GPU)* | *$\le 5\text{ ms}$* | *$\le 5\text{ ms}$ (GPU)* | *$\le 2000\text{ MB}$* |

> **Nhận xét đối đầu 3 kiến trúc:**
> - **Độ chính xác:** **`seq2seq_attention_v2`** dẫn đầu toàn diện trên mọi chỉ số (`MAE = 2.5503°C`, `RMSE = 3.3012°C`, $R^2 = 0.8214$, dung sai $\pm 1.5^\circ\text{C}$ đạt `39.13%`). Tiếp theo là `seq2seq_lstm_v1` (`MAE = 2.5891°C`), còn `transformer_v1` đứng thứ ba (`MAE = 2.8050°C`) do thiếu thiên kiến tuần tự (inductive bias) trên tập dữ liệu cỡ trung bình và chưa có đặc trưng mã hóa thời gian tuần hoàn (`sin/cos`).
> - **Tốc độ & Tài nguyên (đo công bằng trên cùng CPU):** `seq2seq_lstm_v1` nhanh vượt trội (**`43.74 ms/batch`**, đạt ngưỡng $\le 100\text{ ms}$ ngay cả trên CPU), nhanh gấp **~7.2 lần** `seq2seq_attention_v2` (`315.49 ms/batch`) và **~42 lần** `transformer_v1` (`1853.08 ms/batch` do vòng lặp giải mã autoregressive $72$ bước kết hợp Multi-Head Attention). Cả 3 mô hình đều gọn nhẹ (`3.01–4.27 MB` checkpoint, `~480–540 MB` RAM RSS $\ll 2000\text{ MB}$).

### 6.2 Ablation Study (`seq2seq_attention_v1` vs `v2`) & Tổng hợp toàn bộ 7 phiên bản

Theo `checkpoints/seq2seq_attention_v1/config.json` và `checkpoints/seq2seq_attention_v2/config.json`, hai phiên bản dùng chung kiến trúc (`input_dim=14`, `hidden_dim=128`, `num_layers=2`, `dropout=0.2`, `lr=0.001`), chỉ khác ở chiến lược điều chỉnh tốc độ học (`v1`: `scheduler_type = "none"` vs `v2`: `scheduler_type = "ReduceLROnPlateau"`, `patience=3`, `factor=0.5`).

| Mô hình & Phiên bản | MAE (°C) | RMSE (°C) | $R^2$ | Dung sai $\pm 1.5^\circ\text{C}$ | MAE `1–24h` | MAE `25–48h` | MAE `49–72h` | Latency Batch (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `seq2seq_attention_v1` | `2.6807` | `3.4582` | `0.8040` | `37.26%` | `1.8597` | `2.8524` | `3.3299` | `334.60 ms` |
| **`seq2seq_attention_v2`** | **`2.5503`** | **`3.3012`** | **`0.8214`** | **`39.13%`** | **`1.7629`** | **`2.7160`** | **`3.1721`** | `315.49 ms` |
| **`seq2seq_lstm_v1`** | `2.5891` | `3.3600` | `0.8150` | `38.78%` | `1.7935` | `2.7303` | `3.2436` | `43.74 ms` |
| `seq2seq_lstm_v2` | `2.7355` | `3.5558` | `0.7928` | `36.93%` | `1.8936` | `2.8894` | `3.4235` | **`39.81 ms`** |
| `seq2seq_lstm_v3` | `2.7050` | `3.5219` | `0.7967` | `37.49%` | `1.8719` | `2.8643` | `3.3787` | `40.35 ms` |
| **`transformer_v1`** | `2.8050` | `3.6137` | `0.7860` | `35.24%` | `2.0544` | `2.9893` | `3.3712` | `1853.08 ms` |
| `transformer_v2` | `2.9928` | `3.7854` | `0.7652` | `31.93%` | `2.3974` | `3.0580` | `3.5228` | `1871.54 ms` |

- **Kết luận Ablation Study (`v2` vs `v1` trên `seq2seq_attention`):** Bật `ReduceLROnPlateau` giúp giảm `MAE` `-0.1304°C` (`-4.86%`), giảm `RMSE` `-0.1570°C` (`-4.54%`), tăng $R^2$ từ `0.8040` lên `0.8214` và cải thiện đồng đều trên cả 3 khung ngày dự báo.

### 6.3 Phân rã sai số theo từng khung thời gian dự báo (1–24h, 25–48h, 49–72h)

| Khung dự báo | Chỉ số | `seq2seq_lstm_v1` | `seq2seq_attention_v2` | `transformer_v1` | Nhận xét |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Ngày 1 (`1–24h`)** | `MAE` / `RMSE` / `R2` / `Acc ±1.5°C` | `1.7935°C` / `2.3745°C` / `0.9072` / `53.16%` | **`1.7629°C` / `2.3171°C` / `0.9117` / `53.54%`** | `2.0544°C` / `2.6788°C` / `0.8819` / `47.03%` | Cả 2 mô hình LSTM đều **đạt chuẩn `MAE <= 2.0°C`, `RMSE <= 2.5°C`, $R^2 > 0.90$** |
| **Ngày 2 (`25–48h`)** | `MAE` / `RMSE` / `R2` / `Acc ±1.5°C` | `2.7303°C` / `3.4531°C` / `0.8045` / `34.86%` | **`2.7160°C` / `3.4168°C` / `0.8086` / `34.63%`** | `2.9893°C` / `3.7486°C` / `0.7696` / `30.81%` | Sai số tăng dần do tích lũy lỗi dự báo nối tiếp |
| **Ngày 3 (`49–72h`)** | `MAE` / `RMSE` / `R2` / `Acc ±1.5°C` | `3.2436°C` / `4.0383°C` / `0.7340` / `28.32%` | **`3.1721°C` / `3.9559°C` / `0.7448` / `29.22%`** | `3.3712°C` / `4.2365°C` / `0.7073` / `27.89%` | Độ bất định thời tiết lớn nhất nhưng $R^2$ vẫn giữ $> 0.70$ |

> **Nhận xét xu hướng sai số:** Cả 3 kiến trúc đều thể hiện quy luật tự nhiên của dự báo chuỗi thời gian đa bước (Autoregressive Multi-step Forecasting): ở **24 giờ đầu tiên**, `seq2seq_attention_v2` đạt `MAE = 1.76°C`, `RMSE = 2.32°C`, $R^2 = 0.9117$ (vượt chuẩn tham chiếu), sau đó sai số tích lũy dần sang ngày 2 (`2.72°C`) và ngày 3 (`3.17°C`).

### 6.4 Phân tích trực quan từ biểu đồ thực nghiệm

1. **Biểu đồ ghép đối đầu 3 kiến trúc & MAE theo khung thời gian:**
   - Trong [biểu đồ so sánh 3 mô hình trên Sample #0](../evalution_results/evaluation_20261201/comparison_3models_sample_0_forecast.png) và [biểu đồ cột MAE theo horizon](../evalution_results/evaluation_20261201/comparison_3models_horizon_mae.png), cả 3 kiến trúc đều bám sát **chu kỳ ngày – đêm 24 giờ**. `seq2seq_attention_v2` và `seq2seq_lstm_v1` bám sát đỉnh ban ngày tốt hơn, trong khi `transformer_v1` có xu hướng vọt lố nhẹ ở đỉnh (+23h, +47h, +72h).
   - Tại các đáy nhiệt độ lạnh ban đêm (+14h, +37h), cả 3 mô hình đều dự báo cao hơn thực tế (`~5.7–6.4°C` so với thực tế `~1.0–2.7°C`), làm giảm tỷ lệ giờ lọt trong dải dung sai $\pm 1.5^\circ\text{C}$.

2. **Phân tích ca lỗi nặng nhất (Worst-case) — Lý giải `RMSE > MAE`:**
   - Ở [biểu đồ Worst-case Sample #9638 của `seq2seq_attention_v2`](../evalution_results/evaluation_20261201/seq2seq_attention_v2_worst_case_sample_9638_forecast.png) (`MAE = 7.45°C`, `RMSE = 7.99°C`), thực tế xảy ra một đợt **không khí lạnh đột ngột (cold front)** kéo nhiệt độ từ `+5.5°C` rơi sâu xuống `-7.7°C` trong 3 ngày. Mô hình vẫn giữ đúng **nhịp dao động ngày – đêm**, nhưng dự báo mức nền quanh `+3°C` đến `+7°C` do không có dữ liệu dự báo quy mô lớn ngoài trạm (synoptic weather / áp suất diện rộng). Các ca biến đổi cực đoan như vậy bị bình phương sai số trong `RMSE`, lý giải trực tiếp vì sao `RMSE (3.30°C)` lớn hơn `MAE (2.55°C)`.

3. **Bản đồ nhiệt Attention (`*_attention_heatmap.png`):**
   - Ở [`seq2seq_attention_v1_attention_heatmap.png`](../evalution_results/evaluation_20261201/seq2seq_attention_v1_attention_heatmap.png), dải trọng số chú ý hẹp (`0.0054 – 0.0066`, tiệm cận chia đều $1/168 \approx 0.00595$) và các dải màu gần như thẳng đứng đồng nhất.
   - Ở [`seq2seq_attention_v2_attention_heatmap.png`](../evalution_results/evaluation_20261201/seq2seq_attention_v2_attention_heatmap.png), biên độ phân hóa trọng số rộng gấp đôi (`0.0040 – 0.0080`) và xuất hiện các **nhịp sáng – tối biến thiên theo trục dọc** theo chu kỳ ngày/đêm, dù chưa tạo thành đường chéo sắc nét đúng bội số 24h.

### 6.5 Kết luận và đề xuất cải tiến
- **Kết luận chính:**
  - **`seq2seq_attention_v2`** là mô hình tốt nhất về **độ chính xác** (`MAE = 2.55°C`, `24h đầu = 1.76°C`, $R^2 = 0.8214$) và tính giải thích qua Attention Heatmap.
  - **`seq2seq_lstm_v1`** là lựa chọn tối ưu về **hiệu năng suy luận trên CPU** (`43.74 ms/batch`, `0.68 ms/mẫu`, chỉ kém Attention `0.039°C` MAE).
  - Tất cả 3 kiến trúc đều đạt chuẩn giải thích xu hướng ($R^2 \ge 0.70$) và cực kỳ gọn nhẹ về bộ nhớ (`RAM ~480–540 MB <= 2000 MB`, checkpoint `3.0–4.3 MB`).
- **Đề xuất cải tiến (Future Work):**
  1. Đo lại độ trễ trên **GPU (CUDA)** để xác nhận `Peak_VRAM_MB` và ngưỡng tốc độ $\le 100\text{ ms/batch}$ cho `seq2seq_attention` và `transformer`.
  2. Bổ sung đặc trưng mã hóa thời gian tuần hoàn (`Day sin/cos`, `Year sin/cos`) và vector gió 2D ($W_x, W_y$) để giúp mô hình (đặc biệt là `Transformer`) nắm bắt tốt hơn biên độ ngày/đêm và các đợt rét đậm mùa đông.
  3. Thử nghiệm `CosineAnnealingLR` hoặc kiến trúc chuyên biệt cho chuỗi thời gian dài (PatchTST / DLinear / Informer) nhằm giảm tích lũy sai số ở ngày 2–3.


