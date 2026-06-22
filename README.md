# Slither Vision Learning Agent

Hệ thống AI tự học chơi Slither.io thời gian thực sử dụng các phương pháp Học máy và Thị giác máy tính (Computer Vision) kết hợp Học tăng cường (Reinforcement Learning - Double DQN) và Học bắt chước (Behavioral Cloning).

AI chỉ quan sát trò chơi thông qua màn hình chụp trực tiếp và thực hiện hành động điều khiển bằng cách di chuyển chuột, hoàn toàn không can thiệp vào mã nguồn JavaScript hoặc các gói tin mạng của trò chơi.

---

## 1. Mục tiêu dự án
- Chứng minh khả năng của một AI agent có thể trích xuất trạng thái trò chơi trực tiếp từ pixels hình ảnh.
- Tự động ra quyết định điều hướng chuột để sinh tồn và ăn hạt thức ăn.
- Thu thập dữ liệu chơi của người dùng để huấn luyện mô hình bắt chước hành vi.
- Áp dụng thuật toán học máy Double DQN cải thiện điểm số và thời gian sống qua mỗi episode.

---

## 2. Kiến trúc hệ thống
Hệ thống được chia thành các module độc lập:
- **Core / Safety**: Quản lý trạng thái đa luồng (`state.py`), xử lý sự kiện bất đồng bộ (`events.py`), và giám sát tài nguyên RAM chống tràn bộ nhớ (`safety.py`).
- **Screen Capture**: Chụp màn hình vùng chơi tốc độ cao qua Windows DXGI (`dxcam`) hoặc fallback `mss`.
- **Computer Vision**: Tiền xử lý, lọc mặt nạ thức ăn (`food_detector.py`), mặt nạ vật cản thân rắn (`danger_detector.py`), và mô phỏng 16 tia cảm biến quét 360 độ (`ray_sensor.py`).
- **Action & Control**: Phân phối 9 hành động rời rạc sang tọa độ chuột quanh tâm ROI với bộ làm mượt hướng (`mouse_controller.py`).
- **Learning**: Gồm bộ đệm lưu trữ tối ưu hóa bộ nhớ (`replay_buffer.py`), mô hình Q-Network, Policy Network (`network.py`), cập nhật huấn luyện Double DQN (`trainer.py`) và Behavioral Cloning (`behavior_trainer.py`).
- **GUI Dashboard**: Giao diện PySide6 cho phép thao tác trực tiếp, theo dõi biểu đồ học tập trực quan và điều khiển thời gian thực.

---

## 3. Yêu cầu phần cứng
- **Hệ điều hành**: Windows 10/11 (để sử dụng DXCam tốc độ cao).
- **Python**: Phiên bản 3.11 trở lên.
- **CPU**: Intel Core i5 / AMD Ryzen 5 trở lên.
- **RAM**: Tối thiểu 8 GB.
- **GPU (Tự chọn)**: Hỗ trợ CUDA giúp đẩy nhanh tốc độ huấn luyện mô hình PyTorch.

## 4. Khởi chạy nhanh (Một cú click chuột - KHUYÊN DÙNG)

Để đơn giản hóa tối đa trải nghiệm, bạn có thể thiết lập và khởi chạy toàn bộ chương trình trong 1 lần duy nhất:
1. Đi tới thư mục gốc dự án, tìm file `run.bat`.
2. **Click đúp chuột** vào file `run.bat` để chạy.
3. Script sẽ tự động kiểm tra môi trường ảo `.venv`, cài đặt các thư viện cần thiết (nếu chưa cài) và khởi động trực tiếp bảng điều khiển GUI Dashboard.

---

## 5. Cài đặt thủ công (Tùy chọn dòng lệnh)

Mở Terminal tại thư mục `slither-vision-agent`:

### Bước 1: Tạo Virtual Environment
```bash
python -m venv .venv
```

### Bước 2: Kích hoạt Virtual Environment
- **Command Prompt (CMD)**:
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **PowerShell**:
  ```powershell
  .venv\Scripts\Activate.ps1
  ```

### Bước 3: Cài đặt Dependencies
```bash
pip install -r requirements.txt
```

---

## 6. Hướng dẫn chạy các chế độ hoạt động

*(Lưu ý: Mở terminal tại thư mục `slither-vision-agent` trước khi chạy các lệnh dưới đây)*

### A. Chạy Dashboard GUI (Demo)
```bash
python scripts/run_demo.py --config config/default.yaml
```

### B. Chạy Vision Debug (Không điều khiển chuột)
1. Mở GUI Dashboard hoặc chạy trực tiếp bằng dòng lệnh.
2. Chọn chế độ **Vision Debug**.
3. Bấm **START AGENT** để chụp màn hình và hiển thị overlay vẽ các tia cảm biến quét thức ăn/danger.

### C. Thu thập dữ liệu người chơi (Manual Data Collection)
Bạn tự chơi để AI ghi lại trạng thái và góc chuột để học bắt chước:
```bash
python scripts/collect_behavior.py --config config/default.yaml
```
*Dữ liệu thô sẽ lưu thành các file `.npz` nén trong thư mục `data/behavior/`.*

### D. Huấn luyện học bắt chước (Train Behavioral Cloning)
Bạn có thể huấn luyện mô hình bắt chước trực tiếp bằng 2 cách:
1. **Sử dụng giao diện GUI (Đơn giản nhất)**: Trên tab **Setup** của Dashboard, cuộn xuống mục **4. Model Offline Training** và bấm nút **Train Imitation Model (BC)**. Tiến trình sẽ tự động chạy ngầm và cập nhật trạng thái ngay trên UI.
2. **Sử dụng dòng lệnh**:
   ```bash
   python scripts/train_behavior.py --config config/default.yaml --epochs 50 --batch-size 64
   ```
*Trọng số tốt nhất được lưu tại `models/best_reward.pt` và confusion matrix xuất ra `models/confusion_matrix.txt`.*

### E. Chạy Luật Hành Vi (Rule-based Agent)
AI hoạt động dựa trên các tia cảm biến tự thiết kế (né vật cản và bám theo thức ăn):
- Mở GUI, chọn Agent là **Rule Agent** hoặc chạy:
```bash
python scripts/run_demo.py --config config/default.yaml
```
Sau đó thay đổi chế độ trên tab **Setup** sang **Rule Agent**.

### F. Huấn luyện Học Tăng Cường (Double DQN)
AI tự học thông qua trải nghiệm chơi thử và nhận thưởng (rewards):
```bash
python scripts/train_dqn.py --config config/default.yaml
```
- Để khôi phục huấn luyện tiếp tục từ checkpoint: Hệ thống tự động kiểm tra và tải file `models/latest.pt` nếu tồn tại.

### G. Đánh giá kết quả (Evaluation)
Chạy script so sánh chỉ số hiệu năng của các agent (Random, Rule, BC, DQN):
```bash
python scripts/evaluate.py
```
*Bảng kết quả in ra console và ghi lại file `data/metrics/evaluation_report.txt`.*

---

## 7. Chế độ Low-Memory
Nếu máy tính bị giới hạn tài nguyên RAM, hãy khởi chạy agent với file cấu hình tối ưu bộ nhớ:
```bash
python scripts/run_demo.py --config config/low_memory.yaml
```
*Chế độ này giảm kích thước ROI xuống 320x320, độ phân giải xử lý 128x128, số tia quét còn 12, kích thước buffer còn 15.000 mẫu và dùng mô hình mạng nhỏ [64, 64].*

---

## 8. Nút dừng khẩn cấp (Emergency Stop)
Để đảm bảo an toàn tuyệt đối khi AI đang tự điều khiển chuột:
- **Phím `F8`**: Tạm dừng agent (Pause).
- **Phím `F9`**: Tiếp tục chạy (Resume).
- **Phím `F10`**: Dừng hoàn toàn (Terminate) và nhả chuột ngay lập tức.
- **Di chuột nhanh lên góc trên bên trái màn hình `(tọa độ <= 5px)`**: Dừng khẩn cấp AI agent.

Mặc định chương trình luôn bắt đầu ở chế độ **Safe Demo**, không di chuyển chuột vật lý cho đến khi bạn tích bỏ chọn nút "Safe Demo" trên Setup Panel.

---

## 9. Cấu hình và Tinh chỉnh
- **Thay đổi Threshold**: Bạn có thể kéo trực tiếp thanh trượt trên tab **Vision Debug** để thay đổi `food_threshold` và `danger_threshold` thời gian thực hoặc sửa trực tiếp trong file `.yaml`.
- **Reward Function**: Có thể điều chỉnh các hệ số thưởng (survival, food_progress, death) trong mục `reward` ở file cấu hình để định hướng hành vi của mô hình DQN.

---

## 10. Danh sách File đầu ra chính
- `models/latest.pt`: Trọng số DQN mới nhất.
- `models/best_reward.pt`: Trọng số có điểm thưởng trung bình tốt nhất.
- `models/best_survival.pt`: Trọng số có thời gian sống lâu nhất.
- `models/confusion_matrix.txt`: Confusion matrix của Behavioral Cloning.
- `data/metrics/history.csv` & `.jsonl`: Nhật ký lịch sử mỗi episode.
- `data/metrics/evaluation_report.txt`: Báo cáo so sánh các Agent.
- `data/behavior/*.npz`: Chunks dữ liệu người chơi tự chơi.
