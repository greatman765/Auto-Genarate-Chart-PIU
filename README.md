# Auto Generate Chart PIU

Dev by GreatMan

Công cụ tạo chart Pump It Up (.ssc) tự động từ file nhạc MP3/OGG/WAV — chạy 100% offline, hỗ trợ Pump-Single (S8–S23) và Co-op x2 (5 cấp độ), tạo xong copy vào game là chơi ngay.

---

## Yêu cầu cài đặt

- Hệ điều hành: Windows 10 / 11
- Python 3.10 trở lên (khi cài Python, nhớ tích chọn "Add Python to PATH")
- Các thư viện Python cần thiết: `numpy`, `scipy`, `librosa`, `soundfile`, `requests`, `torch`

Cách cài thư viện (chỉ cần làm 1 lần duy nhất):
Mở Command Prompt hoặc PowerShell trong thư mục chứa tool và chạy lệnh:

```bash
pip install -r requirements.txt
```

Lưu ý: Chỉ cần kết nối mạng lúc cài thư viện. Sau khi cài xong, toàn bộ quá trình tạo chart chạy 100% offline và không cần API Key.

---

## Hướng dẫn sử dụng

1. Mở ứng dụng:
   Nháy đúp file `CHAY_APP.bat` (hoặc chạy `python app.py`). Giao diện mặc định là Tiếng Anh, có thể đổi sang Tiếng Việt ở góc trên cùng.

2. Chọn nhạc và mức độ:
   Chọn file nhạc tại mục `Audio -> Browse...`, sau đó chọn `Difficulty` (ví dụ `S15`, `S18`, `S22` hoặc `Co-op x2`). Các mục còn lại đã để sẵn mặc định tối ưu, bạn có thể giữ nguyên.

3. Tạo chart:
   Bấm GENERATE CHART và chờ vài giây để tool xử lý.

4. Copy vào game để chơi:
   - Vào thư mục `output/<Ten Bai>/` và copy nguyên thư mục đó.
   - Dán vào bên trong 1 thư mục Pack của game, ví dụ: `PumpSanity\Songs\CustomPack\<Ten Bai>\` (không dán trực tiếp ra ngoài thư mục `Songs\`).
   - Nếu PumpSanity đang bật `FastLoad`, bấm `Reload Songs` trong phần Options (hoặc xóa file `Cache\index.cache`) để game quét nhận bài mới.
   - File `.ssc` đã tạo sẵn các thẻ `#BANNER:`, `#BACKGROUND:`, `#PREVIEWVID:`, `#BGCHANGES:` để bạn tự gắn thêm ảnh hoặc video nền nếu muốn.

---

## Giải thích các mục trên giao diện

| Mục | Mặc định | Công dụng |
| :--- | :--- | :--- |
| Beat Sync (Bắt Beat) | DDC Neural Beat-Sync | Khuyên giữ mặc định. Nghe trực tiếp phổ nhạc để đặt nốt khớp tiếng trống/vocal, giữ rõ khoảng nghỉ và độ nổ của đoạn Drop. Chế độ phụ Andamiro Pattern ghép theo khối mẫu cổ điển. |
| Mode (Chế độ) | Pump-Single (S8–S23) | Chọn nhảy đơn 5 nút (S8–S23) hoặc Co-op x2 10 nút cho 2 người (Cấp 1 ~S9 đến Cấp 5 ~S18/người). |
| Style (Phong cách) | Auto (From Audio) | Tự nhận diện nhạc Chill / K-Pop Vocal / EDM Hardcore. Chỉ đổi tay nếu muốn ép cảm giác bài nhẹ hơn hoặc sung hơn. |
| Drop Skills (Skill Drop) | Không tích = [MIX] | Chọn kỹ năng bung riêng ở đoạn Drop (phần mở bài và Verse luôn giữ đều để làm nóng chân). Có thể tích kết hợp nhiều ô cùng lúc:<br>- Run & Stair: Luồng chạy tam giác/vòng cung mượt qua nút tâm.<br>- Drill & Jack: Chuỗi drill dồn nhịp 6–8 nốt và mini-jack dứt khoát.<br>- Bracket & Jump: Kẹp 2 nút 1 chân qua tâm và Jump đa dạng.<br>- Longnote: Giữ cây Hold dài kết hợp dậm chân còn lại và chuỗi Hold nối đuôi.<br>- Twist: Vắt chéo chân, xoay hông M-run và lướt chéo liên hoàn qua tâm. |
| Gimmick | Standard Andamiro | Hiệu ứng tốc độ/ẩn hiện nhẹ kiểu máy arcade. Chọn Off nếu muốn chơi chart thuần không hiệu ứng. |
| Beat Bounce (Nảy theo Beat) | Tắt | Tùy chọn riêng: khi tích vào sẽ tắt Gimmick thường và chỉ dùng hiệu ứng nảy nhẹ màn hình theo tiếng Kick/Bass (giữ nguyên sync 0ms). |
| AI Director | Tắt | Không bắt buộc. App chạy 100% offline mà không cần API Key. |

---
Dev by GreatMan
