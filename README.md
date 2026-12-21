# Auto Generate Chart PIU

Dev by GreatMan

Công cụ tạo chart Pump It Up định dạng ssc tự động từ file nhạc MP3, OGG, WAV. Chạy hoàn toàn offline, hỗ trợ chế độ Pump-Single từ S8 đến S23 và Co-op x2 cho 2 người chơi, tạo xong copy vào game là chơi ngay.

## Yêu cầu cài đặt

- Hệ điều hành Windows 10 hoặc 11
- Python 3.10 trở lên, khi cài Python nhớ tích chọn Add Python to PATH
- Các thư viện cần thiết gồm numpy, scipy, librosa, soundfile, requests, torch

Cách cài thư viện chỉ cần làm 1 lần duy nhất. Mở Command Prompt hoặc PowerShell trong thư mục chứa tool rồi chạy lệnh sau:

```
pip install -r requirements.txt
```

Chỉ cần mạng lúc cài thư viện. Sau khi cài xong, toàn bộ quá trình tạo chart chạy 100% offline và không cần API Key.

## Hướng dẫn sử dụng

1. Nháy đúp file CHAY_APP.bat để mở ứng dụng. Giao diện mặc định là Tiếng Anh, có thể đổi sang Tiếng Việt ở góc trên cùng bên phải.
2. Bấm Browse ở mục Audio để chọn file nhạc, sau đó chọn độ khó ở mục Difficulty như S15, S18, S22 hoặc đổi sang chế độ Co-op x2. Các mục còn lại đã để mặc định sẵn, bạn có thể giữ nguyên.
3. Bấm GENERATE CHART và chờ vài giây để tool xử lý. Có thể bấm TIMELINE PREVIEW sau khi tạo xong để xem trước toàn bộ chart trên trình duyệt.
4. Vào thư mục output, copy nguyên thư mục bài vừa tạo và dán vào bên trong một thư mục Pack của game, ví dụ PumpSanity\Songs\CustomPack\TenBai, không dán trực tiếp ra ngoài thư mục Songs. Nếu game đang bật FastLoad, bấm Reload Songs trong phần Options hoặc xóa file Cache\index.cache để game nhận bài mới. File ssc đã để sẵn các mục gắn ảnh bìa, ảnh nền và video nền để bạn tự thêm nếu muốn.

## Giải thích các mục trên giao diện

- Auto BPM: mặc định bật, tự đo nhịp chuẩn của bài nhạc kể cả nhạc có giọng hát. Tắt đi nếu bạn muốn tự gõ BPM theo ý muốn.
- Multi-BPM: mặc định tắt, chỉ bật khi bài nhạc thật sự có đoạn đổi tốc độ nhịp giữa bài.
- Auto Offset: mặc định bật, tự căn khớp nốt sát tiếng trống đầu bài.
- Intro Beats: mặc định 16 nhịp và có hiện sẵn số giây tương ứng bên cạnh để dễ canh. Với các bài vào lời hát sớm, tool tự động rải nốt ngay khi ca sĩ bắt đầu hát mà không chờ hết đoạn intro.
- Mode: chọn nhảy đơn Pump-Single từ S8 đến S23 hoặc Co-op x2 cho 2 người chơi với 5 cấp độ từ dễ đến khó.
- Style: mặc định tự nhận diện theo nhạc. Nếu muốn chart dày nốt và căng hơn, chọn tay sang EDM.
- Beat Sync: mặc định là DDC Neural Beat-Sync, nghe trực tiếp nhạc để rải nốt khớp tiếng trống và giọng hát, khuyên giữ nguyên. Chế độ phụ là Andamiro Pattern, rải nốt theo khuôn mẫu cổ điển.
- Gimmick: mặc định là Standard Andamiro với hiệu ứng tốc độ và ẩn hiện nhẹ kiểu máy arcade. Chọn Off nếu muốn chơi chart thuần không hiệu ứng.
- Beat Bounce: mặc định tắt. Khi bật sẽ tắt gimmick thường và chỉ nảy nhẹ màn hình theo tiếng bass, không bị lệch nhịp nhạc.
- Speed Shift: mặc định tắt. Khi bật sẽ thêm các đoạn chạy chậm hoặc tăng tốc ngắn theo đoạn nhạc nhẹ và nhạc cao trào.
- Marathon: mặc định tắt, chỉ dùng khi chọn chế độ Andamiro Single. Chart sẽ chạy liên tục xuyên bài và đổi sang giữ cây dài kết hợp đi chân ở các đoạn nghỉ.
- Drop Skills: chọn kỹ năng chính muốn bung ra ở các đoạn Drop, nếu để trống tất cả thì tool tự trộn đều. Có thể tích kết hợp nhiều ô gồm Run & Stair để chạy luồng tam giác mượt, Drill & Jack để dồn nhịp và jack dứt khoát, Bracket & Jump để kẹp 2 nút 1 chân và nhảy đôi, Longnote để giữ cây dài kết hợp dậm chân còn lại, và Twist để vắt chéo chân xoay người. Với các bài từ S16 trở lên, những đoạn bass dồn mạnh sẽ tự có thêm nốt dậm 3 nút chụm chân.
- AI Director: không bắt buộc, cứ để tắt vì tool đã chạy đầy đủ hoàn toàn offline.

Dev by GreatMan
