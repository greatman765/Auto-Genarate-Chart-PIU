"""
Đóng gói bản phát hành Windows (.exe + hướng dẫn tiếng Việt sạch + file .zip sẵn chia sẻ).
Đảm bảo xóa mọi thư mục tạm và kiểm tra 0 file mã nguồn src/*.py, 0 file API key bị lọt vào gói.
"""

import os
import shutil
import zipfile

ROOT = os.path.abspath(os.path.dirname(__file__))
DIST_DIR = os.path.join(ROOT, "dist", "AutoGenerateChartPIU")
ZIP_PATH = os.path.join(ROOT, "dist", "AutoGenerateChartPIU_Windows.zip")

GUIDE_TEXT = """Auto Generate Chart PIU

Dev by GreatMan

Công cụ tạo chart Pump It Up đuôi ".ssc" tự động từ file nhạc MP3, OGG, WAV, chạy 100% offline, không cần cài Python hay thư viện gì thêm. Hỗ trợ Pump-Single từ S8 đến S23 và Co-op x2 gồm 5 cấp độ, tạo xong copy vào game là chơi ngay.

---

Yêu cầu hệ thống

- Hệ điều hành: Windows 10, Windows 11, bản 64-bit.
- Không cần cài Python, không cần kết nối mạng, không cần API Key.

---

Hướng dẫn sử dụng

1. Giải nén:
   Giải nén toàn bộ file zip ra một thư mục bất kỳ trên ổ đĩa, "không bấm chạy trực tiếp bên trong file zip".

2. Mở ứng dụng:
   Nháy đúp file "AutoGenerateChartPIU.exe". Giao diện mặc định là Tiếng Anh, có thể đổi sang Tiếng Việt ở góc trên cùng.
   Lưu ý: "Lần đầu mở app hoặc lần đầu phân tích nhạc có thể chờ khoảng 10 đến 15 giây để nạp mô hình AI, các lần sau sẽ nhanh hơn nhiều."

3. Chọn nhạc và mức độ:
   Chọn file nhạc tại mục "Audio", bấm "Browse", sau đó chọn "Difficulty", "ví dụ S15, S18, S22 hoặc Co-op x2". Các mục còn lại đã để sẵn mặc định tối ưu, bạn có thể giữ nguyên.

4. Tạo chart:
   Bấm "GENERATE CHART" và chờ vài giây để tool xử lý.

5. Copy vào game để chơi:
   - Vào thư mục "output" nằm ngay cạnh file "AutoGenerateChartPIU.exe", copy nguyên thư mục tên bài hát vừa tạo.
   - Dán vào bên trong 1 thư mục Pack của game, ví dụ: "PumpSanity\\Songs\\CustomPack\\TenBai", "không dán trực tiếp ra ngoài thư mục Songs".
   - Nếu PumpSanity đang bật "FastLoad", bấm "Reload Songs" trong phần Options, "hoặc xóa file Cache\\index.cache", để game quét nhận bài mới.
   - File ".ssc" đã tạo sẵn các thẻ "#BANNER:", "#BACKGROUND:", "#PREVIEWVID:", "#BGCHANGES:" để bạn tự gắn thêm ảnh hoặc video nền nếu muốn.

---

Giải thích các mục trên giao diện

- Beat Sync, "Bắt Beat", mặc định: DDC Neural Beat-Sync.
  Khuyên giữ mặc định. Nghe trực tiếp phổ nhạc để đặt nốt khớp tiếng trống, vocal, giữ rõ khoảng nghỉ và độ nổ của đoạn Drop. Chế độ phụ Andamiro Pattern ghép theo khối mẫu cổ điển.

- Mode, "Chế độ", mặc định: Pump-Single từ S8 đến S23.
  Chọn nhảy đơn 5 nút từ S8 đến S23, hoặc Co-op x2 gồm 10 nút cho 2 người, "Cấp 1 khoảng S9 đến Cấp 5 khoảng S18 mỗi người".

- Style, "Phong cách", mặc định: Auto, "tự nhận từ nhạc".
  Tự nhận diện nhạc Chill, K-Pop Vocal, EDM Hardcore. Chỉ đổi tay nếu muốn ép cảm giác bài nhẹ hơn hoặc sung hơn.

- Drop Skills, "Skill Drop", mặc định: Không tích, "tự dùng chế độ MIX".
  Chọn kỹ năng bung riêng ở đoạn Drop, "phần mở bài và Verse luôn giữ đều để làm nóng chân". Có thể tích kết hợp nhiều ô cùng lúc:
  - Run & Stair: Luồng chạy tam giác, vòng cung mượt qua nút tâm.
  - Drill & Jack: Chuỗi drill dồn nhịp 6 đến 8 nốt và mini-jack dứt khoát.
  - Bracket & Jump: Kẹp 2 nút 1 chân qua tâm và Jump đa dạng.
  - Longnote: Giữ cây Hold dài kết hợp dậm chân còn lại và chuỗi Hold nối đuôi.

- Gimmick, mặc định: Standard Andamiro.
  Hiệu ứng tốc độ, ẩn hiện nhẹ kiểu máy arcade. Chọn Off nếu muốn chơi thuần không hiệu ứng.

- Beat Bounce, "Nảy theo Beat", mặc định: Tắt.
  Tùy chọn riêng: khi tích vào sẽ tắt Gimmick thường và chỉ dùng hiệu ứng nảy nhẹ màn hình theo tiếng Kick, Bass, "giữ nguyên sync 0ms".

- AI Director, mặc định: Tắt.
  Không bắt buộc. App chạy 100% offline mà không cần API Key.

---

Dev by GreatMan
"""


def main() -> None:
    if not os.path.isdir(DIST_DIR):
        raise SystemExit(f"Khong tim thay thu muc build: {DIST_DIR}")

    # 1. Xóa thư mục output/log tạm nếu có trước khi nén
    for junk in ("output", "error_traceback.log"):
        jp = os.path.join(DIST_DIR, junk)
        if os.path.isdir(jp):
            shutil.rmtree(jp)
        elif os.path.isfile(jp):
            os.remove(jp)

    # 2. Kiểm tra an toàn: không lộ mã nguồn src/*.py và không lộ API key
    leaked = []
    for r, _, fs in os.walk(DIST_DIR):
        for fn in fs:
            rel = os.path.relpath(os.path.join(r, fn), DIST_DIR).lower()
            if "ai_keys.json" in rel or "gemini_key.json" in rel:
                leaked.append(rel)
            if fn.endswith(".py") and (rel.startswith("_internal\\src") or rel.startswith("src")):
                leaked.append(rel)
    if leaked:
        raise SystemExit(f"Phat hien file nhay cam bi lot vao goi: {leaked}")

    # 3. Ghi hướng dẫn sử dụng tiếng Việt sạch ngay cạnh file .exe
    guide_path = os.path.join(DIST_DIR, "HUONG_DAN_SU_DUNG.txt")
    with open(guide_path, "w", encoding="utf-8") as fh:
        fh.write(GUIDE_TEXT)

    # 4. Nén toàn bộ thư mục thành 1 file .zip duy nhất sẵn gửi
    if os.path.exists(ZIP_PATH):
        os.remove(ZIP_PATH)
    file_count = 0
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for r, _, fs in os.walk(DIST_DIR):
            for fn in sorted(fs):
                full_p = os.path.join(r, fn)
                arc_p = os.path.join("AutoGenerateChartPIU", os.path.relpath(full_p, DIST_DIR))
                zf.write(full_p, arc_p)
                file_count += 1

    zip_mb = os.path.getsize(ZIP_PATH) / 1048576.0
    print(f"PACKAGED OK: {ZIP_PATH} ({zip_mb:.1f} MB, {file_count} files)")


if __name__ == "__main__":
    main()
