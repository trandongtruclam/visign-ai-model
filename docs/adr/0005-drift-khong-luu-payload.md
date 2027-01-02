# Drift proxy không lưu payload người dùng

Đề cương mục 3.2.6 đòi cảnh báo suy giảm hoặc dấu hiệu Drift proxy. Đề cương cấm log video gốc. Alert hiện tại dùng confidence, hand presence, accuracy bài luyện; chưa có reference từ tập train.

Giữ Drift proxy hiện có, thêm reference từ phân bố tập train đã lưu artifact. Không lưu keypoint hay video người dùng. Alert chỉ là tín hiệu điều tra, không kích hoạt Continuous Training.

## Considered Options

- Dừng ở proxy hiện có, không thêm reference
- Lưu payload inference để so drift đầy đủ
