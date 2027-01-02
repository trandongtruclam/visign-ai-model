# Giữ tên trạng thái Registry trong mã

Đề cương mục 5.3 dùng candidate, staging, production, archived. Mã đang dùng Pending, Approved, Rejected; alias staging và production đều map về Approved; khi promote bản mới, bản Approved cũ bị hạ về Pending.

Giữ tên trong mã. Khóa luận map: Pending = candidate; Approved = bản đủ điều kiện phục vụ, đang gắn staging và production trên cụm hiện tại; Rejected = không phát hành; Approved cũ hạ về Pending = archived. Không đổi registry trong cửa sổ còn lại.

## Considered Options

- Đổi mã sang đúng bốn tên đề cương
- Giữ mã và không giải thích mapping trong khóa luận
