# Mapping đề cương và mã

Bản đọc khóa luận nằm ở `docs/mapping-de-cuong-ma.md` trong thư mục cha. File này giữ cùng nội dung trong repo model.

Ngày: 2027-01-02. Đọc cùng `docs/adr-kien-truc.md` và `ai-model/GLOSSARY.md`. Mã giữ Pending, Approved, Rejected. Không đổi tên registry.

Khóa luận một tác giả: Trần Đồng Trúc Lam. Hai cột tuần trong đề cương chỉ là phân rã việc MLOps và hạ tầng.

Runtime bảo vệ: Jenkins, pipeline tự viết, Model Registry trên S3. ClearML là tài liệu tham khảo trong đề cương. GitHub Actions trên repo `visign` (`web-ci`, `ml-pipeline`, `release`) là CI phụ. Argo CD chưa apply image; Jenkins đang `kubectl set image`.

## Mapping Model Registry

| Tên trong mã | Nghĩa khóa luận / đề cương |
| --- | --- |
| Pending | candidate |
| Approved | con trỏ phục vụ hiện tại cho staging và production |
| Rejected | không phát hành |
| Approved cũ hạ về Pending | archived |

Rejected không gộp với archived. Alias `staging` và `production` trong lệnh promote map về Approved.

## Bảy mục tiêu cụ thể

| Mục tiêu | Đã có | Còn thiếu | Giới hạn |
| --- | --- | --- | --- |
| 1. Phân tích hệ thống hiện có | `docs/baseline.md` 2026-12-08, pipeline docs, research, ADR kiến trúc | — | Đóng góp là Living service, không phải thuật toán nhận dạng mới |
| 2. Cloud-native | Dockerfile, probe, secret, S3, ECR, EKS, HPA | Prod overlay còn tag `pending`; Argo CD chưa là applier | ACM/HTTPS chưa có hosted zone |
| 3. Pipeline dữ liệu và train | Data check, Source-disjoint split, train, evaluate, metadata một phần | Dataset version đủ mục 5.1; precision/recall tách khỏi weighted F1; wall-clock train | Không đổi kiến trúc model, không thu dataset lớn |
| 4. CI/CD | Jenkins model gọi cùng lệnh pipeline; Quality Gate; release; build; scan; deploy; Smoke test schema; rollback | Canary trên Jenkinsfile; Published baseline khóa Quality Gate; Smoke test schema trong Quality Gate; skew MediaPipe | Lint model chưa là stage Jenkins riêng; GitHub Actions là CI phụ |
| 5. Kubernetes và Serverless đối chứng | Readiness, liveness, limit, rolling, HPA | Số Serverless đối chứng hoặc lý do dừng kỹ thuật | Không đưa Serverless vào traffic người học |
| 6. Giám sát và Drift proxy | Metric, dashboard, alert; Drift proxy không lưu payload; alert không kích hoạt Continuous Training | Artifact reference từ phân bố tập train cho hand presence và confidence | Không có nhãn online; alert không phải concept drift đã xác nhận |
| 7. So sánh định lượng | Prior measurement: baseline 2026-12-08; rollback local 92–100 s ngày 2026-12-30 | Nhóm 1, 3, 4, 5 và Serverless đối chứng cho bộ bảo vệ | 18 mẫu test, 18/274 lớp có support, 256 lớp không chấm được. Spec #1 đánh dấu 0.4444 là điểm leak; `EVAL_REPORT.md` chưa gắn nhãn đó. Không phải Published baseline |

## Việc đề cương chưa khép trên mã

- Canary có script trên cây làm việc và Deployment phụ, chưa nằm trên `ai-model/Jenkinsfile`.
- Drift proxy chưa có reference từ tập train.
- Serverless đối chứng chưa đo.
- Quality Gate chưa khóa Published baseline, chưa kiểm Smoke test schema trước release, chưa so MediaPipe train/serve.
- Continuous Training không tự chạy từ alert Drift proxy.
