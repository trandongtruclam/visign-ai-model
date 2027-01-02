# Serverless đối chứng tối thiểu

Đề cương mục 3.2.5, 3.2.7 và mục 8 đòi so API truyền thống, Serverless và Kubernetes. Chưa có số Serverless. Image phục vụ gồm PyTorch CPU và MediaPipe.

Làm bản đối chứng tối thiểu cùng image, không nhận traffic người học: đo cold start, p95, error rate; ghi chi phí nếu lấy được. Nếu image không vừa nền tảng đã chọn thì dừng và ghi giới hạn kèm lý do kỹ thuật, không bịa số.

## Considered Options

- Bỏ Serverless, chỉ ghi hạn chế, không đo
- Đưa Serverless vào production nhận traffic thật
