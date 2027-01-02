# Visign MLOps

Ngôn ngữ vòng đời mô hình nhận dạng ngôn ngữ ký hiệu tiếng Việt: từ tập dữ liệu và lần huấn luyện đến bản được phép phục vụ.

## Language

**Living service**:
Dịch vụ suy luận có vòng đời được kiểm soát: dữ liệu mới có thể kích hoạt huấn luyện, bản đạt cổng mới được phục vụ, bản lỗi có thể khôi phục.
_Avoid_: static asset, dead code, mô hình nhúng tĩnh

**Continuous Training**:
Lần chạy lại chuỗi kiểm tra dữ liệu, tiền xử lý, huấn luyện và đánh giá khi mã, manifest dữ liệu, lịch, hoặc lệnh tay kích hoạt.
_Avoid_: auto retrain từ alert, feedback loop đầy đủ

**Quality Gate**:
Điểm kiểm soát bắt buộc giữa huấn luyện và phát hành. Bản không đạt không được chuyển sang trạng thái phục vụ.
_Avoid_: unit test, smoke test đứng một mình, ngưỡng chỉnh sau khi xem kết quả

**Published baseline**:
Mốc chỉ số đã công bố trước lần đo hoặc lần phát hành, dùng để Gate quyết định “không thấp hơn”.
_Avoid_: 0.40 mặc định, số leak, threshold unlocked

**Model Registry**:
Nguồn chuẩn các phiên bản mô hình, metadata, trạng thái và lịch sử phát hành. Dịch vụ suy luận nhận một phiên bản cụ thể từ đây.
_Avoid_: thư mục artifacts tùy ý, latest

**Pending**:
Bản ứng viên đã đăng ký, chưa phải bản đang phục vụ. Trong khóa luận map với **candidate**; bản **Approved** cũ bị hạ về Pending được mô tả là archived.
_Avoid_: staging, production

**Approved**:
Bản đủ điều kiện phục vụ. Cụm hiện tại dùng một con trỏ Approved cho cả staging và production.
_Avoid_: production riêng, staging riêng

**Rejected**:
Bản không được phát hành vì Gate, release, hoặc deploy thất bại.
_Avoid_: archived

**Source-disjoint split**:
Phân chia tập theo video nguồn hoặc người ký trước khi tăng cường dữ liệu.
_Avoid_: split sau augment, random split theo mẫu đã tăng cường

**Serverless đối chứng**:
Cánh đo cùng image, không nhận traffic người học, dùng để so độ trễ và chi phí với API một instance và Kubernetes.
_Avoid_: Serverless production, SageMaker Serverless

**Canary**:
Bản mới chạy trên Pod phụ, được so với bản đang phục vụ trước khi thay Deployment chính.
_Avoid_: rolling update, demo script rời

**Drift proxy**:
Tín hiệu điều tra suy giảm hoặc lệch phân bố, gồm confidence, hand presence, accuracy bài luyện. Reference từ tập train thuộc Drift proxy khi artifact đó được lưu; mã hiện tại chưa có artifact đó. Không phải bằng chứng concept drift đã xác nhận và không kích hoạt Continuous Training.
_Avoid_: concept drift đã xác nhận, lưu payload người dùng

**Smoke test schema**:
Kiểm thử sau triển khai rằng API trả `/metadata` và `/api/predict-keypoints` đúng hợp đồng.
_Avoid_: Quality Gate đầy đủ

**candidate**:
Tên đề cương cho bản **Pending**. Không phải trạng thái trong mã.
_Avoid_: staging, production

**staging**:
Tên đề cương. Trên cụm hiện tại map về con trỏ **Approved**, không phải registry stage riêng.
_Avoid_: Pending

**production**:
Tên đề cương. Trên cụm hiện tại map về cùng con trỏ **Approved** với staging.
_Avoid_: Approved thứ hai

**archived**:
Tên đề cương cho bản **Approved** cũ bị hạ về **Pending** khi bản mới được promote. Không phải **Rejected**.
_Avoid_: Rejected

**rehearsal**:
Cờ lần Continuous Training tập luồng phát hành. Macro-F1 được ghi nhưng không chặn. Không phải kết quả chất lượng Approved.
_Avoid_: Published baseline, bản phục vụ

**dataset version**:
Định danh tập dữ liệu của một lần Continuous Training. Mục 5.1 đòi băm manifest, mã tiền xử lý, tham số augment và thời điểm tạo.
_Avoid_: latest, hash chỉ nội dung thô

**Jenkins**:
Runtime bảo vệ: gọi pipeline tự viết, Quality Gate, Model Registry, build image, deploy và Smoke test schema.
_Avoid_: GitHub Actions làm đường phát hành model, ClearML runtime

**GitHub Actions**:
CI phụ trên repo `visign`, gồm workflow web và workflow model. Không phải runtime bảo vệ của model.
_Avoid_: Jenkins

**ClearML**:
Tài liệu tham khảo trong đề cương về pipeline ML. Không phải hệ thống đang chạy để bảo vệ.
_Avoid_: Model Registry, Jenkins

**rollback**:
Đưa lại bản **Approved** trước đó đã có image digest. Bản chưa build không dùng để khôi phục.
_Avoid_: deploy candidate chưa có digest
