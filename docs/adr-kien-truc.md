# ADR: Kiến trúc ViSign trên AWS

Bản đọc khóa luận nằm ở `docs/adr-kien-truc.md` trong thư mục cha. File này giữ cùng nội dung trong repo model.

Ngày gốc: 2026-12-07. Sửa 2026-12-29: cửa train và đăng ký model là pipeline tự viết, không dùng SageMaker. Sửa 2027-01-02: mô tả khớp mã đang chạy và đề cương chính thức ngày 15/9/2026. Đề cương không chia việc thành mức bắt buộc và làm sau. Canary, Drift proxy và Serverless đối chứng là việc đề cương.

Khóa luận một tác giả: Trần Đồng Trúc Lam. Bảng 16 tuần có hai cột Sinh viên 1 và Sinh viên 2; hai cột đó chỉ là phân rã việc MLOps và hạ tầng, không phải hai người bảo vệ.

Runtime bảo vệ là Jenkins gọi pipeline tự viết, với Model Registry trên S3. ClearML là tài liệu tham khảo trong đề cương. GitHub Actions nằm trên repo `visign` (`web-ci`, `ml-pipeline`, `release`) và là CI phụ. Chúng không thay Jenkins làm đường phát hành model.

Baseline inference một process đã đo ngày 2026-12-08 (`docs/baseline.md`). Số đó là prior measurement, không thay các nhóm thí nghiệm bảo vệ còn thiếu.

## Git root

Ba repo tách nhau. Terraform không nằm trong repo web hay repo model. Thư mục `docs/` không có git.

| Thành phần | Git root | Image / state |
| --- | --- | --- |
| Web Next.js | `visign/` | ECR `visign-web` |
| Model FastAPI | `ai-model/` | ECR `visign-model`, checkpoint phục vụ `artifacts/lstm_150.pt` |
| Terraform | `infra/aws/` | State S3, ngoài hai repo trên |
| Kế hoạch, ADR cha, đề cương | `docs/` ở thư mục cha | Không thuộc git của ba repo |

Overlay staging ghim tên ECR và để tag `set-by-staging-up`; Jenkins ghi digest lúc deploy. Overlay prod vẫn để tag `pending`. Jenkins hiện apply image bằng `kubectl set image`. Argo CD chưa phải thành phần apply prod.

## Đã chọn

- AWS `ap-southeast-2`, Terraform, VPC hai AZ, subnet public cho ALB, subnet private cho node và RDS.
- EKS 1.33, node group private. IRSA tách Jenkins, Argo, External Secrets, web, model, ADOT, AWS Load Balancer Controller.
- ECR `visign-web` và `visign-model`: tag bất biến, scan on push, giữ 10 image.
- RDS PostgreSQL Multi-AZ là database chính. App đọc `DATABASE_URL` kiểu Postgres thường qua `drizzle-orm/node-postgres`. Neon chỉ là đích DR, chưa nhận traffic khi RDS còn sống.
- S3 artifact mã hóa KMS. Dataset ở `datasets/<version>/`, checkpoint và metadata ở `models/<version>/`, trạng thái registry ở `registry/registry.json`.
- External Secrets đổ parameter SSM vào Secret `web-secrets`. YAML không chứa giá trị bí mật.
- ALB chỉ có path `/` tới Service `web:3000`. WAF chặn một IP vượt 1000 request trong 5 phút. `model-api` là ClusterIP cổng 8000.
- Pipeline tự viết trong `ai-model` là cửa Continuous Training, Quality Gate và Model Registry. Jenkins và máy local gọi cùng lệnh `python -m mlops.pipeline`.
- Train BiLSTM chạy trên CPU, seed cố định. Job train là bước của Jenkins, đọc dataset trên S3, ghi artifact về S3.
- Living service: bản qua Quality Gate mới được phục vụ; bản lỗi có rollback về digest Approved trước đó.

## Đã bỏ

- SageMaker Pipelines, SageMaker Model Registry, SageMaker training job. Mentor chốt ngày 2026-12-29: tự build vòng train và registry. Đề cương đòi pipeline tái lập, Quality Gate và metadata; không đòi SageMaker.
- SageMaker Serverless Inference. Serverless đối chứng, nếu đo, dùng cùng image phục vụ trên phương án container AWS đầu tiên chạy được image hiện tại. Không nhận traffic người học. Không bịa số.
- Neon làm database đang ghi. App local vẫn đọc `.env` cho đến lần cắt traffic.
- GHCR và Ingress nginx trên cụm AWS. Kind/local vẫn dùng manifest base với nginx.
- Đổi tên trạng thái Model Registry trong mã. Mã giữ Pending, Approved, Rejected.

## Việc đề cương còn trên mã, chưa khép

Các mục này không bị xếp “làm sau”. Chúng là khoảng trống còn lại so với đề cương và spec #1.

- Canary: cây làm việc có `ci/canary.sh`, `ci/canary.env` và Deployment `model-api-canary`. `Jenkinsfile` model chưa gọi Canary. Đường Jenkins hiện tại là train, Quality Gate, build, scan, deploy rolling, Smoke test schema.
- Drift proxy: metric confidence, hand presence, accuracy bài luyện và alert `visign-drift` đã có. Alert ghi là tín hiệu điều tra. Chưa có artifact reference từ tập train. Alert không kích hoạt Continuous Training. Log không lưu video hay keypoint người học.
- Serverless đối chứng: chưa có số cold start, p95, error rate.
- Published baseline: chưa công bố bằng cách đo lại checkpoint đang phục vụ trên tập test Source-disjoint split hiện tại. Sàn `min_macro_f1 = 0.40` trong `mlops/thresholds.json` không phải Published baseline. Spec #1 đánh dấu số lịch sử 0.4444 là điểm bị leak, không dùng làm mốc chất lượng. `ai-model/docs/EVAL_REPORT.md` vẫn in 0.4444 kèm 18 mẫu và 18/274 lớp, chưa gắn nhãn leak.
- Quality Gate hiện kiểm load, NaN/Inf, mapping lớp, input width 628, split leak, macro-F1 và latency theo file ngưỡng đã commit. Pipeline truyền ngưỡng đó vào Gate. Smoke test schema chạy sau deploy, chưa nằm trong Gate. Gate chưa so cấu hình MediaPipe train và serve. Gate chưa từ chối tập test rỗng bằng một mục riêng.
- Dataset version hiện là tên thư mục cộng `dataset_hash` từ content hash của manifest và `splits.json`. Mục 5.1 đòi băm thêm mã tiền xử lý, tham số augment và thời điểm tạo.
- Metadata ghi commit, dataset hash, seed, hyperparameter, library versions, metric, cờ synthetic/rehearsal. `precision_weighted` và `recall_weighted` đang cùng lấy từ weighted F1. Chưa ghi thời điểm bắt đầu, kết thúc và wall-clock train. `image_digest` để trống đến khi Jenkins build.
- Lần `--rehearsal` ghi macro-F1 nhưng không chặn, và gắn cờ rehearsal. Promote chưa chặn rehearsal lên Approved.
- Hai lần train cùng commit, dataset version và seed chưa được đo lại cho bộ bảo vệ.

## Hạ tầng còn hoãn, ngoài bảy mục tiêu MLOps

- DMS, alarm lag, runbook failover. Làm khi app đã ghi RDS ổn định, để CDC không lệch chiều.
- ACM và HTTPS. Account chưa có hosted zone Route53. ALB đang nghe HTTP 80.
- Backup RDS dài hơn 1 ngày và CMK cho RDS. Free Tier từ chối retention dài. Đổi CMK phải tạo lại instance. Artifact S3 vẫn dùng CMK.
- RDS Proxy. Bật khi cắt `DATABASE_URL`.
- Stripe. Hai parameter SSM vẫn là placeholder.
- Trace phân tán.

## Hiện trạng Living service trên mã

### Continuous Training và Jenkins

`ai-model/Jenkinsfile` chạy trên EKS, `disableConcurrentBuilds()`. Trigger: poll SCM mỗi 15 phút, cron thứ Hai, hoặc chạy tay. Các stage: lấy dataset và registry từ S3; `ci/train.sh` (cài dependency, `unittest`, `pipeline run`, `registry release`); build image Kaniko; ghi digest; scan ECR; `ci/deploy.sh`. Bản Rejected dừng trước build image. Registry được sync lại S3 khi job kết thúc. Deploy hoặc Smoke test schema fail thì restore image cũ và `registry abort`.

Jenkins model chưa có stage lint riêng. Unit test chạy trong `ci/train.sh`.

### Quality Gate

`mlops/gate.py` ghi `gate_report.json`. Fail thì bản Pending không được release và vào Rejected. Ngưỡng nằm trong `mlops/thresholds.json`, đổi phải commit. `--rehearsal` dùng để tập luồng phát hành.

### Model Registry

File `registry/registry.json`, trạng thái Pending, Approved, Rejected. Alias `staging` và `production` map về Approved. Promote bản mới thì bản Approved cũ hạ về Pending. Synthetic không lên Approved trừ `--allow-synthetic`. Release từ chối Pending kém Approved trên cùng `dataset_hash`. Rollback đòi Quality Gate đã pass. `ci/rollback.sh` đòi `image_digest`. History ghi register, promote, Rejected, rollback. Digest ghi vào `metadata.json`, không thành một dòng history riêng.

Con trỏ local hiện tại: `real-1ep-s42` đang Approved. Bản đó train 1 epoch, macro-F1 supported 0.0 trên 18 mẫu test. Registry reason là `smoke release: real data, 1 epoch, macro-F1 threshold unlocked`. Metadata không có cờ rehearsal. Bản này không phải Published baseline.

### Serving, metric, Drift proxy, rollback

Model FastAPI có `/healthz`, `/readyz`, `/metadata`, `/api/predict`, `/api/predict-keypoints`, `/metrics`. Probe, HPA, PDB, rolling `maxUnavailable: 0` nằm trong manifest `visign/deploy/k8s`. Metric Prometheus: request, latency từng chặng, error, CPU/memory process, model version, confidence, hand presence, sign attempts. Dashboard Grafana và alert nằm ở `visign/deploy/monitoring` và `visign/deploy/k8s/monitoring`.

Rollback local trên kind ngày 2026-12-30 đo 92–100 giây. Đó là prior measurement.

### Canary

Script so 100 request với bản đang chạy, rồi mở traffic 30 giây. Ngưỡng: error 1%, p95 ratio 1.5, slack 50 ms. Fail thì scale Canary về 0, Deployment chính giữ digest cũ. Chưa nằm trên Jenkinsfile.

## Mapping Model Registry

Mã không đổi tên. Khóa luận đọc theo bảng này.

| Tên trong mã | Nghĩa khóa luận / đề cương |
| --- | --- |
| Pending | candidate: bản ứng viên đã đăng ký, chưa phục vụ |
| Approved | con trỏ phục vụ hiện tại, dùng chung cho staging và production trên cụm này |
| Rejected | không phát hành vì Quality Gate, release, hoặc deploy thất bại |
| Approved cũ hạ về Pending | archived |

Rejected không phải archived. Cụm hiện tại không có hai con trỏ staging và production độc lập.

## Bảy mục tiêu cụ thể

| Mục tiêu đề cương | Đã có | Còn thiếu | Giới hạn |
| --- | --- | --- | --- |
| 1. Phân tích hệ thống hiện có | Baseline 2026-12-08, `PIPELINE.md`, research MLOps, ADR này | — | Model là workload của Living service, không phải đóng góp thuật toán mới |
| 2. Kiến trúc Cloud-native | Container web và model, probe, secret, S3 artifact, ECR, EKS | Overlay prod còn tag `pending`; Argo CD chưa apply prod | HTTPS/ACM chưa có hosted zone |
| 3. Pipeline dữ liệu và train | `check-data`, Source-disjoint split, augment chỉ tập train, train, evaluate, metadata một phần | Hash dataset version đủ mục 5.1; precision/recall đúng nghĩa; wall-clock train | Không thu dataset lớn, không đổi kiến trúc model |
| 4. CI/CD | Jenkins model: test, train, Quality Gate, release, build, scan, deploy, Smoke test schema, rollback | Canary trên Jenkinsfile; Quality Gate khóa Published baseline; Smoke test schema trong Quality Gate; so MediaPipe train/serve | GitHub Actions trên repo `visign` là CI phụ, kể cả workflow model |
| 5. Kubernetes và Serverless đối chứng | Probe, limit, rolling, HPA, PDB | Số Serverless đối chứng, hoặc biên bản dừng kỹ thuật | Serverless đối chứng không nhận traffic người học; không dùng SageMaker Serverless |
| 6. Giám sát và Drift proxy | Metric serving, dashboard, alert latency/error, Drift proxy confidence/hand presence/accuracy bài luyện | Artifact reference từ phân bố tập train cho hand presence và confidence | Không lưu payload người học; không có nhãn online; alert không phải concept drift đã xác nhận; alert không kích hoạt Continuous Training |
| 7. Đánh giá định lượng | Prior measurement: baseline 2026-12-08; rollback local 92–100 s ngày 2026-12-30 | Nhóm thí nghiệm 1, 3, 4, 5 và cánh Serverless đối chứng cho bộ bảo vệ | Tập test 18 mẫu, 18/274 lớp có support, 256 lớp không chấm được. Không train lại để cứu accuracy |

Chi tiết mapping nằm ở `docs/mapping-de-cuong-ma.md`.

## Well-Architected, phần đang áp

- Vận hành: probe `/healthz` và `/readyz`, rolling `maxUnavailable: 0`, log có request id và model version, Terraform là chỗ tạo resource.
- Bảo mật: node private, Pod non-root, model `readOnlyRootFilesystem`, IRSA, secret ngoài git, WAF, network policy, log không chứa video hay keypoint.
- Độ tin cậy: RDS Multi-AZ, deletion protection, PDB. Neon là phương án mất cả dịch vụ RDS, chưa diễn tập. Rollback model đòi digest Approved trước đó.
- Hiệu năng: HPA web CPU 70% (1–3), model CPU 60% (1–6). Ngưỡng giữ nguyên sau baseline 2026-12-08. Một process đầy CPU ở 5 request đồng thời.
- Chi phí: một NAT, node `m7i-flex.large` vì `t3.large` không thuộc Free Tier, backup RDS 1 ngày. Train trên CPU trong cụm, không mở training job managed.

## Hợp đồng đang chạy

Web gọi model ở `MODEL_SERVER_URL` (trong cụm: `http://model-api:8000`).

- `POST /api/detect-sign` nhận `video` và `targetSign`. Phản hồi có `isCorrect`, `confidence`, `detectedSign`, `modelVersion`, `requestId`, `allPredictions`. Header `x-request-id` được chuyển sang model.
- `POST /api/predict` nhận file video. Trả `predictions` (tối đa `TOP_K`, mỗi phần tử `label` và `probability`) và `model_version`. Video quá lớn: 413. Không có frame, quá nhiều frame, hoặc lệch chiều feature: 422. Model chưa nạp: 503.
- `POST /api/predict-keypoints` nhận `{ "keypoints": [ { "pose", "left_hand", "right_hand", "face" } ] }`. Dưới `MIN_FRAMES` hoặc sai chiều: 422. Cùng schema top-k với `/api/predict`.
- `GET /healthz` chỉ báo process sống. `GET /readyz` của model trả 200 khi checkpoint đã nạp, 503 khi chưa. Web `/healthz` và `/readyz` không đi qua Clerk.
- Database: `db/drizzle.ts` dùng `pg` và `drizzle-orm/node-postgres`. Chuỗi chứa `neon.tech` hoặc `rds.amazonaws.com` thì bật TLS. RDS PostgreSQL 16 đang `rds.force_ssl=1`. App local vẫn đọc `.env`. Secret trên cụm `/visign-staging/database-url` trỏ RDS.

Biến model đọc từ môi trường: `CHECKPOINT_PATH` (mặc định `/app/artifacts/lstm_150.pt` trong image), `ENABLE_WEB_UI`, `TARGET_FRAMES`, `MIN_FRAMES`, `MAX_FRAMES`, `MAX_VIDEO_BYTES`, `TOP_K`, `TORCH_NUM_THREADS`. Trên staging `ENABLE_WEB_UI=false` và `MODEL_MOCK_FALLBACK=false`.

Mỗi request model ghi một dòng: request id, method, path, status, `duration_ms`, model version, loại lỗi, rồi `upload_ms`, `read_ms`, `decode_ms`, `mediapipe_ms`, `preprocess_ms`, `infer_ms`, `serialize_ms` khi chặng đó chạy. Không ghi video, keypoint, hay payload.

## Hợp đồng pipeline tự viết

Lệnh điều phối nằm trong kho `ai-model`. Jenkins và máy local gọi cùng lệnh.

1. Validate manifest dataset trên S3 hoặc trên đĩa. Dataset lỗi thì dừng mã 2.
2. Chia tập theo video nguồn, ghi `splits.json`, trước khi augment.
3. Augment chỉ tập train.
4. Train BiLSTM trên CPU, seed cố định.
5. Evaluate macro-F1, precision, recall, confusion matrix.
6. Quality Gate. Fail thì ghi Rejected, không tạo digest phục vụ.
7. Register metadata: commit, dataset hash, seed, hyperparameter, phiên bản thư viện, metric. Image digest ghi sau khi build.
8. `registry release` đưa Pending lên Approved nếu không kém bản Approved trên cùng dataset hash. Pod model đọc artifact của bản Approved đã export.

Hai lần train cùng commit, cùng dataset version, cùng seed: lệch macro-F1 supported không quá 1 điểm phần trăm. Phép đo đó chưa nằm trong bộ số bảo vệ.

## Báo cáo model yếu

Tập test hiện tại 18 mẫu, 18/274 lớp có support, 256 lớp không chấm được. Quality Gate chứng minh kiểm soát quy trình, không chứng minh chất lượng toàn bộ từ vựng. Không hứa lần train sau sẽ tăng Accuracy.
