# Pipeline tự viết

Jenkins và máy local gọi cùng lệnh, từ thư mục `ai-model/`.

```bash
python -m mlops.pipeline check-data
python -m mlops.pipeline run --synthetic --register --epochs 2
python -m mlops.pipeline registry show
python -m mlops.pipeline run --data-dir dataset/keypoints-v2 --register --epochs 60
python -m mlops.pipeline registry promote <version> --to Approved --reason "gate passed"
python -m mlops.pipeline registry export Approved --out artifacts
python -m mlops.pipeline registry rollback <version> --reason "smoke failed"
python -m mlops.pipeline registry release <version> --out artifacts
python -m mlops.pipeline registry digest <version> sha256:<digest>
python -m mlops.pipeline registry abort <version> --previous <old> --reason "deploy failed"
```

`--corrupt-checkpoint` cắt file trọng số sau khi train để tạo một bản `Rejected` cố ý.

Bản synthetic qua cổng thì vào `Pending`. Lệnh `promote --to Approved` từ chối synthetic, trừ khi có `--allow-synthetic`.

`check-data` kiểm tra dataset mà không train. `run` luôn gọi bước này trước, dataset lỗi thì dừng với mã 2.

Ngưỡng macro-F1 và độ trễ nằm trong `mlops/thresholds.json`, muốn đổi phải commit. `--rehearsal` dùng để tập luồng release: macro-F1 vẫn được ghi nhưng không chặn, và model bị đánh dấu `rehearsal` trong metadata.

## Jenkins

`Jenkinsfile` chạy toàn bộ luồng trên EKS:

1. Tải `s3://<artifacts>/datasets/<DATASET_VERSION>/` và `s3://<artifacts>/registry/`.
2. `ci/train.sh` kiểm tra dữ liệu, train, chấm điểm, rồi `registry release`. Bản không qua cổng hoặc kém bản Approved trên cùng dữ liệu bị ghi `Rejected` và build dừng.
3. Build image, đẩy ECR, ghi digest vào registry.
4. `ci/deploy.sh` cập nhật `model-api`, gọi `/metadata` và `/api/predict-keypoints`. Lỗi thì trả lại image cũ và `registry abort`.
5. Registry luôn được lưu lại S3 khi build kết thúc.

Job chạy khi có commit mới trên `main` (kiểm tra mỗi 15 phút), hằng tuần vào thứ Hai, hoặc bấm tay. Lịch chỉ có hiệu lực sau lần chạy đầu tiên. Chạy thử nhanh: `EPOCHS=1`, `N_AUGMENT=5`, bật `REHEARSAL`.

Cách dựng cụm, tạo job, đọc kết quả và rollback nằm trong `docs/RUNBOOK_ONBOARDING.md` (thư mục `docs/` cạnh `ai-model/`).
