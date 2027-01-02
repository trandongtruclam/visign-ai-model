# Canary trên đường Jenkins

Nhóm thí nghiệm 4 so Rolling, Canary và triển khai trực tiếp. `ci/canary.sh` và Deployment `model-api-canary` đã có; `Jenkinsfile` model chưa gọi canary.

Gắn `ci/canary.sh` vào Jenkinsfile model và đưa nhóm 4 vào bộ đo nếu còn một lần chạy có số. Không dừng ở demo script rời.

## Considered Options

- Chỉ demo script, không đưa vào Jenkinsfile
- Bỏ canary, chỉ đo rolling update
