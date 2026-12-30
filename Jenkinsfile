// Continuous training and delivery for visign-model.
// S3 dataset -> train -> quality gate -> release -> image -> staging -> smoke test.
// A rejected candidate never produces an image. A failed deploy restores the previous release.
pipeline {
  agent {
    kubernetes {
      yaml """
apiVersion: v1
kind: Pod
spec:
  serviceAccountName: jenkins
  restartPolicy: Never
  volumes:
    - name: shared
      emptyDir: {}
  containers:
    - name: python
      image: python:3.11-slim
      command: ["sleep", "infinity"]
      volumeMounts: [{name: shared, mountPath: /shared}]
      resources:
        requests: {cpu: "500m", memory: "2Gi"}
        limits: {cpu: "2", memory: "5Gi"}
    - name: kaniko
      image: gcr.io/kaniko-project/executor:v1.23.2-debug
      command: ["sleep", "infinity"]
      volumeMounts: [{name: shared, mountPath: /shared}]
      resources:
        requests: {cpu: "250m", memory: "1Gi"}
        limits: {cpu: "2", memory: "5Gi"}
    - name: aws
      image: public.ecr.aws/aws-cli/aws-cli:2.22.35
      command: ["sleep", "infinity"]
      env: [{name: LC_ALL, value: C.UTF-8}]
      volumeMounts: [{name: shared, mountPath: /shared}]
      resources:
        requests: {cpu: "50m", memory: "128Mi"}
        limits: {cpu: "500m", memory: "512Mi"}
    - name: kubectl
      image: alpine/k8s:1.35.0
      command: ["sleep", "infinity"]
      volumeMounts: [{name: shared, mountPath: /shared}]
      resources:
        requests: {cpu: "50m", memory: "128Mi"}
        limits: {cpu: "200m", memory: "256Mi"}
"""
    }
  }

  parameters {
    string(name: 'DATASET_VERSION', defaultValue: 'keypoints-v2', description: 'Prefix under s3://<artifacts>/datasets/')
    string(name: 'EPOCHS', defaultValue: '30')
    string(name: 'N_AUGMENT', defaultValue: '10')
    string(name: 'SEED', defaultValue: '42')
    // Gate thresholds live in mlops/thresholds.json, so changing them takes a commit.
    booleanParam(name: 'REHEARSAL', defaultValue: false, description: 'Practise a release: macro-F1 is recorded but not enforced, and the model is marked')
  }

  triggers {
    cron('H 2 * * 1')
    pollSCM('H/15 * * * *')
  }

  options {
    disableConcurrentBuilds()
    timeout(time: 4, unit: 'HOURS')
  }

  // Values set globally in Jenkins win, see deploy/local/jenkins-values.yaml in the visign repo.
  environment {
    AWS_REGION = "ap-southeast-2"
    AWS_DEFAULT_REGION = "ap-southeast-2"
    REGISTRY   = "${env.REGISTRY ?: '121728644258.dkr.ecr.ap-southeast-2.amazonaws.com'}"
    IMAGE      = "visign-model"
    ARTIFACTS  = "${env.ARTIFACTS ?: 'visign-staging-artifacts-121728644258'}"
    PYTHONUNBUFFERED = "1"
    OMP_NUM_THREADS = "2"
  }

  stages {
    stage("fetch dataset and registry") {
      steps {
        container("aws") {
          sh '''
            set -eu
            case "${DATASET_VERSION}" in ""|*[!A-Za-z0-9._-]*|.*) echo "invalid DATASET_VERSION"; exit 1;; esac
            aws s3 sync "s3://${ARTIFACTS}/datasets/${DATASET_VERSION}" "/shared/dataset/${DATASET_VERSION}" --only-show-errors
            test -n "$(ls -A "/shared/dataset/${DATASET_VERSION}" 2>/dev/null)" || { echo "dataset ${DATASET_VERSION} not found in S3"; exit 1; }
            mkdir -p registry
            aws s3 sync "s3://${ARTIFACTS}/registry" registry --only-show-errors
            touch /shared/fetched
          '''
        }
      }
    }
    stage("check data, train, gate and release") {
      steps {
        container("python") {
          sh 'sh ci/train.sh'
        }
      }
      post {
        always {
          archiveArtifacts artifacts: "reports/data/*.json,registry/registry.json,registry/models/jenkins-${BUILD_NUMBER}-*/gate_report.json,registry/models/jenkins-${BUILD_NUMBER}-*/EVAL_REPORT.md", allowEmptyArchive: true
        }
      }
    }
    stage("build and push") {
      steps {
        container("kaniko") {
          sh '''
            set -eu
            VERSION="$(cat /shared/version)"
            /kaniko/executor ${KANIKO_FLAGS:-} \
              --context="${WORKSPACE}" \
              --dockerfile="${WORKSPACE}/Dockerfile" \
              --destination="${REGISTRY}/${IMAGE}:${VERSION}" \
              --digest-file=/shared/digest
          '''
        }
        container("python") {
          sh 'python -m mlops.pipeline registry digest "$(cat /shared/version)" "$(cat /shared/digest)"'
        }
      }
    }
    stage("scan") {
      steps {
        container("aws") {
          sh '''
            set -eu
            case "$REGISTRY" in *.amazonaws.com) ;; *) echo "image scan needs ECR, skipped"; exit 0;; esac
            TAG="$(cat /shared/version)"
            aws ecr wait image-scan-complete --repository-name "${IMAGE}" --image-id "imageTag=${TAG}" || true
            aws ecr describe-image-scan-findings --repository-name "${IMAGE}" --image-id "imageTag=${TAG}" \
              --query "imageScanFindings.findingSeverityCounts" --output text || echo "no scan findings"
          '''
        }
      }
    }
    stage("deploy and smoke test") {
      steps {
        container("kubectl") {
          sh 'sh ci/deploy.sh'
        }
      }
    }
  }

  post {
    unsuccessful {
      container("python") {
        sh '''
          if [ -f /shared/released ]; then
            python -m mlops.pipeline registry abort "$(cat /shared/released)" \
              --previous "$(cat /shared/previous)" --reason "build or deploy failed in ${BUILD_TAG}"
          fi
        '''
      }
    }
    cleanup {
      container("aws") {
        sh '''
          if [ -f /shared/fetched ] && [ -f registry/registry.json ]; then
            aws s3 sync registry "s3://${ARTIFACTS}/registry" --only-show-errors
          fi
        '''
      }
    }
  }
}
