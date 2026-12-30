// Put an earlier released model back. Leave VERSION empty to list the versions.
// The registry in S3 changes only after the old image is serving and has passed the smoke test.
// Do not run it while visign-model is running: that job uploads the registry copy it took at its start.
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
        requests: {cpu: "100m", memory: "128Mi"}
        limits: {cpu: "500m", memory: "512Mi"}
    - name: aws
      image: public.ecr.aws/aws-cli/aws-cli:2.22.35
      command: ["sleep", "infinity"]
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
    string(name: 'VERSION', defaultValue: '', description: 'Model version to restore, empty to list them')
    string(name: 'REASON', defaultValue: '', description: 'Written to the registry history')
  }

  options {
    disableConcurrentBuilds()
    timeout(time: 30, unit: 'MINUTES')
  }

  // Values set globally in Jenkins win, see deploy/local/jenkins-values.yaml in the visign repo.
  environment {
    AWS_REGION = "ap-southeast-2"
    AWS_DEFAULT_REGION = "ap-southeast-2"
    REGISTRY   = "${env.REGISTRY ?: '121728644258.dkr.ecr.ap-southeast-2.amazonaws.com'}"
    IMAGE      = "visign-model"
    ARTIFACTS  = "${env.ARTIFACTS ?: 'visign-staging-artifacts-121728644258'}"
  }

  stages {
    stage("fetch registry") {
      steps {
        container("aws") {
          sh '''
            set -eu
            case "${VERSION}" in *[!A-Za-z0-9._-]*|.*) echo "invalid VERSION"; exit 1;; esac
            rm -rf registry
            aws s3 cp "s3://${ARTIFACTS}/registry/registry.json" registry/registry.json --only-show-errors
            [ -n "${VERSION}" ] || exit 0
            for f in metadata.json gate_report.json; do
              aws s3 cp "s3://${ARTIFACTS}/registry/models/${VERSION}/$f" "registry/models/${VERSION}/$f" --only-show-errors
            done
          '''
        }
      }
    }
    stage("list versions") {
      when { expression { !params.VERSION } }
      steps {
        container("python") {
          sh 'python ci/rollback_plan.py registry'
        }
      }
    }
    stage("roll back") {
      when { expression { params.VERSION } }
      steps {
        container("python") {
          sh 'python ci/rollback_plan.py registry "$VERSION" "$REASON" /shared'
        }
        container("kubectl") {
          sh 'sh ci/deploy.sh'
        }
        container("aws") {
          sh 'aws s3 cp registry/registry.json "s3://${ARTIFACTS}/registry/registry.json" --only-show-errors'
        }
      }
    }
  }
}
