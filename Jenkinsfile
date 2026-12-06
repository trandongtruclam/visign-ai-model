// Model image. Same contract as the web Jenkinsfile: immutable tag, scan, pin Deployment/model-api.
// MediaPipe is pinned in requirements-serve.txt. The pose landmark files are downloaded in the Dockerfile.
// Do not run until this commit is on the remote. A build from an older commit will roll staging backwards.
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
    - name: kaniko
      image: gcr.io/kaniko-project/executor:v1.23.2-debug
      command: ["sleep", "infinity"]
      volumeMounts: [{name: shared, mountPath: /shared}]
      resources:
        requests: {cpu: "1", memory: "2Gi"}
        limits: {cpu: "2", memory: "4Gi"}
    - name: aws
      image: public.ecr.aws/aws-cli/aws-cli:2.22.35
      command: ["sleep", "infinity"]
      volumeMounts: [{name: shared, mountPath: /shared}]
      resources:
        requests: {cpu: "100m", memory: "256Mi"}
        limits: {cpu: "500m", memory: "512Mi"}
    - name: kubectl
      image: bitnamilegacy/kubectl:1.33.4
      command: ["sleep", "infinity"]
      volumeMounts: [{name: shared, mountPath: /shared}]
      resources:
        requests: {cpu: "50m", memory: "128Mi"}
        limits: {cpu: "200m", memory: "256Mi"}
"""
    }
  }

  environment {
    AWS_REGION = "ap-southeast-2"
    REGISTRY   = "121728644258.dkr.ecr.ap-southeast-2.amazonaws.com"
    IMAGE      = "visign-model"
  }

  stages {
    stage("build and push") {
      steps {
        container("kaniko") {
          sh '''
            set -eu
            TAG="jenkins-${GIT_COMMIT}"
            /kaniko/executor \
              --context="${WORKSPACE}" \
              --dockerfile="${WORKSPACE}/Dockerfile" \
              --destination="${REGISTRY}/${IMAGE}:${TAG}" \
              --digest-file=/shared/digest
            echo "${TAG}" > /shared/tag
          '''
        }
      }
    }
    stage("scan") {
      steps {
        container("aws") {
          sh '''
            set -eu
            TAG="$(cat /shared/tag)"
            aws ecr wait image-scan-complete \
              --region "${AWS_REGION}" \
              --repository-name "${IMAGE}" \
              --image-id "imageTag=${TAG}" || true
            aws ecr describe-image-scan-findings \
              --region "${AWS_REGION}" \
              --repository-name "${IMAGE}" \
              --image-id "imageTag=${TAG}" \
              --query "imageScanFindings.findingSeverityCounts" \
              --output text
          '''
        }
      }
    }
    stage("pin staging") {
      steps {
        container("kubectl") {
          sh '''
            set -eu
            DIGEST="$(cat /shared/digest)"
            kubectl set image deployment/model-api \
              "model-api=${REGISTRY}/${IMAGE}@${DIGEST}" -n visign
            kubectl rollout status deployment/model-api -n visign --timeout=300s
          '''
        }
      }
    }
  }
}
