// ==============================================================================
// Production-Ready Modular Jenkinsfile for IREE RISC-V 64 (RVV / VME) CI/CD
// ==============================================================================
// Repository : https://github.com/Rohan5608/iree
// Improvements over basic Jenkinsfiles:
//   1. skipDefaultCheckout(true): avoids cloning IREE + submodules twice.
//   2. Auto-detects Cron TimerTrigger -> automatically sets STAGE='nightly'
//      even though the manual form default is 'pr'.
//   3. Auto-detects Git Tags (v*.*.*) -> automatically sets STAGE='stable'
//      with Release build optimization.
//   4. Enables persistent CCACHE_DIR across builds so LLVM/IREE rebuilds are fast.
//   5. Executes Stage 3 (Core CTest) & Stage 4 (VME Ukernel CTest) sequentially
//      so `-j $(nproc)` never oversubscribes QEMU on the build agent.
// ==============================================================================

pipeline {
  agent {
    // Replace 'any' with your CI/CD team's dedicated RISC-V cross-build agent label
    // (e.g., 'linux-x64-riscv-cross')
    label 'any'
  }

  options {
    skipDefaultCheckout(true)
    timestamps()
    timeout(time: 120, unit: 'MINUTES')
    buildDiscarder(logRotator(numToKeepStr: '30', artifactNumToKeepStr: '15'))
    disableConcurrentBuilds()
  }

  // ----------------------------------------------------------------------------
  // JENKINS "BUILD WITH PARAMETERS" WEB FORM
  // ----------------------------------------------------------------------------
  parameters {
    choice(
      name: 'STAGE',
      choices: ['pr', 'nightly', 'stable'],
      description: 'Pipeline Stage: pr (fast gate + stable VME tests) | nightly (full Lit/CTest + all VME sweeps) | stable (Release build + strict gate + tarball)'
    )
    string(
      name: 'GIT_REF',
      defaultValue: 'main',
      trim: true,
      description: 'Branch, Tag, or Exact Commit SHA to build from https://github.com/Rohan5608/iree.git (e.g., main, feat/riscv64-rvv-cicd, v1.0.0, or commit SHA)'
    )
    string(
      name: 'IREE_VME_CPU_FEATURES',
      defaultValue: '+m,+a,+f,+d,+v,+zvl256b',
      trim: true,
      description: 'RISC-V target CPU features passed to iree-compile'
    )
    string(
      name: 'QEMU_RISCV64_BIN',
      defaultValue: 'qemu-riscv64',
      trim: true,
      description: 'QEMU binary path (leave empty "" to run natively on a physical RISC-V 64 board)'
    )
    string(
      name: 'RELEASE_VERSION',
      defaultValue: '',
      trim: true,
      description: 'Optional release version (e.g., v1.0.0). If blank on nightly/stable, defaults to <stage>-riscv64-rvv-YYYYMMDD-<short_sha>'
    )
    booleanParam(
      name: 'SKIP_BUILD',
      defaultValue: false,
      description: 'Skip Stage 2 (reuse existing build-host/ and build-riscv64-rvv/ in workspace)'
    )
    booleanParam(
      name: 'SKIP_CORE_TESTS',
      defaultValue: false,
      description: 'Skip Stage 3 (Host Lit, RVV ukernel, and riscv_test.sh CTests)'
    )
    booleanParam(
      name: 'SKIP_VME_SUITE',
      defaultValue: false,
      description: 'Skip Stage 4 (VME Ukernel Conv2D, Unbatched MatMul, and Hybrid Model CTests)'
    )
  }

  // ----------------------------------------------------------------------------
  // NIGHTLY SCHEDULE TRIGGER (20:00 UTC / 01:30 IST)
  // ----------------------------------------------------------------------------
  triggers {
    cron('0 20 * * *')
  }

  environment {
    RISCV_TOOLCHAIN_ROOT  = '/opt/riscv'
    RISCV_SYSROOT         = '/opt/riscv/sysroot'
    CCACHE_DIR            = "${WORKSPACE}/.ccache"
    CMAKE_C_COMPILER_LAUNCHER   = 'ccache'
    CMAKE_CXX_COMPILER_LAUNCHER = 'ccache'
    ARTIFACTS_ROOT        = "${WORKSPACE}/build-ci-artifacts"
    HOST_BUILD_DIR        = "${WORKSPACE}/build-host"
    HOST_INSTALL_DIR      = "${WORKSPACE}/build-host/install"
    RISCV_BUILD_DIR       = "${WORKSPACE}/build-riscv64-rvv"
    IREE_VME_CPU_FEATURES = "${params.IREE_VME_CPU_FEATURES}"
    QEMU_RISCV64_BIN      = "${params.QEMU_RISCV64_BIN}"
  }

  stages {
    // --------------------------------------------------------------------------
    // STAGE 0: Checkout Exact Commit / PR / Branch / Tag & Auto-Detect Stage
    // --------------------------------------------------------------------------
    stage('0. Checkout & Commit Info') {
      steps {
        script {
          // 1. Determine effective stage from Trigger Cause (Cron -> nightly, Tag -> stable, Manual/PR -> params.STAGE)
          def isTimerBuild = currentBuild.getBuildCauses('hudson.triggers.TimerTrigger$TimerTriggerCause').size() > 0
          env.EFFECTIVE_STAGE = params.STAGE
          if (env.TAG_NAME) {
            env.EFFECTIVE_STAGE = 'stable'
          } else if (isTimerBuild) {
            env.EFFECTIVE_STAGE = 'nightly'
          }

          // 2. Checkout exact PR head, tag, branch, or pinned commit SHA from Rohan5608/iree
          checkout([
            $class: 'GitSCM',
            branches: [[name: env.CHANGE_ID ? "PR-${env.CHANGE_ID}" : params.GIT_REF]],
            doGenerateSubmoduleConfigurations: false,
            extensions: [
              [$class: 'SubmoduleOption', recursiveSubmodules: true, parentCredentials: true],
              [$class: 'CloneOption', shallow: true, depth: 1]
            ],
            userRemoteConfigs: [[url: 'https://github.com/Rohan5608/iree.git']]
          ])

          env.RESOLVED_COMMIT = sh(script: 'git rev-parse HEAD', returnStdout: true).trim()
          env.SHORT_COMMIT    = sh(script: 'git rev-parse --short HEAD', returnStdout: true).trim()
          env.COMMIT_AUTHOR   = sh(script: "git log -1 --pretty=format:'%an <%ae>'", returnStdout: true).trim()
          env.COMMIT_MESSAGE  = sh(script: "git log -1 --pretty=format:'%s'", returnStdout: true).trim()
          env.BUILD_TYPE      = (env.EFFECTIVE_STAGE == 'stable') ? 'Release' : 'RelWithDebInfo'

          currentBuild.displayName = "#${env.BUILD_NUMBER} [${env.EFFECTIVE_STAGE}] ${env.SHORT_COMMIT}"
          currentBuild.description = "Ref: ${params.GIT_REF} | ${env.COMMIT_MESSAGE}"

          echo "======================================================================"
          echo "Jenkins Build  : #${env.BUILD_NUMBER} (TimerTrigger=${isTimerBuild})"
          echo "Stage          : ${env.EFFECTIVE_STAGE} (Build Type: ${env.BUILD_TYPE})"
          echo "Git Ref Input  : ${params.GIT_REF}"
          echo "Exact Commit   : ${env.RESOLVED_COMMIT} (${env.SHORT_COMMIT})"
          echo "Author         : ${env.COMMIT_AUTHOR}"
          echo "Commit Message : ${env.COMMIT_MESSAGE}"
          echo "======================================================================"
        }
      }
    }

    // --------------------------------------------------------------------------
    // STAGE 1: Pre-Commit & Script Integrity Gate (Module 00)
    // --------------------------------------------------------------------------
    stage('1. Pre-Commit Integrity Check') {
      steps {
        sh '''
          chmod +x ci/riscv_rvv/ci_entrypoint.sh \
                   ci/riscv_rvv/riscv_test.sh \
                   ci/riscv_rvv/modules/*.sh \
                   ci/riscv_rvv/modules/*.py \
                   ci/riscv_rvv/vme_ukernel_suite/*.py
          ./ci/riscv_rvv/modules/00_pre_commit_check.sh
        '''
      }
    }

    // --------------------------------------------------------------------------
    // STAGE 2: Build Host Compiler + Cross-Compile RISC-V 64 RVV (Module 01)
    // --------------------------------------------------------------------------
    stage('2. Build Host & Cross-Compile RISC-V 64') {
      when {
        expression { return !params.SKIP_BUILD }
      }
      steps {
        sh './ci/riscv_rvv/modules/01_build_iree_rvv.sh --build-type "${BUILD_TYPE}"'
      }
    }

    // --------------------------------------------------------------------------
    // STAGE 3: Core IREE CTest Suites (Lit + RVV ukernel + riscv_test.sh)
    // --------------------------------------------------------------------------
    stage('3. Core IREE Lit, RVV Ukernel & Runtime Tests') {
      when {
        expression { return !params.SKIP_CORE_TESTS }
      }
      steps {
        sh './ci/riscv_rvv/modules/02_run_iree_core_tests.sh --stage "${EFFECTIVE_STAGE}"'
      }
    }

    // --------------------------------------------------------------------------
    // STAGE 4: VME Ukernel CTest Suite (Conv2D, MatMul, Combined Model)
    // --------------------------------------------------------------------------
    stage('4. VME Ukernel Path (Conv2D, MatMul, Hybrid Model)') {
      when {
        expression { return !params.SKIP_VME_SUITE }
      }
      steps {
        sh '''
          python3 ci/riscv_rvv/vme_ukernel_suite/gen_conv2d_onnx.py
          python3 ci/riscv_rvv/vme_ukernel_suite/gen_matmul_onnx.py
          python3 ci/riscv_rvv/vme_ukernel_suite/gen_conv_matmul_model_onnx.py

          export IREE_HOST_BIN_DIR="$(realpath "${HOST_INSTALL_DIR}/bin")"
          export IREE_RISCV_BIN_DIR="$(realpath "${RISCV_BUILD_DIR}/tools")"

          VME_CTEST_DIR="${ARTIFACTS_ROOT}/build-vme-ctest"
          cmake -B "${VME_CTEST_DIR}" -S ci/riscv_rvv/vme_ukernel_suite

          VME_LABEL_FILTER=""
          if [ "${EFFECTIVE_STAGE}" = "pr" ] || [ "${EFFECTIVE_STAGE}" = "stable" ]; then
            VME_LABEL_FILTER="-L stable"
          fi

          ctest --test-dir "${VME_CTEST_DIR}" \
            -R "vme_ukernel" ${VME_LABEL_FILTER} \
            --output-on-failure -j "$(nproc)" \
            --output-junit "${ARTIFACTS_ROOT}/junit_vme_ukernel_${EFFECTIVE_STAGE}.xml"
        '''
      }
    }

    // --------------------------------------------------------------------------
    // STAGE 5: Package Nightly / Stable Release Tarball + Commit Manifest
    // --------------------------------------------------------------------------
    stage('5. Package Release Artifact') {
      when {
        expression { return env.EFFECTIVE_STAGE == 'nightly' || env.EFFECTIVE_STAGE == 'stable' }
      }
      steps {
        sh '''
          DATE_TAG="$(date -u +%Y%m%d)"
          REL_VER="${RELEASE_VERSION:-${EFFECTIVE_STAGE}-riscv64-rvv-${DATE_TAG}-${SHORT_COMMIT}}"
          PKG_DIR="${ARTIFACTS_ROOT}/dist/iree-${REL_VER}"
          mkdir -p "${PKG_DIR}/host-bin" "${PKG_DIR}/riscv64-bin"

          cp "${HOST_INSTALL_DIR}/bin/iree-compile" "${PKG_DIR}/host-bin/" || true
          cp "${HOST_INSTALL_DIR}/bin/iree-import-onnx" "${PKG_DIR}/host-bin/" || true
          cp "${RISCV_BUILD_DIR}/tools/iree-run-module" "${PKG_DIR}/riscv64-bin/" || true
          cp "${RISCV_BUILD_DIR}/tools/iree-benchmark-module" "${PKG_DIR}/riscv64-bin/" || true

          cat << EOF > "${PKG_DIR}/BUILD_INFO.txt"
Repository : https://github.com/Rohan5608/iree
Commit SHA : ${RESOLVED_COMMIT}
Stage      : ${EFFECTIVE_STAGE}
Build Type : ${BUILD_TYPE}
VME Flags  : ${IREE_VME_CPU_FEATURES}
Built At   : $(date -u +%Y-%m-%dT%H:%M:%SZ)
EOF

          TARBALL="${ARTIFACTS_ROOT}/iree-${REL_VER}.tar.gz"
          tar -czvf "${TARBALL}" -C "${ARTIFACTS_ROOT}/dist" "iree-${REL_VER}"
          sha256sum "${TARBALL}" > "${TARBALL}.sha256"
        '''
      }
    }
  }

  post {
    always {
      junit allowEmptyResults: true, testResults: 'build-ci-artifacts/**/*.xml'
      archiveArtifacts allowEmptyArchive: true,
        artifacts: 'build-ci-artifacts/*.tar.gz*, build-ci-artifacts/vme_ukernel_suite/**/comparison_report.json'
    }
  }
}