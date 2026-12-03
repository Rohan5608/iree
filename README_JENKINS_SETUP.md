# Jenkins Setup Guide: Modular `Jenkinsfile` & Jenkins UI Form Configuration

This guide explains how your CI/CD team sets up **Jenkins** for `https://github.com/Rohan5608/iree`—specifically **where Jenkins takes commits from** for PRs, Nightly, and Stable Releases, and how to configure either the **Modular `Jenkinsfile`** or the **Jenkins Freestyle UI Form**.

---

## 1. Where Does Jenkins Take Commits From? (`GIT_REF`, PRs, Nightly & Tags)

Depending on which trigger fires the pipeline, Jenkins pulls the exact source commit as follows:

| Trigger Type | Where Jenkins Takes the Commit From | `GIT_REF` / Branch Specifier Used | Resulting Build Behavior |
| :--- | :--- | :--- | :--- |
| **1. Pull Request (`pr`)** | **PR Head Commit (`PR-${CHANGE_ID}`)** via GitHub Pull Request Builder / Multibranch Pipeline | `PR-${CHANGE_ID}` (or `origin/pr/*/head`) | Tests the exact unmerged commit(s) in the developer's PR before merging into `main` |
| **2. Nightly Schedule (`nightly`)** | **Latest `HEAD` commit on `main`** (or your integration branch, e.g., `feat/riscv64-rvv-cicd`) at `20:00 UTC` | `*/main` (or `params.GIT_REF`) | Tests all commits merged that day, runs full Host Lit + full CTest + all VME cases, and stamps `BUILD_INFO.txt` with the exact `git rev-parse HEAD` SHA |
| **3. Stable Release (`stable`)** | **Exact Git Tag (`v1.0.0`) or Pinned Commit SHA** chosen from a passing Nightly build | `refs/tags/v1.0.0` or 40-char SHA (e.g. `a1b2c3d...`) | Checks out that exact immutable commit, builds in `Release` mode, runs strict `stable` gates, and produces `iree-<version>.tar.gz` + `.sha256` |
| **4. Manual "Build with Parameters"** | **Any Branch, Tag, or Commit SHA** typed into the Jenkins form's `GIT_REF` box | Any valid Git ref (`main`, `feat/riscv64-rvv-cicd`, commit SHA) | Lets engineers test any commit or custom `IREE_VME_CPU_FEATURES` flag on demand |

---

## 2. Option A: Using the Modular `Jenkinsfile` (Recommended)

Place the provided `Jenkinsfile` at the root of your repository (or at `ci/riscv_rvv/jenkins/Jenkinsfile`), and in Jenkins create a **Pipeline** (or **Multibranch Pipeline**) job pointing to it:

1. In the Jenkins UI, click **New Item** → choose **Pipeline** → name it `iree-riscv64-vme-pipeline`.
2. Under **Pipeline**:
   - **Definition**: `Pipeline script from SCM`
   - **SCM**: `Git`
   - **Repository URL**: `https://github.com/Rohan5608/iree.git`
   - **Script Path**: `Jenkinsfile` (or `ci/riscv_rvv/jenkins/Jenkinsfile`)
3. Click **Save** and run **Build Now** once so Jenkins reads the `parameters { ... }` block. From then on, **"Build with Parameters"** appears in the left sidebar with your interactive form:
   - `STAGE` dropdown: `pr` | `nightly` | `stable`
   - `GIT_REF` text box: branch, tag, or exact commit SHA
   - `IREE_VME_CPU_FEATURES` text box: `+m,+a,+f,+d,+v,+zvl256b`
   - `QEMU_RISCV64_BIN` text box: `qemu-riscv64` (or empty `""` for physical RISC-V hardware)
   - `RELEASE_VERSION` text box: optional tag (e.g., `v1.0.0`)
   - Modular checkboxes: `SKIP_BUILD`, `SKIP_CORE_TESTS`, `SKIP_VME_SUITE`

---

## 3. Option B: Jenkins Freestyle UI Form (Step-by-Step Field Mapping)

If your CI/CD team prefers configuring a **Freestyle Project** purely through the Jenkins web form without a `Jenkinsfile`, fill in each section of the **Configure** form as follows:

| Jenkins Form Section | Field Name | Exact Value to Enter |
| :--- | :--- | :--- |
| **General** | **This project is parameterized** | Add **Choice Parameter** `STAGE` (`pr`, `nightly`, `stable`)<br>Add **String Parameter** `GIT_REF` (default: `main`)<br>Add **String Parameter** `IREE_VME_CPU_FEATURES` (default: `+m,+a,+f,+d,+v,+zvl256b`)<br>Add **String Parameter** `RELEASE_VERSION` (default: blank) |
| **Source Code Management** | **Git → Repository URL**<br>**Branch Specifier** | `https://github.com/Rohan5608/iree.git`<br>`${GIT_REF}` (Jenkins checks out whatever branch, tag, or commit SHA is in `GIT_REF`) |
| **Build Triggers** | **GitHub hook trigger** (PR job)<br>**Build periodically** (Nightly job) | Check for PRs<br>Enter cron: `0 20 * * *` |
| **Build Environment** | **Add timestamps to the Console Output** | Checked |
| **Build Steps** | **Execute shell #1 (Pre-Commit)** | `./ci/riscv_rvv/modules/00_pre_commit_check.sh` |
| **Build Steps** | **Execute shell #2 (Build)** | `BUILD_TYPE="RelWithDebInfo"; [ "${STAGE}" = "stable" ] && BUILD_TYPE="Release"; ./ci/riscv_rvv/modules/01_build_iree_rvv.sh --build-type "${BUILD_TYPE}"` |
| **Build Steps** | **Execute shell #3 (Core Tests)** | `./ci/riscv_rvv/modules/02_run_iree_core_tests.sh --stage "${STAGE}"` |
| **Build Steps** | **Execute shell #4 (VME Ukernel Suite)** | `python3 ci/riscv_rvv/vme_ukernel_suite/gen_conv2d_onnx.py && python3 ci/riscv_rvv/vme_ukernel_suite/gen_matmul_onnx.py && python3 ci/riscv_rvv/vme_ukernel_suite/gen_conv_matmul_model_onnx.py && cmake -B build-ci-artifacts/build-vme-ctest -S ci/riscv_rvv/vme_ukernel_suite && ctest --test-dir build-ci-artifacts/build-vme-ctest -R "vme_ukernel" --output-on-failure -j "$(nproc)" --output-junit build-ci-artifacts/junit_vme_ukernel_${STAGE}.xml` |
| **Post-build Actions** | **Publish JUnit test result report** | `build-ci-artifacts/**/*.xml` |
| **Post-build Actions** | **Archive the artifacts** | `build-ci-artifacts/*.tar.gz*, build-ci-artifacts/vme_ukernel_suite/**/comparison_report.json` |
