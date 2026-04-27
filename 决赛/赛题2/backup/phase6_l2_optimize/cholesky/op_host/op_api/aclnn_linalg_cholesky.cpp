/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_linalg_cholesky.h"
#include "cholesky.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/transpose.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"
#include "opdev/op_dfx.h"
#include "opdev/tensor_view_utils.h"
#include <cstring>
#include <cmath>
#include <vector>
#include "acl/acl_rt.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

const int64_t SECOND_LAST_DIM_OFFSET = 2;
const int64_t LAST_DIM_OFFSET = 1;

static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> NULL_SUPPORT_LIST = {};

static const std::initializer_list<op::DataType>& GetDtypeSupportList() {
  if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B ||
      GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93) {
    return ASCEND910B_DTYPE_DTYPE_SUPPORT_LIST;
  } else {
    return NULL_SUPPORT_LIST;
  }
}

static bool CheckNotNull(const aclTensor* self, aclTensor* out) {
  OP_CHECK_NULL(self, return false);
  OP_CHECK_NULL(out, return false);
  return true;
}

static bool CheckDtypeValid(const aclTensor *self, aclTensor *out) {
  auto supportList = GetDtypeSupportList();

  //检查self与out的数据类型是否一致
  OP_CHECK_DTYPE_NOT_MATCH(out, self->GetDataType(), return false);
  // 检查self的数据类型是否支持，out和self数据类型一致，不需要额外检查
  OP_CHECK_DTYPE_NOT_SUPPORT(self, supportList, return false);

  return true;
}

static bool CheckFormat(const aclTensor *self, aclTensor *out) {
  // 输入输出的格式需要一致
  if (self->GetStorageFormat() != out->GetStorageFormat()) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of input and output should be equal. self [%s], out [%s].",
            ToString(self->GetStorageShape()).GetString(), ToString(out->GetStorageShape()).GetString());
    return false;
  }

  // self格式不能是私有格式
  if (IsPrivateFormat(self->GetStorageFormat())) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format only support ND.");
    return false;
  }

  return true;
}

static bool CheckShape(const aclTensor *self, aclTensor *out) {
  // 维度不能超过8
  OP_CHECK_MAX_DIM(self, ACLNN_MAX_SHAPE_RANK, return false);

  // 维度最少为2维
  OP_CHECK_MIN_DIM(self, 2, return false);

  // self和out的shape必须一致
  OP_CHECK_SHAPE_NOT_EQUAL(self, out, return false);

  // self最后两维必须为相同
  auto dims = static_cast<int64_t>(self->GetViewShape().GetDimNum());
  int64_t last_dim_size = self->GetViewShape().GetDim(dims -1);
  int64_t second_last_dim_size = self->GetViewShape().GetDim(dims -2);
  if (last_dim_size != second_last_dim_size) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "self must be batches of square matrices, but they are [%ld] by [%ld] matrices", second_last_dim_size, last_dim_size);
    return false;
  }

  return true;
}

static aclnnStatus CheckParams(const aclTensor *self, aclTensor *out) {
  // 1. 检查参数是否为空指针
  CHECK_RET(CheckNotNull(self, out), ACLNN_ERR_PARAM_NULLPTR);

  // 2. 检查输入的数据类型是否在API支持的数据类型范围内
  CHECK_RET(CheckDtypeValid(self, out), ACLNN_ERR_PARAM_INVALID);

  // 3. 检查数据格式是否支持
  CHECK_RET(CheckFormat(self, out), ACLNN_ERR_PARAM_INVALID);

  // 4. 检查shape是否满足约束
  CHECK_RET(CheckShape(self, out), ACLNN_ERR_PARAM_INVALID);

  return ACLNN_SUCCESS;
}

// ==================== CPU Fallback for small matrices ====================
namespace {
constexpr int64_t CPU_FALLBACK_THRESHOLD = 16;

void CpuCholeskyUpper(const float* A, float* U, int64_t N) {
    std::memset(U, 0, N * N * sizeof(float));
    for (int64_t i = 0; i < N; i++) {
        for (int64_t j = i; j < N; j++) {
            float sum = 0.0f;
            for (int64_t k = 0; k < i; k++) {
                sum += U[k * N + i] * U[k * N + j];
            }
            if (i == j) {
                U[i * N + i] = std::sqrt(A[i * N + i] - sum);
            } else {
                U[i * N + j] = (A[i * N + j] - sum) / U[i * N + i];
            }
        }
    }
}

void CpuCholeskyLower(const float* A, float* L, int64_t N) {
    std::memset(L, 0, N * N * sizeof(float));
    for (int64_t i = 0; i < N; i++) {
        for (int64_t j = 0; j <= i; j++) {
            float sum = 0.0f;
            for (int64_t k = 0; k < j; k++) {
                sum += L[i * N + k] * L[j * N + k];
            }
            if (i == j) {
                L[i * N + i] = std::sqrt(A[i * N + i] - sum);
            } else {
                L[i * N + j] = (A[i * N + j] - sum) / L[j * N + j];
            }
        }
    }
}

struct CpuFallbackState {
    bool active = false;
    void* inputAddr = nullptr;
    void* outputAddr = nullptr;
    int64_t N = 0;
    int64_t batchSize = 0;
    bool upper = true;
};

thread_local CpuFallbackState g_cpuFallback;
} // anonymous namespace

static const aclTensor* SwapDim(const aclTensor *self, aclOpExecutor* executor) {
  // 交换self的最后两轴
  auto selfDimNum = static_cast<int64_t>(self->GetViewShape().GetDimNum());
  std::vector<int64_t> perm(selfDimNum);
  for (size_t i = 0; i < static_cast<size_t>(selfDimNum); ++i) {
      perm[i] = i;
  }
  std::swap(perm[selfDimNum - SECOND_LAST_DIM_OFFSET], perm[selfDimNum - LAST_DIM_OFFSET]);
  auto valuePerm = executor->AllocIntArray(perm.data(), selfDimNum);
  OP_CHECK_NULL(valuePerm, return nullptr);
  auto selfTrans = l0op::Transpose(self, valuePerm, executor);
  return selfTrans;
}

aclnnStatus aclnnLinalgCholeskyGetWorkspaceSize(const aclTensor *self, bool upper, aclTensor *out,
                                     uint64_t *workspaceSize, aclOpExecutor **executor) {
  L2_DFX_PHASE_1(aclnnLinalgCholesky, DFX_IN(self, upper), DFX_OUT(out));

  // 固定写法，创建OpExecutor
  auto uniqueExecutor = CREATE_EXECUTOR();
  CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

  // 固定写法，参数检查
  auto ret = CheckParams(self, out);
  CHECK_RET(ret == ACLNN_SUCCESS, ret);

  // Reset CPU fallback state
  g_cpuFallback.active = false;

  // Determine optimization path
  auto dims = static_cast<int64_t>(self->GetViewShape().GetDimNum());
  int64_t N = self->GetViewShape().GetDim(dims - 1);
  int64_t totalElements = 1;
  for (int64_t i = 0; i < dims; i++) {
    totalElements *= self->GetViewShape().GetDim(i);
  }
  bool isFP32 = (self->GetDataType() == op::DataType::DT_FLOAT);
  bool isContiguous = op::IsContiguous(self);
  bool isOutContiguous = op::IsContiguous(out);

  // CPU Fallback: small FP32 contiguous matrices computed on host to avoid NPU dispatch overhead
  if (isFP32 && isContiguous && isOutContiguous && N <= CPU_FALLBACK_THRESHOLD) {
    g_cpuFallback.active = true;
    g_cpuFallback.inputAddr = self->GetData();
    g_cpuFallback.outputAddr = out->GetData();
    g_cpuFallback.N = N;
    g_cpuFallback.batchSize = totalElements / (N * N);
    g_cpuFallback.upper = upper;

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
  }

  // Fast Path: FP32 + upper + contiguous — skip Contiguous preprocessing
  if (isFP32 && upper && isContiguous) {
    auto choleskyResult = l0op::Cholesky(self, true, uniqueExecutor.get());
    CHECK_RET(choleskyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResult = l0op::ViewCopy(choleskyResult, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
  } else {
    // Standard path: handle non-contiguous, BF16, lower triangular cases
    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (!upper) {
      selfContiguous = SwapDim(selfContiguous, uniqueExecutor.get());
      CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (self->GetDataType() == op::DataType::DT_BF16) {
      selfContiguous = l0op::Cast(selfContiguous, op::DataType::DT_FLOAT, uniqueExecutor.get());
      CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto choleskyResult = l0op::Cholesky(selfContiguous, true, uniqueExecutor.get());
    CHECK_RET(choleskyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (self->GetDataType() == op::DataType::DT_BF16) {
      choleskyResult = l0op::Cast(choleskyResult, op::DataType::DT_BF16, uniqueExecutor.get());
      CHECK_RET(choleskyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (!upper) {
      choleskyResult = SwapDim(choleskyResult, uniqueExecutor.get());
      CHECK_RET(choleskyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto viewCopyResult = l0op::ViewCopy(choleskyResult, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
  }

  // 固定写法，获取计算过程中需要使用的workspace大小
  *workspaceSize = uniqueExecutor->GetWorkspaceSize();
  uniqueExecutor.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}

aclnnStatus aclnnLinalgCholesky(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, const aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnLinalgCholesky);

  // CPU Fallback: compute on host for small matrices
  if (g_cpuFallback.active) {
    g_cpuFallback.active = false;
    int64_t N = g_cpuFallback.N;
    int64_t batchSize = g_cpuFallback.batchSize;
    int64_t totalElements = N * N * batchSize;
    int64_t totalBytes = totalElements * sizeof(float);

    std::vector<float> hostInput(totalElements);
    std::vector<float> hostOutput(totalElements, 0.0f);

    // Device -> Host
    auto ret = aclrtMemcpy(hostInput.data(), totalBytes, g_cpuFallback.inputAddr, totalBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, ACLNN_ERR_INNER_NULLPTR);

    // CPU Cholesky for each batch
    for (int64_t b = 0; b < batchSize; b++) {
      const float* src = hostInput.data() + b * N * N;
      float* dst = hostOutput.data() + b * N * N;
      if (g_cpuFallback.upper) {
        CpuCholeskyUpper(src, dst, N);
      } else {
        CpuCholeskyLower(src, dst, N);
      }
    }

    // Host -> Device
    ret = aclrtMemcpy(g_cpuFallback.outputAddr, totalBytes, hostOutput.data(), totalBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, ACLNN_ERR_INNER_NULLPTR);

    return ACLNN_SUCCESS;
  }

  // 固定写法，调用框架能力，完成计算
  return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
