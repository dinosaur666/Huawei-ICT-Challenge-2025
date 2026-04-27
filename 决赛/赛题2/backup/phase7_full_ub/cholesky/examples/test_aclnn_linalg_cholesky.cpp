/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_linalg_cholesky.cpp
 * \brief Comprehensive test cases for aclnnLinalgCholesky operator with timing.
 *
 * Test coverage:
 *   - Data types: FLOAT, BFLOAT16
 *   - upper: true (upper triangular), false (lower triangular)
 *   - Dimensions: 2D, 3D, 4D, 5D
 *   - Matrix sizes: 2x2 (minimum), 3x3, 4x4, 10x10
 *   - Batch: single matrix, multi-batch
 *   - Non-contiguous input tensor
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <tuple>
#include <chrono>
#include "acl/acl.h"
#include "aclnnop/aclnn_linalg_cholesky.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

// ==================== Utility Functions ====================

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

std::string ShapeToString(const std::vector<int64_t>& shape) {
  std::ostringstream ss;
  ss << "[";
  for (size_t i = 0; i < shape.size(); i++) {
    if (i > 0) ss << ",";
    ss << shape[i];
  }
  ss << "]";
  return ss.str();
}

int Init(int32_t deviceId, aclrtStream* stream) {
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

// Generate a single symmetric positive definite matrix of size n x n
// Method: A = B^T * B + n * I, guaranteed positive definite
std::vector<float> GenerateSPDMatrix(int n, uint32_t seed = 42) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(0.5f, 2.0f);

  std::vector<float> B(n * n);
  for (auto& v : B) v = dist(gen);

  std::vector<float> A(n * n, 0.0f);
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      float sum = 0.0f;
      for (int k = 0; k < n; k++) {
        sum += B[k * n + i] * B[k * n + j];
      }
      A[i * n + j] = sum;
    }
  }
  for (int i = 0; i < n; i++) {
    A[i * n + i] += static_cast<float>(n);
  }
  return A;
}

// Generate a batch of SPD matrices for the given shape (last two dims are matrix dims)
std::vector<float> GenerateSPDBatch(const std::vector<int64_t>& shape, uint32_t baseSeed = 42) {
  int64_t matSize = shape[shape.size() - 1];
  int64_t batchSize = 1;
  for (size_t i = 0; i < shape.size() - 2; i++) {
    batchSize *= shape[i];
  }
  int64_t matElements = matSize * matSize;
  std::vector<float> data(batchSize * matElements);
  for (int64_t b = 0; b < batchSize; b++) {
    auto mat = GenerateSPDMatrix(static_cast<int>(matSize), baseSeed + static_cast<uint32_t>(b));
    std::copy(mat.begin(), mat.end(), data.begin() + b * matElements);
  }
  return data;
}

// Float <-> Bfloat16 conversion
uint16_t FloatToBfloat16(float f) {
  uint32_t bits;
  memcpy(&bits, &f, sizeof(float));
  return static_cast<uint16_t>(bits >> 16);
}

float Bfloat16ToFloat(uint16_t bf16) {
  uint32_t bits = static_cast<uint32_t>(bf16) << 16;
  float f;
  memcpy(&f, &bits, sizeof(float));
  return f;
}

std::vector<uint16_t> FloatVecToBf16Vec(const std::vector<float>& floatData) {
  std::vector<uint16_t> bf16Data(floatData.size());
  for (size_t i = 0; i < floatData.size(); i++) {
    bf16Data[i] = FloatToBfloat16(floatData[i]);
  }
  return bf16Data;
}

// ==================== Tensor Creation ====================

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                            ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
  return 0;
}

// Create BF16 tensor from float host data
int CreateAclTensorBf16(const std::vector<float>& hostData, const std::vector<int64_t>& shape,
                        void** deviceAddr, aclTensor** tensor) {
  auto bf16Data = FloatVecToBf16Vec(hostData);
  return CreateAclTensor(bf16Data, shape, deviceAddr, ACL_BF16, tensor);
}

// Create non-contiguous float tensor: viewShape with custom strides into a larger storageShape
int CreateAclTensorNonContiguous(const std::vector<float>& hostData,
                                 const std::vector<int64_t>& storageShape,
                                 const std::vector<int64_t>& viewShape,
                                 const std::vector<int64_t>& viewStrides,
                                 void** deviceAddr, aclTensor** tensor) {
  auto size = GetShapeSize(storageShape) * sizeof(float);
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  *tensor = aclCreateTensor(viewShape.data(), viewShape.size(), ACL_FLOAT,
                            viewStrides.data(), 0, ACL_FORMAT_ND,
                            storageShape.data(), storageShape.size(), *deviceAddr);
  return 0;
}

// ==================== Test Runner ====================

int RunCholeskyTest(aclrtStream stream, aclTensor* self, bool upper, aclTensor* out,
                    const std::string& testName, float* elapsedMs) {
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;

  // Phase 1: GetWorkspaceSize
  auto ret = aclnnLinalgCholeskyGetWorkspaceSize(self, upper, out, &workspaceSize, &executor);
  if (ret != ACL_SUCCESS) {
    LOG_PRINT("  [FAIL] %s: GetWorkspaceSize returned %d\n", testName.c_str(), ret);
    return -1;
  }

  // Allocate workspace
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("  [FAIL] %s: workspace alloc failed, ret=%d\n", testName.c_str(), ret);
      return -1;
    }
  }

  // Phase 2: Execute with timing
  auto tStart = std::chrono::high_resolution_clock::now();
  ret = aclnnLinalgCholesky(workspaceAddr, workspaceSize, executor, stream);
  if (ret != ACL_SUCCESS) {
    LOG_PRINT("  [FAIL] %s: execution returned %d\n", testName.c_str(), ret);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    return -1;
  }
  aclrtSynchronizeStream(stream);
  auto tEnd = std::chrono::high_resolution_clock::now();

  std::chrono::duration<float, std::milli> elapsed = tEnd - tStart;
  float ms = elapsed.count();
  *elapsedMs = ms;

  LOG_PRINT("  [PASS] %s: %.3f ms\n", testName.c_str(), ms);

  // Cleanup
  if (workspaceAddr) aclrtFree(workspaceAddr);
  return 0;
}

// Print output matrix for small matrices (float)
void PrintOutputFloat(void* deviceAddr, const std::vector<int64_t>& shape) {
  int64_t totalSize = GetShapeSize(shape);
  int64_t n = shape[shape.size() - 1];
  int64_t matElements = n * n;
  int64_t batchCount = totalSize / matElements;

  std::vector<float> result(totalSize, 0);
  aclrtMemcpy(result.data(), totalSize * sizeof(float), deviceAddr,
              totalSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

  for (int64_t b = 0; b < batchCount; b++) {
    if (batchCount > 1) LOG_PRINT("    Batch %ld:\n", b);
    for (int64_t i = 0; i < n; i++) {
      LOG_PRINT("    ");
      for (int64_t j = 0; j < n; j++) {
        LOG_PRINT("%10.4f ", result[b * matElements + i * n + j]);
      }
      LOG_PRINT("\n");
    }
  }
}

// Print output matrix for BF16
void PrintOutputBf16(void* deviceAddr, const std::vector<int64_t>& shape) {
  int64_t totalSize = GetShapeSize(shape);
  int64_t n = shape[shape.size() - 1];
  int64_t matElements = n * n;
  int64_t batchCount = totalSize / matElements;

  std::vector<uint16_t> result(totalSize, 0);
  aclrtMemcpy(result.data(), totalSize * sizeof(uint16_t), deviceAddr,
              totalSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);

  for (int64_t b = 0; b < batchCount; b++) {
    if (batchCount > 1) LOG_PRINT("    Batch %ld:\n", b);
    for (int64_t i = 0; i < n; i++) {
      LOG_PRINT("    ");
      for (int64_t j = 0; j < n; j++) {
        LOG_PRINT("%10.4f ", Bfloat16ToFloat(result[b * matElements + i * n + j]));
      }
      LOG_PRINT("\n");
    }
  }
}

// Cleanup helper
void CleanupTensors(aclTensor* self, aclTensor* out, void* selfAddr, void* outAddr) {
  if (self) aclDestroyTensor(self);
  if (out) aclDestroyTensor(out);
  if (selfAddr) aclrtFree(selfAddr);
  if (outAddr) aclrtFree(outAddr);
}

// ==================== Main ====================

int main() {
  // Device and stream initialization
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  LOG_PRINT("========================================\n");
  LOG_PRINT(" aclnnLinalgCholesky Comprehensive Test\n");
  LOG_PRINT("========================================\n");

  // Collect results: (name, elapsedMs, passed)
  std::vector<std::tuple<std::string, float, bool>> results;

  auto runAndRecord = [&](const std::string& name, auto fn) {
    LOG_PRINT("\n=== TC%02zu: %s ===\n", results.size() + 1, name.c_str());
    float ms = 0;
    bool ok = (fn(ms) == 0);
    results.push_back({name, ms, ok});
  };

  // =====================================================================
  // TC01: float 3x3, upper=false (original example SPD matrix)
  // =====================================================================
  runAndRecord("FLOAT 3x3 upper=false", [&](float& ms) -> int {
    std::vector<int64_t> shape = {3, 3};
    std::vector<float> inputData = {6, -3, 1, -3, 2, 0, 1, 0, 4};
    std::vector<float> outData(9, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, false, out, "float_3x3_lower", &ms);
    if (r == 0) PrintOutputFloat(outAddr, shape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC02: float 3x3, upper=true
  // =====================================================================
  runAndRecord("FLOAT 3x3 upper=true", [&](float& ms) -> int {
    std::vector<int64_t> shape = {3, 3};
    std::vector<float> inputData = {6, -3, 1, -3, 2, 0, 1, 0, 4};
    std::vector<float> outData(9, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_3x3_upper", &ms);
    if (r == 0) PrintOutputFloat(outAddr, shape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC03: float 2x2, upper=false (minimum dimension)
  // =====================================================================
  runAndRecord("FLOAT 2x2 upper=false (min dim)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {2, 2};
    std::vector<float> inputData = GenerateSPDMatrix(2, 100);
    std::vector<float> outData(4, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, false, out, "float_2x2_lower", &ms);
    if (r == 0) PrintOutputFloat(outAddr, shape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC04: float 2x2, upper=true
  // =====================================================================
  runAndRecord("FLOAT 2x2 upper=true (min dim)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {2, 2};
    std::vector<float> inputData = GenerateSPDMatrix(2, 100);
    std::vector<float> outData(4, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_2x2_upper", &ms);
    if (r == 0) PrintOutputFloat(outAddr, shape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC05: float 4x4, upper=false (medium size)
  // =====================================================================
  runAndRecord("FLOAT 4x4 upper=false", [&](float& ms) -> int {
    std::vector<int64_t> shape = {4, 4};
    std::vector<float> inputData = GenerateSPDMatrix(4, 200);
    std::vector<float> outData(16, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, false, out, "float_4x4_lower", &ms);
    if (r == 0) PrintOutputFloat(outAddr, shape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC06: float 10x10, upper=true (larger single matrix)
  // =====================================================================
  runAndRecord("FLOAT 10x10 upper=true", [&](float& ms) -> int {
    std::vector<int64_t> shape = {10, 10};
    std::vector<float> inputData = GenerateSPDMatrix(10, 300);
    std::vector<float> outData(100, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_10x10_upper", &ms);
    if (r == 0) PrintOutputFloat(outAddr, shape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC07: float batch [2, 3, 3], upper=false (3D batch)
  // =====================================================================
  runAndRecord("FLOAT batch[2,3,3] upper=false (3D)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {2, 3, 3};
    std::vector<float> inputData = GenerateSPDBatch(shape, 400);
    std::vector<float> outData(18, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, false, out, "float_batch_2x3x3_lower", &ms);
    if (r == 0) PrintOutputFloat(outAddr, shape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC08: float batch [2, 2, 4, 4], upper=true (4D batch)
  // =====================================================================
  runAndRecord("FLOAT batch[2,2,4,4] upper=true (4D)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {2, 2, 4, 4};
    std::vector<float> inputData = GenerateSPDBatch(shape, 500);
    std::vector<float> outData(64, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_batch_2x2x4x4_upper", &ms);
    if (r == 0) PrintOutputFloat(outAddr, shape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC09: float batch [4, 3, 3], upper=false (multi-batch for multi-core)
  // =====================================================================
  runAndRecord("FLOAT batch[4,3,3] upper=false (multi-core)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {4, 3, 3};
    std::vector<float> inputData = GenerateSPDBatch(shape, 600);
    std::vector<float> outData(36, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, false, out, "float_batch_4x3x3_lower", &ms);
    if (r == 0) PrintOutputFloat(outAddr, shape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC10: bfloat16 3x3, upper=false (BF16 basic)
  // =====================================================================
  runAndRecord("BF16 3x3 upper=false", [&](float& ms) -> int {
    std::vector<int64_t> shape = {3, 3};
    std::vector<float> inputData = {6, -3, 1, -3, 2, 0, 1, 0, 4};
    std::vector<float> outData(9, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensorBf16(inputData, shape, &selfAddr, &self) == 0, return -1);
    CHECK_RET(CreateAclTensorBf16(outData, shape, &outAddr, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, false, out, "bf16_3x3_lower", &ms);
    if (r == 0) PrintOutputBf16(outAddr, shape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC11: bfloat16 3x3, upper=true
  // =====================================================================
  runAndRecord("BF16 3x3 upper=true", [&](float& ms) -> int {
    std::vector<int64_t> shape = {3, 3};
    std::vector<float> inputData = {6, -3, 1, -3, 2, 0, 1, 0, 4};
    std::vector<float> outData(9, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensorBf16(inputData, shape, &selfAddr, &self) == 0, return -1);
    CHECK_RET(CreateAclTensorBf16(outData, shape, &outAddr, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "bf16_3x3_upper", &ms);
    if (r == 0) PrintOutputBf16(outAddr, shape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC12: bfloat16 batch [2, 3, 3], upper=true (BF16 batch)
  // =====================================================================
  runAndRecord("BF16 batch[2,3,3] upper=true", [&](float& ms) -> int {
    std::vector<int64_t> shape = {2, 3, 3};
    std::vector<float> inputData = GenerateSPDBatch(shape, 700);
    std::vector<float> outData(18, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensorBf16(inputData, shape, &selfAddr, &self) == 0, return -1);
    CHECK_RET(CreateAclTensorBf16(outData, shape, &outAddr, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "bf16_batch_2x3x3_upper", &ms);
    if (r == 0) PrintOutputBf16(outAddr, shape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC13: bfloat16 4x4, upper=false (BF16 medium size)
  // =====================================================================
  runAndRecord("BF16 4x4 upper=false", [&](float& ms) -> int {
    std::vector<int64_t> shape = {4, 4};
    std::vector<float> inputData = GenerateSPDMatrix(4, 800);
    std::vector<float> outData(16, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensorBf16(inputData, shape, &selfAddr, &self) == 0, return -1);
    CHECK_RET(CreateAclTensorBf16(outData, shape, &outAddr, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, false, out, "bf16_4x4_lower", &ms);
    if (r == 0) PrintOutputBf16(outAddr, shape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC14: float 3x3 non-contiguous, upper=true
  //   Storage: 3x5, View: 3x3 with strides {5,1}
  //   SPD data placed in columns 0-2 of each row
  // =====================================================================
  runAndRecord("FLOAT 3x3 non-contiguous upper=true", [&](float& ms) -> int {
    std::vector<int64_t> viewShape = {3, 3};
    std::vector<int64_t> viewStrides = {5, 1};
    std::vector<int64_t> storageShape = {3, 5};

    // Place SPD matrix data into a 3x5 storage (columns 0-2)
    std::vector<float> spdMatrix = {6, -3, 1, -3, 2, 0, 1, 0, 4};
    std::vector<float> storageData(15, 0.0f);
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        storageData[i * 5 + j] = spdMatrix[i * 3 + j];
      }
    }

    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensorNonContiguous(storageData, storageShape, viewShape, viewStrides,
                                           &selfAddr, &self) == 0, return -1);
    // Output is contiguous
    std::vector<float> outData(9, 0);
    CHECK_RET(CreateAclTensor(outData, viewShape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_3x3_noncontig_upper", &ms);
    if (r == 0) PrintOutputFloat(outAddr, viewShape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC15: float 5D batch [2, 1, 2, 3, 3], upper=true (high dimensional)
  // =====================================================================
  runAndRecord("FLOAT batch[2,1,2,3,3] upper=true (5D)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {2, 1, 2, 3, 3};
    std::vector<float> inputData = GenerateSPDBatch(shape, 900);
    std::vector<float> outData(36, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_5d_batch_upper", &ms);
    if (r == 0) PrintOutputFloat(outAddr, shape);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC16: float 32x32 upper=true (medium - exercises kernel computation)
  // =====================================================================
  runAndRecord("FLOAT 32x32 upper=true (medium)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {32, 32};
    std::vector<float> inputData = GenerateSPDMatrix(32, 1000);
    std::vector<float> outData(32 * 32, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_32x32_upper", &ms);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC17: float 64x64 upper=true (large - significant kernel compute time)
  // =====================================================================
  runAndRecord("FLOAT 64x64 upper=true (large)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {64, 64};
    std::vector<float> inputData = GenerateSPDMatrix(64, 1100);
    std::vector<float> outData(64 * 64, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_64x64_upper", &ms);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC18: float 128x128 upper=true (very large - Cube Core target)
  // =====================================================================
  runAndRecord("FLOAT 128x128 upper=true (very large)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {128, 128};
    std::vector<float> inputData = GenerateSPDMatrix(128, 1200);
    std::vector<float> outData(128 * 128, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_128x128_upper", &ms);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC19: float batch[4, 32, 32] upper=true (batch medium multi-core)
  // =====================================================================
  runAndRecord("FLOAT batch[4,32,32] upper=true (batch medium)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {4, 32, 32};
    std::vector<float> inputData = GenerateSPDBatch(shape, 1300);
    std::vector<float> outData(4 * 32 * 32, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_batch_4x32x32_upper", &ms);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC20: float 96x96 upper=true (large — pipeline verification)
  // =====================================================================
  runAndRecord("FLOAT 96x96 upper=true (pipeline)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {96, 96};
    std::vector<float> inputData = GenerateSPDMatrix(96, 1400);
    std::vector<float> outData(96 * 96, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_96x96_upper", &ms);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC21: float 192x192 upper=true (very large — pipeline stress test)
  // =====================================================================
  runAndRecord("FLOAT 192x192 upper=true (pipeline stress)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {192, 192};
    std::vector<float> inputData = GenerateSPDMatrix(192, 1500);
    std::vector<float> outData(192 * 192, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_192x192_upper", &ms);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC22: float 256x256 upper=true (very large — maximum pipeline benefit)
  // =====================================================================
  runAndRecord("FLOAT 256x256 upper=true (max pipeline)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {256, 256};
    std::vector<float> inputData = GenerateSPDMatrix(256, 1600);
    std::vector<float> outData(256 * 256, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_256x256_upper", &ms);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC23: float batch[4, 64, 64] upper=true (batch large multi-core)
  // =====================================================================
  runAndRecord("FLOAT batch[4,64,64] upper=true (batch large)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {4, 64, 64};
    std::vector<float> inputData = GenerateSPDBatch(shape, 1700);
    std::vector<float> outData(4 * 64 * 64, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_batch_4x64x64_upper", &ms);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC24: float batch[8, 32, 32] upper=true (8-core batch)
  // =====================================================================
  runAndRecord("FLOAT batch[8,32,32] upper=true (8-core)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {8, 32, 32};
    std::vector<float> inputData = GenerateSPDBatch(shape, 1800);
    std::vector<float> outData(8 * 32 * 32, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_batch_8x32x32_upper", &ms);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC25: float batch[48, 32, 32] upper=true (full 48-core utilization)
  // =====================================================================
  runAndRecord("FLOAT batch[48,32,32] upper=true (full-core)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {48, 32, 32};
    std::vector<float> inputData = GenerateSPDBatch(shape, 1900);
    std::vector<float> outData(48 * 32 * 32, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_batch_48x32x32_upper", &ms);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC26: float batch[96, 32, 32] upper=true (2 matrices per core)
  // =====================================================================
  runAndRecord("FLOAT batch[96,32,32] upper=true (2x-per-core)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {96, 32, 32};
    std::vector<float> inputData = GenerateSPDBatch(shape, 2000);
    std::vector<float> outData(96 * 32 * 32, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_batch_96x32x32_upper", &ms);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC27: float batch[48, 64, 64] upper=true (medium matrix full-core)
  // =====================================================================
  runAndRecord("FLOAT batch[48,64,64] upper=true (med full-core)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {48, 64, 64};
    std::vector<float> inputData = GenerateSPDBatch(shape, 2100);
    std::vector<float> outData(48 * 64 * 64, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_batch_48x64x64_upper", &ms);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC28: float batch[48, 128, 128] upper=true (large matrix full-core)
  // =====================================================================
  runAndRecord("FLOAT batch[48,128,128] upper=true (lg full-core)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {48, 128, 128};
    std::vector<float> inputData = GenerateSPDBatch(shape, 2200);
    std::vector<float> outData(48 * 128 * 128, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_batch_48x128x128_upper", &ms);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // =====================================================================
  // TC29: float batch[48, 3, 3] upper=true (small matrix max throughput)
  // =====================================================================
  runAndRecord("FLOAT batch[48,3,3] upper=true (tiny full-core)", [&](float& ms) -> int {
    std::vector<int64_t> shape = {48, 3, 3};
    std::vector<float> inputData = GenerateSPDBatch(shape, 2300);
    std::vector<float> outData(48 * 3 * 3, 0);
    void* selfAddr = nullptr; void* outAddr = nullptr;
    aclTensor* self = nullptr;  aclTensor* out = nullptr;
    CHECK_RET(CreateAclTensor(inputData, shape, &selfAddr, ACL_FLOAT, &self) == 0, return -1);
    CHECK_RET(CreateAclTensor(outData, shape, &outAddr, ACL_FLOAT, &out) == 0, return -1);
    int r = RunCholeskyTest(stream, self, true, out, "float_batch_48x3x3_upper", &ms);
    CleanupTensors(self, out, selfAddr, outAddr);
    return r;
  });

  // ==================== Summary ====================
  int passCount = 0, failCount = 0;
  for (auto& r : results) {
    if (std::get<2>(r)) passCount++; else failCount++;
  }

  LOG_PRINT("\n==============================================================\n");
  LOG_PRINT("  Test Summary\n");
  LOG_PRINT("--------------------------------------------------------------\n");
  LOG_PRINT("  %-4s %-45s %10s %s\n", "No.", "Test Name", "Time(ms)", "Result");
  LOG_PRINT("--------------------------------------------------------------\n");
  for (size_t i = 0; i < results.size(); i++) {
    LOG_PRINT("  %-4zu %-45s %10.3f %s\n", i + 1,
              std::get<0>(results[i]).c_str(),
              std::get<1>(results[i]),
              std::get<2>(results[i]) ? "PASS" : "FAIL");
  }
  LOG_PRINT("--------------------------------------------------------------\n");
  LOG_PRINT("  Total: %zu  Passed: %d  Failed: %d\n", results.size(), passCount, failCount);
  LOG_PRINT("==============================================================\n");

  // Release resources
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return failCount > 0 ? 1 : 0;
}
