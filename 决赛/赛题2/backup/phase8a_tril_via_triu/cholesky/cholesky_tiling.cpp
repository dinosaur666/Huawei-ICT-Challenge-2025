/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#include "cholesky_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "log/log.h"

namespace optiling {
constexpr uint32_t TILING_KEY_FALSE = 1;
constexpr uint32_t TILING_KEY_TRUE = 2;
constexpr uint32_t BYTE_LEN_4 = 4;
constexpr uint32_t MINIMUM_DIMENSION = 2;
constexpr uint32_t UPPER_INDEX = 0;
constexpr uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;

class CholeskyTiling {
public:
    explicit CholeskyTiling(gert::TilingContext* context) : tilingContext(context){};
    ge::graphStatus Init();
    ge::graphStatus RunBigKernelTiling();

private:
    uint8_t GetDataTypeSize();
    uint64_t GetTilingKeyVal();
    void FillTilingData();

private:
    gert::TilingContext* tilingContext = nullptr;
    ge::DataType dataType = ge::DT_UNDEFINED;
    CholeskyTilingData tilingData;
    uint8_t dataTypeSize = 4;
    uint32_t matSizeN = 0;
    uint32_t matrixNumCount = 0;
    uint32_t needCoreNum = 0;
    bool upper = false;
};

ge::graphStatus CholeskyTiling::Init() {
    auto inputTensor = tilingContext->GetInputTensor(0);
    if (inputTensor == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto inputDtype = inputTensor->GetDataType();
    if (dataType == ge::DT_UNDEFINED) {
        dataType = inputDtype;
        dataTypeSize = GetDataTypeSize();
    }

    auto attrs = tilingContext->GetAttrs();
    const bool* ptrUpper = attrs->GetAttrPointer<bool>(UPPER_INDEX);
    upper = *ptrUpper;

    auto matAShape = tilingContext->GetInputShape(0)->GetOriginShape();
    uint32_t inputDim = static_cast<uint32_t>(matAShape.GetDimNum());
    if (inputDim < MINIMUM_DIMENSION) {
        return ge::GRAPH_FAILED;
    }
    matSizeN = static_cast<uint32_t>(matAShape[inputDim-1]);
    matrixNumCount = 1;
    for (uint32_t i = 0; i < (inputDim - MINIMUM_DIMENSION); i++) {
        matrixNumCount = matrixNumCount * static_cast<uint32_t>(matAShape[i]);
    }

    auto compileInfo = reinterpret_cast<const CholeskyCompileInfo*>(tilingContext->GetCompileInfo());
    int64_t coreNumPlatForm = compileInfo->coreNum;
    needCoreNum = coreNumPlatForm < matrixNumCount ? coreNumPlatForm : matrixNumCount;

    size_t* currentWorkSpace = tilingContext->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, currentWorkSpace);
    // Tril-via-Triu path needs extra workspace for intermediate U matrix
    size_t wsSize = WS_SYS_SIZE;
    if (!upper) {
        wsSize += static_cast<size_t>(matrixNumCount) * matSizeN * matSizeN * dataTypeSize;
    }
    currentWorkSpace[0] = wsSize;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CholeskyTiling::RunBigKernelTiling() {
    tilingContext->SetBlockDim(needCoreNum);
    tilingContext->SetTilingKey(GetTilingKeyVal());
    tilingContext->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    FillTilingData();
    return ge::GRAPH_SUCCESS;
}

uint8_t CholeskyTiling::GetDataTypeSize() {
    switch (dataType) {
        case ge::DT_FLOAT:
            return BYTE_LEN_4;
        default:
            return BYTE_LEN_4;
    }
}

uint64_t CholeskyTiling::GetTilingKeyVal() {
    if (upper == true) {
        return TILING_KEY_TRUE;
    } else {
        return TILING_KEY_FALSE;
    }
}

void CholeskyTiling::FillTilingData() {
    tilingData.set_matrixNumCount(matrixNumCount);
    tilingData.set_matSizeN(matSizeN);
    tilingData.SaveToBuffer(tilingContext->GetRawTilingData()->GetData(), tilingContext->GetRawTilingData()->GetCapacity());
}

static ge::graphStatus CholeskyTilingFunc(gert::TilingContext* context)
{
    CholeskyTiling tilingObject(context);
    if (tilingObject.Init() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return tilingObject.RunBigKernelTiling();
}

static ge::graphStatus tilingPrepareTiling(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<CholeskyCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    
    OP_CHECK_IF(
        (compileInfo->coreNum <= 0),
        OP_LOGE(context->GetNodeName(), "Cholesky GetHardwareInfo Failed, vectorCoreNum: %d", compileInfo->coreNum), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Cholesky)
    .Tiling(CholeskyTilingFunc)
    .TilingParse<CholeskyCompileInfo>(tilingPrepareTiling);
}