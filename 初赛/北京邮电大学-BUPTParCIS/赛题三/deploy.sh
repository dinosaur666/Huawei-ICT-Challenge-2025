#!/bin/bash
set -e

# 定义颜色
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${GREEN}🚀 开始全量部署 Ascend-Fused-Sampler (算子 + 测试集)...${NC}"

# 1. 自动探测安装路径
VLLM_PKG_PATH=$(python3 -c "import vllm_ascend; import os; print(os.path.dirname(vllm_ascend.__file__))" 2>/dev/null)
PROJECT_ROOT=$(dirname "$VLL_PKG_PATH") # 获取 vllm-ascend 根目录

if [ -z "$VLLM_PKG_PATH" ]; then
    echo -e "${RED}❌ 错误: 未找到 vllm-ascend 环境！${NC}"
    exit 1
fi

# 2. 定义路径映射
# 算子路径
DEST_SAMPLER="$VLLM_PKG_PATH/sample/sampler.py"
DEST_KERNELS="$VLLM_PKG_PATH/ops/triton_kernels.py"
# 评测路径 (基于 image_0ec5e9 和 image_0ec5e4 的相对结构)
DEST_JSON="$PROJECT_ROOT/benchmarks/tests/serving-tests.json"
DEST_SH="$PROJECT_ROOT/benchmarks/scripts/run-performance-benchmarks.sh"

# 3. 执行备份
TIMESTAMP=$(date +"%m%d_%H%M")
echo -e "${YELLOW}📦 正在执行带时间戳的备份 (*.bak_$TIMESTAMP)...${NC}"
[ -f "$DEST_SAMPLER" ] && cp "$DEST_SAMPLER" "${DEST_SAMPLER}.bak_$TIMESTAMP"
[ -f "$DEST_KERNELS" ] && cp "$DEST_KERNELS" "${DEST_KERNELS}.bak_$TIMESTAMP"
[ -f "$DEST_JSON" ]    && cp "$DEST_JSON"    "${DEST_JSON}.bak_$TIMESTAMP"
[ -f "$DEST_SH" ]      && cp "$DEST_SH"      "${DEST_SH}.bak_$TIMESTAMP"

# 4. 替换新文件
echo -e "${GREEN}📥 正在替换优化后的文件...${NC}"
cp -f "./sampler.py" "$DEST_SAMPLER"
cp -f "./triton_kernels.py" "$DEST_KERNELS"
cp -f "./serving-tests.json" "$DEST_JSON"
cp -f "./run-performance-benchmarks.sh" "$DEST_SH"

# 5. 设置权限
chmod 755 "$DEST_SH"
chmod 644 "$DEST_SAMPLER" "$DEST_KERNELS" "$DEST_JSON"

echo -e "\n${GREEN}✅ 部署完成！${NC}"
echo -e "已替换算子: \n  - $DEST_SAMPLER \n  - $DEST_KERNELS"
echo -e "已替换评测集: \n  - $DEST_JSON \n  - $DEST_SH"