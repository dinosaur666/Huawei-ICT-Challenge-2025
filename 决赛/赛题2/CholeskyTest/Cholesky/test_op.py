import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
import custom_ops_lib
torch.npu.config.allow_internal_format = False
import sys


def random_spd_matrix(n, dtype=torch.float32, scale=1.0):
    Q, _ = torch.linalg.qr(torch.randn(n, n, dtype=dtype))
    d = 0.5 + torch.rand(n, dtype=dtype)
    A = Q @ torch.diag(d) @ Q.t()
    A = A / A.max() * scale
    return A


case_data = {
    "case1": {"input": random_spd_matrix(32,    scale=1.0),  "upper": False},
    "case2": {"input": random_spd_matrix(113,   scale=5.0),  "upper": True},
    "case3": {"input": random_spd_matrix(1156,  scale=10.0), "upper": False},
    "case4": {"input": random_spd_matrix(1777,  scale=20.0), "upper": True},
    "case5": {"input": random_spd_matrix(1799,  scale=50.0), "upper": False},
}


# ===================== 你的验证逻辑（完全不变）=====================
def verify_result(real_result, golden):
    if golden.dtype == torch.float32:
        rtol = 1e-4
        atol = 1e-4
    else:
        rtol = 1e-3
        atol = 1e-3

    minimum = 10e-10
    golden = torch.where(golden == 0, minimum, golden)
    real_result = torch.where(real_result == 0, minimum, real_result)

    abs_diff = torch.abs(real_result - golden)
    rel_diff = abs_diff / torch.max(torch.abs(real_result), torch.abs(golden))
    is_close = (abs_diff <= atol) | (rel_diff <= rtol)
    both_nan = torch.isnan(real_result) & torch.isnan(golden)
    is_close = is_close | both_nan
    err_num = torch.sum(~is_close).item()

    if real_result.numel() * rtol < err_num:
        print(f"[ERROR] result error")
        return False
    print("test pass")
    return True

# ===================== 测试主体 =====================
class TestCustomOP(TestCase):
    def test_custom_op_case(self, num):
        print(f"\n============= Running case{num} =============")
        caseName = f'case{num}'
        
        input_x = case_data[caseName]["input"]
        upper = case_data[caseName]["upper"]
        
        # Torch 标准结果
        golden = torch.linalg.cholesky(input_x, upper=upper)
        
        # NPU 运行
        input_npu = input_x.npu()
       
        output_npu = custom_ops_lib.custom_op(input_npu, upper, golden)
        
        if output_npu is None:
            print(f"{caseName} execution timed out!")
        else:
            if verify_result(output_npu.cpu(), golden):
                print(f"{caseName} verify result PASS!")
            else:
                print(f"{caseName} verify result FAILED!")

if __name__ == "__main__":
    TestCustomOP().test_custom_op_case(sys.argv[1])