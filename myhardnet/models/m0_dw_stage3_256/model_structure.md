# DepthwiseStage3HardNet 模型结构报告

## 汇总

| 项目 | 数值 |
| --- | ---: |
| 架构标识 | `hardnet_dw_stage3` |
| 模型类 | `DepthwiseStage3HardNet` |
| 描述子维度 | 256 |
| 输入形状 | `[1,1,32,32]` |
| 输出形状 | `[1,256]` |
| 总参数量 | 76,768 |
| 可训练参数量 | 76,768 |
| Conv/Linear MACs / patch | 5,156,864 |
| 约算 FLOPs / patch | 10,313,728 |

> 统计输入为单个 32×32 灰度 patch。MACs 只统计 Conv/Linear 的乘加；FLOPs 按 1 MAC≈2 FLOPs 约算。归一化、激活、池化、插值、拼接、注意力逐元素运算和残差相加未计入 MACs，因此该数值用于统一比较主干计算量，不等同于设备实测延迟。复合层的参数只统计其直接持有参数，子层参数与 MACs在各自明细行统计，避免重复。

## PyTorch 模块树

```text
DepthwiseStage3HardNet(
  (features): Sequential(
    (0): Sequential(
      (0): Conv2d(1, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
      (1): BatchNorm2d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
      (2): ReLU(inplace=True)
    )
    (1): Sequential(
      (0): Conv2d(32, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), groups=32, bias=False)
      (1): Conv2d(32, 32, kernel_size=(1, 1), stride=(1, 1), bias=False)
      (2): BatchNorm2d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
      (3): ReLU(inplace=True)
    )
    (2): Sequential(
      (0): Conv2d(32, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), groups=32, bias=False)
      (1): Conv2d(32, 64, kernel_size=(1, 1), stride=(1, 1), bias=False)
      (2): BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
      (3): ReLU(inplace=True)
    )
    (3): Sequential(
      (0): Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), groups=64, bias=False)
      (1): Conv2d(64, 64, kernel_size=(1, 1), stride=(1, 1), bias=False)
      (2): BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
      (3): ReLU(inplace=True)
    )
    (4): Sequential(
      (0): Conv2d(64, 64, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), groups=64, bias=False)
      (1): Conv2d(64, 128, kernel_size=(1, 1), stride=(1, 1), bias=False)
      (2): BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
      (3): ReLU(inplace=True)
    )
    (5): Sequential(
      (0): Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), groups=128, bias=False)
      (1): Conv2d(128, 128, kernel_size=(1, 1), stride=(1, 1), bias=False)
      (2): BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
      (3): ReLU(inplace=True)
    )
    (6): Dropout(p=0.12, inplace=False)
    (7): Sequential(
      (0): Conv2d(128, 128, kernel_size=(8, 8), stride=(1, 1), groups=128, bias=False)
      (1): Conv2d(128, 256, kernel_size=(1, 1), stride=(1, 1), bias=False)
    )
    (8): BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=False, bias=False, track_running_stats=True)
  )
)
```

## 逐层明细（按实际前向调用顺序）

| # | 层路径 | 类型 | 输入 | 输出 | 作用 | 参数量 | 可训练参数 | MACs/patch | FLOPs/patch≈ |
| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `features.0.0` | Conv2d | `[1,1,32,32]` | `[1,32,32,32]` | 局部空间特征提取；Conv 1→32，kernel=3×3，stride=1×1，dilation=1×1，groups=1 | 288 | 288 | 294,912 | 589,824 |
| 2 | `features.0.1` | BatchNorm2d | `[1,32,32,32]` | `[1,32,32,32]` | 批归一化，稳定特征分布；affine=True | 64 | 64 | — | — |
| 3 | `features.0.2` | ReLU | `[1,32,32,32]` | `[1,32,32,32]` | ReLU 非线性激活 | 0 | 0 | — | — |
| 4 | `features.1.0` | Conv2d | `[1,32,32,32]` | `[1,32,32,32]` | 逐通道空间特征提取；Conv 32→32，kernel=3×3，stride=1×1，dilation=1×1，groups=32 | 288 | 288 | 294,912 | 589,824 |
| 5 | `features.1.1` | Conv2d | `[1,32,32,32]` | `[1,32,32,32]` | 通道投影与融合；Conv 32→32，kernel=1×1，stride=1×1，dilation=1×1，groups=1 | 1,024 | 1,024 | 1,048,576 | 2,097,152 |
| 6 | `features.1.2` | BatchNorm2d | `[1,32,32,32]` | `[1,32,32,32]` | 批归一化，稳定特征分布；affine=True | 64 | 64 | — | — |
| 7 | `features.1.3` | ReLU | `[1,32,32,32]` | `[1,32,32,32]` | ReLU 非线性激活 | 0 | 0 | — | — |
| 8 | `features.2.0` | Conv2d | `[1,32,32,32]` | `[1,32,16,16]` | 逐通道空间特征提取；Conv 32→32，kernel=3×3，stride=2×2，dilation=1×1，groups=32 | 288 | 288 | 73,728 | 147,456 |
| 9 | `features.2.1` | Conv2d | `[1,32,16,16]` | `[1,64,16,16]` | 通道投影与融合；Conv 32→64，kernel=1×1，stride=1×1，dilation=1×1，groups=1 | 2,048 | 2,048 | 524,288 | 1,048,576 |
| 10 | `features.2.2` | BatchNorm2d | `[1,64,16,16]` | `[1,64,16,16]` | 批归一化，稳定特征分布；affine=True | 128 | 128 | — | — |
| 11 | `features.2.3` | ReLU | `[1,64,16,16]` | `[1,64,16,16]` | ReLU 非线性激活 | 0 | 0 | — | — |
| 12 | `features.3.0` | Conv2d | `[1,64,16,16]` | `[1,64,16,16]` | 逐通道空间特征提取；Conv 64→64，kernel=3×3，stride=1×1，dilation=1×1，groups=64 | 576 | 576 | 147,456 | 294,912 |
| 13 | `features.3.1` | Conv2d | `[1,64,16,16]` | `[1,64,16,16]` | 通道投影与融合；Conv 64→64，kernel=1×1，stride=1×1，dilation=1×1，groups=1 | 4,096 | 4,096 | 1,048,576 | 2,097,152 |
| 14 | `features.3.2` | BatchNorm2d | `[1,64,16,16]` | `[1,64,16,16]` | 批归一化，稳定特征分布；affine=True | 128 | 128 | — | — |
| 15 | `features.3.3` | ReLU | `[1,64,16,16]` | `[1,64,16,16]` | ReLU 非线性激活 | 0 | 0 | — | — |
| 16 | `features.4.0` | Conv2d | `[1,64,16,16]` | `[1,64,8,8]` | 逐通道空间特征提取；Conv 64→64，kernel=3×3，stride=2×2，dilation=1×1，groups=64 | 576 | 576 | 36,864 | 73,728 |
| 17 | `features.4.1` | Conv2d | `[1,64,8,8]` | `[1,128,8,8]` | 通道投影与融合；Conv 64→128，kernel=1×1，stride=1×1，dilation=1×1，groups=1 | 8,192 | 8,192 | 524,288 | 1,048,576 |
| 18 | `features.4.2` | BatchNorm2d | `[1,128,8,8]` | `[1,128,8,8]` | 批归一化，稳定特征分布；affine=True | 256 | 256 | — | — |
| 19 | `features.4.3` | ReLU | `[1,128,8,8]` | `[1,128,8,8]` | ReLU 非线性激活 | 0 | 0 | — | — |
| 20 | `features.5.0` | Conv2d | `[1,128,8,8]` | `[1,128,8,8]` | 逐通道空间特征提取；Conv 128→128，kernel=3×3，stride=1×1，dilation=1×1，groups=128 | 1,152 | 1,152 | 73,728 | 147,456 |
| 21 | `features.5.1` | Conv2d | `[1,128,8,8]` | `[1,128,8,8]` | 通道投影与融合；Conv 128→128，kernel=1×1，stride=1×1，dilation=1×1，groups=1 | 16,384 | 16,384 | 1,048,576 | 2,097,152 |
| 22 | `features.5.2` | BatchNorm2d | `[1,128,8,8]` | `[1,128,8,8]` | 批归一化，稳定特征分布；affine=True | 256 | 256 | — | — |
| 23 | `features.5.3` | ReLU | `[1,128,8,8]` | `[1,128,8,8]` | ReLU 非线性激活 | 0 | 0 | — | — |
| 24 | `features.6` | Dropout | `[1,128,8,8]` | `[1,128,8,8]` | 训练时随机失活，p=0.12 | 0 | 0 | — | — |
| 25 | `features.7.0` | Conv2d | `[1,128,8,8]` | `[1,128,1,1]` | 逐通道空间特征提取；Conv 128→128，kernel=8×8，stride=1×1，dilation=1×1，groups=128 | 8,192 | 8,192 | 8,192 | 16,384 |
| 26 | `features.7.1` | Conv2d | `[1,128,1,1]` | `[1,256,1,1]` | 通道投影与融合；Conv 128→256，kernel=1×1，stride=1×1，dilation=1×1，groups=1 | 32,768 | 32,768 | 32,768 | 65,536 |
| 27 | `features.8` | BatchNorm2d | `[1,256,1,1]` | `[1,256,1,1]` | 批归一化，稳定特征分布；affine=False | 0 | 0 | — | — |
