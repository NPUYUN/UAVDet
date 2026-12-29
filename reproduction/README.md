# UAVDet 毕设复现

本目录提供 YOLO11n、RepViT-Drone 和 HHFNet 在《毕设精简》两套 RGB 数据集上的训练和测试入口，以及消融和融合评估。Windows 环境使用 Python 3.10、支持本机显卡的 PyTorch、Torchvision 和 Ultralytics 8.3.99。当前电脑已装好依赖。换环境时先安装适合显卡的 PyTorch 和 Torchvision，再运行以下命令。

```powershell
cd 'D:/大学课程/大创无人机/reproduction'
python -m pip install -r requirements.txt
```

## DUT 实验结果 · RepViT Guided-Cls

在 Guided 的基础上，把骨干第 2 层的 P2 特征经 1×1 卷积送入 P2 分类塔。新增 1,024 个参数，框回归和其他尺度的输入保持不变。与 Guided 相比，DUT 测试集 mAP50 提高 0.5264 个百分点，mAP50–95 提高 0.0997 个百分点。

| DUT 测试集 | 参数量 | mAP50 | mAP50–95 | Fitness |
| --- | ---: | ---: | ---: | ---: |
| Patch | 750,887 | 92.5173% | 61.8029% | 0.648743 |
| Guided | 752,935 | 92.3984% | 61.9070% | 0.649561 |
| **Guided-Cls** | 753,959 | 92.9249% | 62.0067% | 0.650985 |

[本版权重](../weights/best.pt) · [测试指标](../weights/metrics.json)

### RepViT Guided 的 P2 分类旁路

参照 Guided，模型名为 `repvit-pan-mcn-v2-p2-haar-nwd-patch-guided-cls`。保留单处 Patch、Haar、Guided 和 TinyNWDAssigner。第 2 层的 32 通道特征通过零初始化的 1×1 卷积，直接加到第 13 层送给 P2 分类塔的输入。P2 框回归、P3、P4 不使用这条新通路。参数从 752,935 增加到 753,959。

验证集按长边 640 等比缩放、补边，三个预测尺度各取 NMS 前分数最高的 64 个候选。在 1,352 张仅含一个目标且目标短边小于 8 像素的图中，用置信度 ≥ 0.05、IoU ≥ 0.50 统计至少一个候选命中，Patch 有 1,163 张，Guided 有 1,142 张。这个差异提示小目标的候选覆盖值得检查，不能据此推断测试 mAP 的成因。实验检验浅层信号能否提高 mAP50，同时跟踪 mAP50–95 和 Fitness。

### 运行方式

在独立实验目录中准备 DUT 数据及运行环境。仓库附带 [Guided 参照指标](references/repvit-pan-mcn-v2-p2-haar-nwd-patch-guided.json)，仅供生成对照表使用。

执行 `python -u server/run_thesis_ablation.py --suite repvit-guided-cls-dut`。每组从头训练，使用两张空闲卡、100 轮、输入 640、总 batch 32、seed 0，验证集选取 best.pt，再双卡独立评估 DUT 测试集。本次独立测试覆盖 2,200 张图像。

指标文件中的 `sha256` 对应仓库权重，`server_checkpoint_sha256` 对应原始权重。归档时把训练路径替换为相对路径，参数和预测结果经核对一致。`training_commit` 与 `reference_commit` 记录本地实验代码版本。

## 历史对照 · Guided

Guided 用骨干 P2 相对于 2×2 邻域均值的残差，校正第 12 层拼接前的 Haar 上采样特征。与 Patch 相比，mAP50 下降 0.119 个百分点，mAP50–95 提高 0.104 个百分点，Fitness 提高 0.000818。

上轮参照提交为 `8c79a67`。在独立的运行目录准备 DUT 数据和运行环境，将参照提交中的 `weights/metrics.json` 放到 `references/repvit-pan-mcn-v2-p2-haar-nwd-patch.json`。执行 `python -u server/run_thesis_ablation.py --suite repvit-guided-dut`，分别等待两张空闲卡训练和测试。参照指标只用于比较，正式训练从头初始化。

## 数据准备

本机两套主实验数据已经转换为 YOLO 格式。后续可直接指定 `--dataset dut` 或 `--dataset detfly`。Anti2 和 Anti-MUAV15 为扩展数据。

| 数据集 | 训练 | 验证 | 测试 | 划分依据 |
| --- | ---: | ---: | ---: | --- |
| DUT Anti-UAV | 5,200 | 2,600 | 2,200 | 官方检测压缩包 |
| Det-Fly | 9,290 | 2,655 | 1,326 | 本地固定划分，约 7∶2∶1 |

需要重建时，在本目录执行以下命令。默认读取项目 `dataset` 中的 DUT 检测 ZIP 和 Det-Fly 原始图像与 XML，生成 `datasets/<数据集>/dataset.yaml`、YOLO 标注、逐图划分清单和转换统计。当输出目录已存在时可用 `--output` 选择新路径，再用 `--data` 指向新配置。默认通过硬链接减少图像的重复占用。如需独立图像副本，请加 `--copy-images`。

```powershell
python -m uavdet.data dut
python -m uavdet.data detfly
```

精简稿给出了 Det-Fly 的 7∶2∶1，未提供逐图清单。当前使用种子 42，在两个原始子目录内分别按文件名排序，以连续区段分配各集合。区段边界仍可能落在同一飞行录像内。要验证跨录像泛化，可以在获得真实录像编号后传入 `--groups`，使用带 `image,group` 表头的 CSV，同组帧会分到同一个集合。若获得原实验的逐图清单，可用 `--split-dir` 提供 `train.txt`、`val.txt`、`test.txt`。路径相对于 `JPEGImages`。当前划分记录在 `datasets/detfly/split_members.tsv`。 [DUT Anti-UAV 作者仓库](https://github.com/wangdongdut/DUT-Anti-UAV) · [Det-Fly 作者仓库](https://github.com/Jake-WU/Det-Fly)

## 使用最终训练权重

从本目录运行。原始文件放在上级目录，使用支持 `torch.serialization.safe_globals` 的 PyTorch。项目自带的加载器会用受限模式读取这两份文件，检查算子、路由、步长和全部参数及缓冲区，再将权重严格载入本地实现。无需安装原作者改动过的 Ultralytics，也无需改动全局 Python 安装。标准 Ultralytics 直接执行 `YOLO("HHFNet.pt")` 会缺少作者的自定义类。其他普通本地权重沿用原 Ultralytics 加载路径，仅使用可信来源的文件。

| 变体 | 对应文件 | 主要结构 | Detect 输入层 | 步长 | 未融合参数量 |
| --- | --- | --- | --- | --- | ---: |
| `repvit-final` | `RepViT-Drone.pt` | RepViTBlock 骨干和下采样，ResidualConverse2D，C3k2，RCSAB | 20、21、22 | 4、8、16 | 770,143 |
| `hhfnet-final` | `HHFNet.pt` | C2f_yolo，ReceptiveFieldAggregator，卷积颈部，传统分类分支 | 19、19、20 | 4、4、16 | 1,420,675 |

HHFNet 的两个高分辨率分支读取同一个第 19 层，各自有独立检测卷积。原模型的 YAML、运行时连接和步长均支持这一接法。RepViT 的第 21 层保留旁路。早期 `repvit-thesis-p2-p4`、`hhfnet` 与其他消融版本仍可作为对照。

### 直接测试

```powershell
python -m uavdet.experiment eval --dataset dut --split test --weights ../RepViT-Drone.pt --device 0 --batch 1 --name repvit-final-test
python -m uavdet.experiment eval --dataset dut --split test --weights ../HHFNet.pt --device 0 --batch 1 --name hhfnet-final-test
python -m unittest discover -s tests -v
```

在 Python 中可使用 `from uavdet.final_weights import load_detector`，再调用 `load_detector("../HHFNet.pt").predict(...)`。演示与融合入口也识别这两份权重。原文件的 `drone` 与 DUT 标注中的 `uav` 都表示类别 0。

### 检查训练或启动新实验

```powershell
python -m uavdet.experiment train --dataset dut --model repvit-final --device 0 --batch 2 --check-only
python -m uavdet.experiment train --dataset dut --model hhfnet-final --device 0 --batch 2 --check-only
```

去掉 `--check-only` 后会从头训练。需要微调时分别追加 `--init ../RepViT-Drone.pt` 或 `--init ../HHFNet.pt`。原文件没有可恢复的优化器状态，不能用作中途续训的 `--resume` 文件。上面的小批次只用于本机检查，正式复现实验使用原记录的总批量 32 和 `--workers 8`，需显存充足。

两种 final 变体默认采用原权重记录的 `optimizer=auto`、640 输入、100 轮、patience 100、seed 0、关闭 AMP、HSV 0.015/0.7/0.4、水平翻转 0.5、Mosaic 1.0 和最后 10 轮关闭 Mosaic。优化器由 Ultralytics 根据任务规模选择。本机 DUT 启动检查选择了 AdamW。其他变体保留原设置。原记录中的 `pretrained=True` 与 YAML 模型路径不能确定训练开始时是否实际加载了某份外部初始权重。

### 复现范围

模型文件没有提供自定义类的 Python 前向函数。代码依据保存的层结构和张量、局部归一化统计及 DUT 验证图重建。频域逆滤波参考 [ConverseNet 的 Converse2D](https://github.com/cszn/ConverseNet/blob/main/models/util_converse.py)，本地采用求解最近邻先验修正量的形式。自定义残差、动态空间注意力、跨尺度反馈和局部与全局特征融合的具体运算仍需要原代码或同一输入的逐层输出才能确认。按最终权重复测得到的指标不能证明从头训练会达到同样的结果。

## MCN-YOLO 改进实验

依据 [《MCN-YOLO：改进YOLOv12的无人机检测模型》公开摘要](https://wjfz.cbpt.cnki.net/portal/journal/portal/client/paper/15a49bb8cf12527f846b30749a509378) 的三个思路，在两套已验证的模型上分别加入多尺度分支、Haar 小波和动态特征融合。论文摘要没有提供完整拓扑、分支宽度或算子公式。这里的具体实现见 [mcn.py](uavdet/mcn.py)，属于本项目的改进实验。原有两套网络已使用 P2 且没有 P5，故保留各自的检测分支。

| 变体 | 原版 | Detect 输入层 | 步长 | 单类未融合参数量 |
| --- | --- | --- | --- | ---: |
| `repvit-mcn` | `repvit-final` | 20、21、22 | 4、8、16 | 806,427 |
| `hhfnet-mcn` | `hhfnet-final` | 19、19、20 | 4、4、16 | 1,456,959 |

- 第 7 层在原 SPPF 后追加 C3SFCE。一路做局部和空洞深度卷积，另一路将特征分成 Haar 低频与三个细节子带。低频送入 YOLO12 的四区域 ABlock，细节子带经逐通道卷积残差修正后做逆变换，最后融合两路。输入 640 时，在 20×20 的低频图上做区域注意力。
- 第 10 层在原 P3 融合后追加 MPBFC2f。四路分别保留旁路、全局通道门控、3×3 局部响应和膨胀率为 2 的 5×5 响应。与第 7 层相同，增量分支使用初值 0.1 的逐通道残差系数。
- 第 9、12、15、18 层将直接拼接改成动态加权拼接。由两路特征的通道均值预测逐位置互补权重，限制在 0.5 至 1.5。门控卷积以零初始化，初始拼接结果与原操作相同。

两组均从头训练。对照关注整套改动的净收益，不能用单次结果推断各模块的独立贡献。使用 DUT 的 5,200 张训练图、2,600 张验证图和 2,200 张测试图。训练参数沿用 final 配置，100 轮、batch 32、640 输入、seed 0、patience 100、自动优化器、AMP 关闭。不加载学长的权重。

在工程目录执行本地检查。

```powershell
python -m unittest discover -s tests -p test_mcn.py -v
python -m uavdet.experiment train --model repvit-mcn --dataset dut --device 0 --batch 2 --check-only
python -m uavdet.experiment train --model hhfnet-mcn --dataset dut --device 0 --batch 2 --check-only
```

服务器使用独立实验目录，准备 `datasets/dut`、`.yolo-config/Arial.ttf`、`uavdet/` 和 `server/run_thesis_ablation.py` 后执行以下命令。脚本等待两张空闲卡，各模型使用一张。每组训练完成后，使用该组的 `best.pt` 在同一张卡上独立运行 `split=test`，评估 batch 为 1。

```bash
python -u server/run_thesis_ablation.py --suite mcn-dut
```

只对比 `runs/dut-*-mcn-test/metrics.json` 中的 mAP50 与 mAP50–95，检查 `server-logs/summary.json` 中两组都完成。历史对照为同名 final 模型的独立 DUT 测试结果。

### RepViT-Drone 的 P2、P3、P4 对照

两组共用[八层骨干](uavdet/repvit-thesis-p2-p4-backbone.yaml)，按 n 规格使用深度倍率 0.5 和宽度倍率 0.25。两次最近邻上采样分别融合第 4、2 层，随后两次 3×3 步长 2 的卷积分别融合第 10、7 层。第 10、13、16、19 层的 C3k2 各重复一次，仅最后一处启用 C3k。Detect 直接读取第 13、16、19 层，640 输入下分辨率依次为 160、80、40，步长为 4、8、16。

| 模型名 | 变化 | 单类训练参数总量 |
| --- | --- | ---: |
| `repvit-pan` | 沿用 `repvit-thesis-p2-p4` 的结构，训练设置与本次 MCN V2 对齐 | 711,883 |
| `repvit-pan-mcn-v2` | 第 7 层 SPPF 后追加 C3SFCE，第 10 层追加 MPBFC2f，第 9、12、15、18 层采用动态加权拼接 | 747,111 |

V2 只对 Haar 低频使用 YOLO12 的 ABlock，三个细节子带原样送入逆变换。两组均省去 `repvit-final` 的 ResidualConverse2D、颈部 RepViTBlock 和检测前的 RCSAB。旧版模型名和训练设置保持不变。

在新实验目录执行 `python -u server/run_thesis_ablation.py --suite repvit-pan-dut`。先跑 MCN V2，再跑对照。每组等两张空闲卡进行 DDP 训练，总 batch 32，输入 640，seed 0，100 轮，从头训练，使用与 final 相同的增强和优化器设置。每次训练后在一张空闲卡上以 batch 1 评估 DUT 测试集。两组完成后查看 `server-logs/dut-repvit-pan-test-map.csv`，差值为相对 `repvit-pan` 的百分点变化。

### HHFNet-MCN 后续单因素对照

保留原模型名 `hhfnet-mcn` 和旧权重的计算路径。以下两个选项均以它为参照，沿用相同训练配置、P3 模块、四处动态拼接和两路 P2 加一路 P4 的检测头。原服务器套件 `mcn-dut` 仍只选择上表两组。

| 本地模型名 | 第 7 层 C3SFCE 的变化 | 单类参数量 |
| --- | --- | ---: |
| `hhfnet-mcn-v2` | 保留低频 ABlock，三个 Haar 细节子带直接送入逆变换，去掉逐通道卷积残差 | 1,455,903 |
| `hhfnet-mcn-no-attn` | 仅移除原版低频 ABlock 内的区域注意力，保留残差 MLP 和原有高频卷积 | 1,450,975 |

用 `python -m unittest discover -s tests -p test_mcn.py -v` 检查共享参数初始化、细节子带重建、前向和梯度。复用原版权重进行的验证集推理仅用于检查模块敏感性。

在新实验目录下执行 `python -u server/run_thesis_ablation.py --suite hhfnet-mcn-v2-dut`，仅运行 HHFNet-MCN V2。调度器等两张 GPU 空闲后启动两个 DDP 进程，共同在 DUT 上从头训练 100 轮，总 batch 32。训练结束后自动用一张空闲卡加载 `best.pt` 做一次独立测试，batch 1。查看 `server-logs/dut-hhfnet-mcn-v2.json` 的 `train_gpu` 和 `test_gpu` 确认各阶段实际用卡，测试结果在 `runs/dut-hhfnet-mcn-v2-test/metrics.json`。

## MCN V2 加入 YOLOv12 区域注意力和 R-ELAN

在 `repvit-pan-mcn-v2` 和 `hhfnet-mcn-v2` 的第 6 层输出后、SPPF 前各插入一个 `P4RELAN`。输入为 640 时，该模块处理 128×40×40 特征。它采用 Ultralytics 8.3.99 的 `A2C2f`，设置 `n=1, a2=True, area=4, residual=True, e=0.5`，内部有两个 ABlock。分支聚合后通过初值 0.01 的可学习通道权重加回输入。原 V2 的 Haar 高频直通、检测路由和特征拼接保留。两个实验分别测量这项组合改动在各自 V2 上的效果，无法单独归因给注意力或残差。

| 新模型 | 原模型参数量 | 新模型参数量 |
| --- | ---: | ---: |
| `repvit-pan-mcn-v2-relan` | 747,111 | 846,055 |
| `hhfnet-mcn-v2-relan` | 1,455,903 | 1,554,847 |

在独立实验目录运行 `python -u server/run_thesis_ablation.py --suite mcn-v2-relan-dut`。每 15 秒检查一次，连续三次空闲的 GPU 才参与分配。每组使用两卡 DDP 从头训练 100 轮，总 batch 32，输入 640，seed 0，沿用 V2 的增强、优化器和精度设置。四卡空闲时两组可并行。训练期间用验证集选择 `best.pt`。

独立测试也等待两张空闲卡。DUT 测试集按原顺序分给两张卡，每卡 1,100 张，每次处理一张。预测按原顺序汇总后在全集上统一计算 mAP。可在 `runs/dut-<新模型>-test/metrics.json` 检查 `images_per_gpu` 和两项 mAP。若在 `references/<原模型>.json` 放入对应 V2 的 DUT 测试指标，两组完成后会在 `server-logs/` 写出各自的 `dut-<新模型>-test-map.csv`，差值单位为百分点。

## MCN V2 用 A2C2f 替换 P4 特征提取模块

本轮从两份原 V2 结构出发，把第 6 层直接换成 `P4A2C2f`。第 5 层仍负责下采样。第 6 层输入和输出均为 128 通道，输入 640 时特征图为 40×40。HHFNet 第 18 层仍读取第 6 层。两组的 P2、P3、动态拼接和检测头连接均不变。

| 变体 | 第 6 层原模块 | 原 V2 参数量 | 上轮叠加版 | 本轮替换版 |
| --- | --- | ---: | ---: | ---: |
| `repvit-pan-mcn-v2-a2-p4` | 步长为 1 的 RepViTBlock | 747,111 | 846,055 | 763,367 |
| `hhfnet-mcn-v2-a2-p4` | ReceptiveFieldAggregator | 1,455,903 | 1,554,847 | 1,443,839 |

区域注意力集中在第 6 层。第 7 层保留 SPPF、C3SFCE 空间分支、Haar 分解与逆变换，低频只保留原 MLP 和内部残差，三个高频子带直通。第 6 层的四区域设置和关闭块级缩放残差的选择参考 [YOLO12n 配置](https://github.com/ultralytics/ultralytics/blob/v8.3.99/ultralytics/cfg/models/12/yolo12.yaml)及[模型解析代码](https://github.com/ultralytics/ultralytics/blob/v8.3.99/ultralytics/nn/tasks.py#L1325-L1328)。为控制开销，本项目采用 `n=1`，保留两个 ABlock 的内部残差。该对照衡量整套替换方案，无法分别归因于第 6 层替换、外层残差或低频注意力调整。

在独立实验目录运行 `python -u server/run_thesis_ablation.py --suite mcn-v2-a2-p4-dut`。沿用上轮 DUT 双卡训练和双卡测试设置，100 轮，seed 0，总 batch 32，测试每卡 batch 1。可将原 V2 和叠加版的测试指标分别放在 `references/<原模型>.json` 和 `references/<原模型>-relan.json`。运行结束后查看 `server-logs/dut-<新模型>-test-map.csv`，两项 mAP 的变化均相对原 V2 计算。

## 保留 P4 替换，恢复 Haar 低频注意力

`repvit-pan-mcn-v2-a2-p4-ll` 和 `hhfnet-mcn-v2-a2-p4-ll` 直接复用上轮替换版的第 6 层 A2C2f，仅将第 7 层 Haar 低频分支的 LowBandMLP 恢复为 V2 的 ABlock。输入 640 时该分支处理 32×20×20 的低频特征，单头、四区域。原 MLP、三个高频子带的直通路径、动态拼接和检测头保持不变。每组增加 5,984 个参数。单类 RepViT 和 HHFNet 分别为 769,351 和 1,449,823 个参数。

在新实验目录运行 `python -u server/run_thesis_ablation.py --suite mcn-v2-a2-p4-ll-dut`。训练和测试均需两张空闲 GPU，沿用上一轮的 DUT 划分和训练设置。将原版、叠加版和上轮替换版各自的测试指标放到 `references/<模型名>.json`。训练后根据验证集所选 `best.pt` 对全量 DUT 测试集进行一次独立测试。

- `server-logs/dut-<新模型>-ll-effect.csv` 对比恢复低频注意力前后，两者第 6 层相同。
- `server-logs/dut-<新模型>-test-map.csv` 对比原 V2、叠加版、上轮替换版和本轮。对比本轮与原 V2 可以单独考察第 6 层替换。叠加版有额外残差，单独作为历史参照。

## MCN V2 的 P3 到 P2 上采样对照

两个变体只替换第 11 层，保留各自原 V2 的骨干、P4 低频注意力、融合路径和检测头。输入 640 时，`HaarDetailUpsample` 把 64×80×80 的特征图放大到 64×160×160。先减去局部均值，再用逐通道 3×3 卷积预测三个 Haar 细节系数。每个 2×2 输出块的均值保留对应的 P3 值。新增卷积从零开始，初始输出与最近邻插值相同。该设计用于检验小目标定位能否受益于局部细节。

| 变体 | 原 V2 | 单类参数量 |
| --- | --- | ---: |
| `repvit-pan-mcn-v2-p2-haar` | `repvit-pan-mcn-v2` | 748,839 |
| `hhfnet-mcn-v2-p2-haar` | `hhfnet-mcn-v2` | 1,457,631 |

在新的实验目录运行 `python -u server/run_thesis_ablation.py --suite mcn-v2-p2-haar-dut`。与两份原 V2 一致，每组双卡训练 100 轮，输入 640，总 batch 32，seed 0。每个阶段先连续三次确认所需 GPU 空闲。训练完成后用验证集选出的 `best.pt` 单卡测试 DUT 全部 2,200 张，batch 1。将两个参照的独立测试指标放到 `references/<原模型名>.json`，即可在两组结束后查看 `server-logs/dut-<变体名>-test-map.csv`。按未舍入的 `0.1 × mAP50 + 0.9 × mAP50–95` 比较各自原版。

## P2 Haar 的小目标正样本分配实验

上一轮实验使用 `repvit-pan-mcn-v2-p2-haar-nwd`，以 `repvit-pan-mcn-v2-p2-haar` 为参照。仅在训练目标分配中修改框相似度。用 [NWD 论文公式 7、8](https://arxiv.org/pdf/2110.13389#page=5) 衡量中心和宽高偏差。混合权重和阈值为本项目的实验设定。

在模型输入的像素坐标下，以标注框面积的平方根为尺度。DUT 训练集按长边 640 等比缩放、增强前的尺度中位数约为 10.77 像素，NWD 的归一化常数取 11。尺度不超过 16 像素时，使用 75% 截断到非负的 CIoU 和 25% NWD。16 到 32 像素之间，NWD 权重线性减到零，32 像素及以上保留原分数。该分数参与候选排序、冲突消解和软标签归一化。框内候选限制、top-k、框回归损失、DFL、网络、NMS 和测试指标均保持原配置。没有落在框内的候选点时，这项改动无法补出正样本。

在独立实验目录执行 `python -u server/run_thesis_ablation.py --suite mcn-v2-p2-haar-nwd-dut`。双卡从头训练 100 轮，seed 0，640，总 batch 32。验证集选出 `best.pt` 后单卡测试 2,200 张，batch 1。在 `references/<对应的 Haar 模型名>.json` 放入上轮测试指标，实验完成后可在 `server-logs/dut-<新模型名>-test-map.csv` 查看相对 Haar 的变化。参照模型、训练和测试配置记入 `server-logs/plan.json`。

## RepViT 的 P1 → P2 并联下采样

`repvit-pan-mcn-v2-p2-haar-nwd-patch` 以 `repvit-pan-mcn-v2-p2-haar-nwd`（提交 `af19788`）为参照。第 1 层在原有下采样旁并联 2×2、步长为 2 的卷积，将 16 通道的 P1 特征投影到 32 通道，在通道混合前相加。新增的 2,048 个权重以零初始化，总计 750,887 个参数。保留 Haar 上采样、TinyNWDAssigner 和 P2、P3、P4 检测头。

在准备好 DUT 数据的独立实验目录中运行 `python -u server/run_thesis_ablation.py --suite repvit-patch-dut`。该命令只启动本分支的这一组实验，等待两张空闲 GPU 后从头训练 100 轮，输入 640，总 batch 32，seed 0。训练结束后，单卡用验证集选出的 `best.pt` 测试 DUT 全部 2,200 张图，batch 1。

如需自动生成对照表，先将参照提交中的 `weights/metrics.json` 复制为 `references/repvit-pan-mcn-v2-p2-haar-nwd.json`。完成后查看 `server-logs/dut-repvit-pan-mcn-v2-p2-haar-nwd-patch-test-map.csv`。

## 启动检查

`--check-only` 初始化与正式训练相同的训练器和优化器，读取一个真实批次，检查损失及梯度，再用临时检查点在两张真实测试图上走通评估和报告输出。检查在正式训练循环前退出，执行 0 次优化器更新，临时检查点与临时测试报告会自动清理。终端中的 `Startup check:` 会列出实际加载的样本数和输入尺寸。

本机 RTX 5060 Laptop GPU 已通过三个主模型在 DUT 和 Det-Fly 上的 6 组检查，以及 6 个额外消融配置在 DUT 上的检查。输入均为 640×640，批量 4，FP32。

```powershell
python -X utf8 -m uavdet.experiment train --dataset dut --model hhfnet --device 0 --batch 4 --no-amp --check-only
```

## 正式训练、测试和消融

本次按表 3-5 重跑的四行依次使用 `repvit-thesis-backbone`、`repvit-thesis-downsample`、`repvit-thesis-ric`、`repvit-thesis`。第一行在紧凑骨干的 P3/P4/P5 输出处做通道投影，对接原宽度的 YOLO11n 颈部和检测头。后续三行分别替换四处骨干和两处颈部下采样、替换两处上采样、在检测前加入三处 AFCA。这是对图 3-2 文字说明的重建，通道投影与内部宽度是实现选择。表 4-3 使用下文列出的四个 HHFNet 选项。

在服务器独立实验目录内运行 `python server/run_thesis_ablation.py`。该目录需要本项目的 `uavdet/`、已准备的 `datasets/`、AMP 检查权重 `yolo11n.pt` 和 `.yolo-config/Arial.ttf`。脚本按启动时的空闲显卡并行分配 DUT 九组和 Det-Fly 三组。每组训练使用 100 轮、patience 100、batch 32，然后使用最佳权重以 batch 1 测试。训练目录、测试指标和逐任务状态分别写入 `runs/` 和 `server-logs/`。

### DUT 紧凑 RepViT 下采样对照

四组共用七个 RepViTBlock。入口和 P2 至 P5 的通道数依次为 16、24、64、64、88。P3、P4、P5 直接接入颈部，使用四个 C3k2 融合块，三个检测尺度的输出宽度为 64、64、88。通道宽度是根据表 3-5 轻量化目标选择的复现配置。四组均使用最近邻上采样，检测前关闭 AFCA。

| 组别 | 训练模型名 | 六处下采样的算子 | 下采样前的通道门控 |
| --- | --- | --- | --- |
| A | `repvit-compact-conv` | 普通 3×3 卷积 | 关 |
| B | `repvit-compact-conv-gate` | 普通 3×3 卷积 | 开 |
| C | `repvit-compact-separable` | 逐通道 3×3 卷积及 1×1 投影 | 关 |
| D | `repvit-compact-separable-gate` | 逐通道 3×3 卷积及 1×1 投影 | 开 |

六处下采样分别位于骨干四个阶段的入口和颈部两条自底向上路径。四组的首层统一使用步长 2 的普通卷积。在新的服务器实验目录中准备与上一轮相同的数据和依赖，然后运行以下命令。每个任务单独占用一张空闲卡，四组均使用种子 0 和随机初始化。

```bash
python server/run_thesis_ablation.py --suite compact-dut
```

先用 DUT 验证集比较 A 与上一轮骨干，再用 B−A 和 D−C 检查通道门控的贡献，用 C−A 和 D−B 检查可分离卷积的影响。选型以验证集 mAP50–95 为主，同时记录召回率和 mAP50。独立测试集用于报告各组最佳权重的最终指标。表 3-5 中仅引入 RepViT 的对应行报告召回率 82.66%、mAP50 89.44%、mAP50–95 56.97% 和体积 1.7 MB。

### DUT 骨干对照

DUT 骨干对照在独立实验目录运行 `python server/run_thesis_ablation.py --suite backbone-dut`。每组使用一张空闲卡，训练协议与前一轮一致。用独立测试集上最佳权重的 mAP50 和 mAP50–95 做以下配对比较。

| 模型名 | 替换层 | 对照模型 |
| --- | --- | --- |
| `compact-c3k2` | P2–P5 的第 2、4、6、8 层换成同宽 C3k2 | A（`repvit-compact-conv`） |
| `yolo11n-repvit-p4` | 仅第 6 层换成两个 128 通道 RepViTBlock | 标准单类别 YOLO11n |
| `yolo11n-repvit-p5` | 仅第 8 层换成两个 256 通道 RepViTBlock | 标准单类别 YOLO11n |

### HHFNet 结构核对与 DUT 对照

精简稿第 4 章描述了骨干、双向融合、CSF 和 PRFA 的作用。图 4-2 在 Markdown 中仅有图题。立项答辩 PPT 第 14 页给出模块概念示意。通道、重复数、投影和 CSF 的具体位置均按本项目实现记录。

| 位置（640 输入） | 标准 YOLO11n | 重建的 HHFNet 基础结构 |
| --- | --- | --- |
| 首层、P2 输出 | 16、64 通道 | 24、40 通道 |
| P3、P4、P5 骨干输出 | 128、128、256，末端 SPPF＋C2PSA | 80、128、192，末端 SPPF |
| 两次自顶向下拼接→融合 | 384→128、256→64 | 320→128、208→80 |
| 两次自底向上拼接→融合 | 192→128、384→256 | 208→128、320→192 |
| 融合算子、颈部下采样 | C3k2、普通卷积 | 1×1 卷积＋倒残差块、可分离卷积 |
| 三路 Detect 输入 | 64、128、256 | 80、128、192 |

在新的实验目录运行 `python server/run_thesis_ablation.py --suite hhfnet-dut`。前两项分别与标准 YOLO11n 比较；后两项固定 P5 的 PRFA，对照已有的“仅 PRFA”和“PRFA＋两处 CSF”。所有配置使用相同的 DUT 划分与训练设置。

- `hhfnet-backbone-only` 使用重建骨干。P3（80→128）和 P5（192→256）用 1×1 卷积对接标准颈部，P4 直接接入。该对照包含两处接口投影。
- `hhfnet-neck-only` 保留标准骨干、拼接路径、融合宽度和 Detect，仅把四个融合算子和两个下采样算子换成 HHFNet 的实现。
- `hhfnet-prfa-csf-p3` 和 `hhfnet-prfa-csf-p4` 分别只在自顶向下的 P3（80×80）、P4（40×40）融合后加入 CSF。P4 输出还参与后续 P3 融合。

### DUT 的 P3、P5 接口对照

在独立实验目录执行 `python server/run_thesis_ablation.py --suite hhfnet-projection-dut`。四组共用重建的 HHFNet 骨干和 `hhfnet-neck-only` 的颈部算子、宽度及拼接路径，检测输入为 64/128/256。P4 直接接入，CSF 与 PRFA 均关闭。模型名 `hhfnet-proj-<P3>-<P5>` 中，`learn` 使用 1×1 卷积、BN、SiLU；`pad` 在原通道之后补零，P3 从 80 补到 128，P5 从 192 补到 256。固定种子时四组共用层的初始权重一致。四组各训练 100 轮，并以各自的最佳权重报告 DUT 独立测试集的 mAP50 和 mAP50–95。

### P5 骨干增强、P3 细节融合和跨尺度反馈对照

这四项以 `hhfnet-neck-only` 为共同参照。该参照使用标准 YOLO11n 骨干和轻量颈部，已有 DUT 测试 mAP50 / mAP50–95 为 85.29% / 54.34%。各组保留标准三尺度接口，从头训练。候选配置可用 `python server/run_thesis_ablation.py --suite hhfnet-feedback-dut` 在独立实验目录调度。

| 模型名 | 相对上一项的改动 | 比较目的 |
| --- | --- | --- |
| `hhfnet-neck-prfa` | 在骨干末端 C2PSA 之后加入 PRFA，反馈分支的输出 BN 缩放初始为零 | 与原颈部参照比较 P5 上下文聚合 |
| `hhfnet-neck-prfa-detail` | 在 P3 的自顶向下拼接前，为骨干侧路加入逐通道可学习的局部细节增益 | 与第一项比较融合改动 |
| `hhfnet-neck-prfa-detail-csf` | 在融合后的 P3 加入原单输入 CSF | 与第二项比较原版反馈 |
| `hhfnet-neck-prfa-detail-cross-csf` | 同位置改用 P3 和颈部 P4 双输入反馈 | 与第二项比较新增反馈的净收益，与第三项比较新旧实现 |

局部细节取侧路特征减去 3×3 邻域均值，初始增益为零。双输入反馈将上采样前的 P4 映射到 P3 分辨率，用 P3 和 P4 联合生成门控，再将反馈残差加回 P3。残差输出初始为零。正式实验沿用相同数据、初始化策略和训练超参数，在验证集上选权重，固定配置后报告 DUT 独立测试集的两项 mAP。

### DUT 的 HHFNet 基础结构消融

在独立实验目录运行 `python server/run_thesis_ablation.py --suite hhfnet-base-dut`。以 `hhfnet-neck-only` 为共同参照，固定 SPPF、P3/P4/P5 接口、轻量颈部、检测头和训练配方，CSF 与 PRFA 均关闭。毕设表 4.3 基础结构为 91.76% / 59.79%，参照模型的 DUT 独立测试成绩为 85.29433% / 54.34192%（mAP50 / mAP50–95）。以下是对基础结构的重建假设。

| 配置 | 骨干 P5（第 10 层） | 颈部 P3（第 15 层） |
|---|---|---|
| `hhfnet-base-p3-detail` | 标准 C2PSA | 骨干侧路增加逐通道局部细节增益 |
| `hhfnet-base-p5-bypass` | 恒等映射，保留 SPPF 和两处 P5 路由 | 标准拼接 |
| `hhfnet-base-p5-local` | 仅将注意力算子换成 3×3 深度卷积和 BN，沿用通道拆分、残差、前馈和输出投影 | 标准拼接 |
| `hhfnet-base-p5-local-p3-detail` | 同上 | 同第一组的细节增益 |

比较参照、P3 单改、P5 局部卷积单改、两者组合可分解主效应与交互。P5 旁路组单测移除整块的影响。所有组从头训练 100 轮，使用各自验证集选择的 `best.pt` 评估 DUT 测试集。四组完成后，`server-logs/dut-base-test-map.csv` 给出两项 mAP 及相对于参照的百分点差值。

### DUT 的 P2 骨干与 P4 双向融合对照

在独立实验目录运行 `python server/run_thesis_ablation.py --suite hhfnet-layer-dut`。参照 R 为 `hhfnet-neck-only`。A（`hhfnet-p2-wide`）仅将第 2 层 C3k2 的内部通道从 16 增至 24。B（`hhfnet-p4-skip`）仅在第 6 层增加可学习标量乘以输入的直连，初值为零。C（`hhfnet-p4-topdown`）仅恢复标准 YOLO11n 的第 13 层 C3k2，D（`hhfnet-p4-bottomup`）仅恢复第 19 层。C、D 优先调度。首轮同种子 0、相同公共层初始化，训练 100 轮。独立测试使用各自的 `best.pt`，结果在 `server-logs/dut-base-test-map.csv`。

筛选时读取 `best.pt` 所记录 epoch 的验证集 mAP50 与 mAP50–95，要求两项均高于 R。若同类有多个合格候选，优先取验证 mAP50–95 更高者，以验证 mAP50 破同分。若骨干和融合均有合格候选，再训练二者的组合；在所有合格候选中按同一规则选一项，与 R 成对复跑种子 1、2。筛选依据和成对测试差值写入 `server-logs/layer-followup.json`。可用 `--reference-weights` 指定种子 0 的 R 权重。

### P4 骨干直连与自底向上融合

在独立实验目录运行 `python server/run_thesis_ablation.py --suite hhfnet-p4-balance-dut`。四组包括本轮重新训练的 `hhfnet-neck-only` 参照、仅改骨干的 `hhfnet-p4-channel-skip`、仅改颈部的 `hhfnet-p4-balance` 和两者组合的 `hhfnet-p4-channel-skip-p4-balance`。骨干第 6 层的 128 个输入通道各学习一个直连系数。颈部第 19 层由两路特征的全局均值计算每张图像的标量 s，再分别以 1+s、1−s 加权下采样 P3（64 通道）和自顶向下 P4（128 通道）。s 为 0.5 倍的 tanh 输出。加权后沿用参照模型的完整轻量融合块。两处改动均从零系数开始。

在相同种子下检查三种候选与参照的初始预测一致。正式实验的两项 DUT 测试 mAP 存入 `server-logs/dut-base-test-map.csv`，差值按本轮重新训练的参照计算，历史参照单列。比较骨干单改与参照、颈部单改与参照、组合与两种单改，可以区分两处改动的贡献。

### YOLO11n 去掉 P5 骨干阶段

`python server/run_thesis_ablation.py --suite yolo11n-p5-dut` 在 DUT 上重新训练标准 YOLO11n 和 `yolo11n-no-p5`。后者保留标准骨干的 P1 入口与 P2、P3、P4 三个阶段。颈部从 P4 开始向 P3 融合，再将 P3 下采样回 P4，检测头输出 P3、P4 两个尺度。这项对照比较同时去掉 P5 骨干和关联融合路径的效果。

每组用两张空闲 GPU 做 DDP 训练，总 batch 32，每卡 16 张，从头训练 100 轮、输入 640、种子 0。训练完成后，用各自的 `best.pt` 在一张空闲 GPU 上完成 batch 1 的独立 DUT 测试。两个训练作业在有四张空闲卡时可同时运行。对照结果写入 `server-logs/dut-yolo11n-p5-test-map.csv`。

### RepViT-Drone 去掉 P5 骨干阶段

`python server/run_thesis_ablation.py --suite repvit-p4-dut` 在 DUT 上训练 `repvit-p4-backbone`。它使用首版 `repvit` 的 P2、P3、P4 骨干结构，在最深的 P4 特征上开始 RIC 上采样，再经过 P3 融合和 P4 回流。P3、P4 分别经过 AFCA 后送入 Detect。P4 到 P5 的下采样、P5 的 RepViTBlock、SPPF 及 P5 的颈部路径一并移除。

训练使用两张空闲 GPU、总 batch 32、输入 640、100 轮及种子 0。完成后用 `best.pt` 在一张空闲卡上做独立 DUT 测试，结果位于 `runs/dut-repvit-p4-backbone-test/metrics.json`。

### RepViT-Drone 的 P2、P3、P4 检测

`python server/run_thesis_ablation.py --suite repvit-p2-dut` 在 DUT 上训练 `repvit-p2-p4`。骨干在 P4 结束，保留原来的通道注意力下采样。颈部用最近邻上采样完成 P4→P3→P2 的融合，再由 P2 向 P3 和 P4 回流。Detect 使用 P2、P3、P4 三个尺度，步长为 4、8、16，对应通道为 24、48、80。图中使用最近邻上采样，移除了 RIC、AFCA 和依赖 P5 的路径。

调度器等两张 GPU 同时空闲后启动 DDP。训练使用 640 输入、总 batch 32、100 轮和种子 0，之后用 `best.pt` 在一张空闲卡上完成独立 DUT 测试，报告 `runs/dut-repvit-p2-p4-test/metrics.json`。

### RepViT-Drone 使用毕设提供的 P2–P4 骨干

`repvit-thesis-p2-p4` 从 `uavdet/repvit-thesis-p2-p4-backbone.yaml` 读取提供的八层骨干。按 YOLO11n 宽度倍率 0.25 缩放首个通道参数，因此入口、P2、P3、P4 的输出通道分别为 16、32、64、128。RepViTBlock 的第二个数作为隐藏通道参数，只有步长为 2 的块改变分辨率。P2、P3、P4 分别从第 2、4、7 层取特征，P4 取 SPPF 输出。

模块按 `RepViTBlock(inp, oup, hidden_dim, kernel_size=3, stride=1, use_se=False, use_hs=False)` 接收参数。入口从上一层推导 `inp`，缩放得到 `oup`。层表的重复数由外层解析，当前每行只构造一个块。输入的 `hidden_dim` 必须等于 `2 × inp`，步长 2 在投影后使用 `2 × oup` 作为通道混合宽度。两种 `use_hs` 取值均使用 GELU。

六个块在层表中均显式指定 `use_se=true`，覆盖模块的默认值。SE 沿用本地 ReLU 门控，瓶颈宽度取输入通道的四分之一并按 8 取整。早期无层表的重建变体通过兼容类保留原有 SiLU 门控。

颈部采用 YOLO11n 的双向融合顺序。两次自顶向下融合使用最近邻上采样、拼接和 C3k2，两次自底向上融合使用 3×3 步长 2 卷积、拼接和 C3k2，最后一处 C3k2 启用 C3k。检测用 YOLO11 Detect，P2、P3、P4 输入宽度为 32、64、128，检测步长为 4、8、16。第 7 层 SPPF 位于 P4，步长 2 的 RepViTBlock 采用深度卷积、SE、点卷积和残差通道混合。[RepViT 官方模块实现](https://github.com/THU-MIG/RepViT/blob/main/model/repvit.py)

服务器入口为 `python server/run_thesis_ablation.py --suite repvit-thesis-p2-dut`，沿用两张空闲 GPU、总 batch 32、100 轮及 DUT 独立测试。

### RepViT-Drone 检测尺度消融

`python server/run_thesis_ablation.py --suite repvit-scales-dut` 在 DUT 上对比首次重建结构 `repvit` 和 `repvit-no-p5`、`repvit-no-p4`、`repvit-no-p3`。每个候选去掉对应尺度的 AFCA 和预测分支，保留完整的骨干和颈部计算图，P5 特征仍可参与自顶向下融合。保留的预测分支沿用三尺度组的通道宽度和初始化，损失及解码使用实际剩余的检测步长，输入继续按 32 像素对齐。

四组均从头训练 100 轮，种子 0，输入 640，训练 batch 32。各自使用 `best.pt` 完成 batch 1 的独立 DUT 测试。结果写入 `server-logs/dut-repvit-scale-test-map.csv`，差值以本轮三尺度组为参照。毕设表 3.5 的对比基线是 YOLOv11-N。

### P3 下采样与上采样对照

`python server/run_thesis_ablation.py --suite hhfnet-p3-sampling-dut` 在 DUT 上训练参照 `hhfnet-neck-only`、骨干单改 `hhfnet-p3-repdown`、颈部单改 `hhfnet-p3-bilinear` 和组合 `hhfnet-p3-repdown-bilinear`。这是围绕毕设基础结构的两项重建假设。骨干第 3 层沿用参照的 3×3、步长 2 卷积和 BN，训练时并联 1×1、步长 2 卷积和独立 BN，新增 BN 的缩放初值为零。推理时两路折叠进一个 3×3 卷积。颈部只将第 14 层 P4→P3 的两倍最近邻插值换为双线性插值（`align_corners=False`），之后沿用原来的拼接、轻量融合和检测头。

四组采用种子 0，从头训练 100 轮，各自使用验证集选出的 `best.pt` 独立测试。待测的每个训练或测试阶段各申请一张空闲 GPU，启动时四张卡都忙也可以排队。指定 `--priority-plan 上一轮目录/server-logs/plan.json` 可优先让上一轮固定卡任务收尾。每组实际使用的训练卡和测试卡记入各自状态文件，四组完成后在 `server-logs/dut-base-test-map.csv` 比较 DUT 的 mAP50 和 mAP50–95。

### 通用训练参数

表 3-1 的默认设置为 640×640、100 轮、批量 32、SGD、初始学习率 0.01、动量 0.937、权重衰减 0.0005、平移 0.1、缩放 0.5、左右翻转概率 1.0。验证 NMS IoU 为 0.7。三个模型默认随机初始化，训练种子为 0。精简稿未明确预训练权重及学习率调度的全部设置，当前调度沿用固定版本的 Ultralytics。以下单卡命令使用批量 4 和 FP32，与启动检查采用同一配置。运行对照实验时应记录实际批量、精度模式与硬件。

新训练默认启用 Ultralytics 的早停，验证集评分连续 20 轮未刷新最佳值时提前结束。用 `--patience` 调整等待轮数，`--patience 0` 可按固定轮数运行。续训沿用检查点内的设置，也可显式传入 `--patience` 覆盖。做模型对照时，各模型应采用同一早停设置，并记录实际结束轮次。

```powershell
python -X utf8 -m uavdet.experiment train --dataset dut --model hhfnet --device 0 --batch 4 --no-amp --name dut-hhfnet
python -X utf8 -m uavdet.experiment eval --dataset dut --weights runs/dut-hhfnet/weights/best.pt --device 0 --name dut-hhfnet-test
```

将 `dut` 替换为 `detfly` 即可使用 Det-Fly，并相应修改运行名和权重路径。三个主模型的参数为 `baseline`、`repvit`、`hhfnet`。CPU 可用 `--device cpu`。重复使用同名运行目录时 Ultralytics 会自动追加编号，以终端输出的实际权重目录为准。中断后可用 `train --resume runs/实际运行目录/weights/last.pt --device 0`，设置 `--save-period 1` 额外保存每轮检查点。

- 核对表 3-5 的第一步时，可在同一个重建的 RepViT 骨干上做颈部对照。`repvit-backbone-yolo11neck` 使用 YOLO11n 的四个 C3k2 融合块（最后的 P5 使用 C3k）和两处普通步长 2 卷积；`repvit-backbone` 使用原重建版的四个“1×1 卷积 + RepViTBlock”融合块和两处可分离下采样。两者有相同的七个骨干 RepViTBlock、三层检测特征宽度 48/80/128、拼接路径和检测头，均关闭独立的 DownSampler 通道门控、RIC 和 AFCA。这组实验比较整个颈部的两种实现，单独归因到融合块或下采样需要进一步拆分。带 YOLO11n 颈部的版本是诊断用对照，论文图 3-2 的具体层配置仍待核实。
- 原重建系列从 `repvit-backbone` 起步，按 `repvit-downsample`、`repvit-ric`、`repvit` 的顺序累加通道重标定、RIC、AFCA；已有权重继续使用原模型名。运行上述对照时，把同一条训练命令中的 `--model` 分别设为两个选项，使用各自的运行名，并保持数据、初始化、种子、早停和批量一致。
- HHFNet 表 4-3 的消融选项为 `hhfnet-core`、`hhfnet-csf`、`hhfnet-prfa`、`hhfnet`，对应紧凑结构、单独加入 CSF、单独加入 PRFA、同时加入。
- 默认 `--augment thesis`。大创材料的 HSV、Mosaic 和 MixUp 可分别通过 `--augment hsv`、`--augment mosaic`、`--augment mixup` 检查。已有仿真图像及 YOLO 框时，可用 `python -m uavdet.mix_data --real-data datasets/dut/dataset.yaml --synthetic-images 'D:/datasets/synthetic/images' --output datasets/dut-mixed.yaml` 生成混合训练配置。

## 评估与融合

`eval` 默认使用测试集，并输出 `metrics.json`。其中包括 P、R、mAP50、mAP50-95、时延、FPS、参数量与实际检查点体积。用 `--split val` 切换到验证集。训练并取得三种模型权重后，可以在同一数据配置上比较单模型、WBF 和 SBF。

```powershell
$weights = @(
    'runs/dut-baseline/weights/best.pt'
    'runs/dut-repvit/weights/best.pt'
    'runs/dut-hhfnet/weights/best.pt'
)
python -m uavdet.fusion --data datasets/dut/dataset.yaml --weights @weights --device 0 --output runs/dut-fusion.csv
python -m uavdet.demo --source 'D:/datasets/sample.jpg' --weights @weights --method sbf --device 0 --output runs/dut-demo
```

融合 IoU 默认 0.55。SBF 保留获得严格多数模型支持的框簇。演示入口支持本地图片和录像，可保存标注媒体和逐帧结果。

## 复现范围

精简稿省略了完整层级配置和部分图公式。两个改进模型据文中模块与结构描述重建，通道数、层深和模块细节以 `uavdet/models.py` 为准。系统部分覆盖离线图像、录像、融合评估及结果归档。原图形界面、实时任务调度和仿真场景还需要原项目的工程资料。本次验证启动流程，正式精度、速度和模型大小以之后使用训练权重的评估为准。
