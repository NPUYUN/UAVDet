# UAVDet 服务器上传与运行说明

依据 2026-11-27 的 server_inventory.md：Ubuntu 24.04、4×RTX 3090 24GB、94GiB 内存。服务器 Python/PyTorch、网络和账号配额尚未现场验证。本次仅准备本地上传材料，没有登录服务器或启动正式训练。

## 1. 上传材料

本次仅在本地生成 server_upload/UAVDet-server.zip，不连接服务器、不上传。以后部署时，只需传输这一个 ZIP，包内直接包含 reproduction/ 工程、两套数据及 manifest.json。

| 文件 | 内容 |
| --- | --- |
| reproduction/uavdet/ | 全部源码 |
| reproduction/server/ | 依赖文件、本指南、数据检查与六组启动检查脚本 |
| reproduction/datasets/dut/ | YOLO 图像和标注、官方检测划分、配置、划分清单与转换统计 |
| reproduction/datasets/detfly/ | YOLO 图像和标注、本地固定划分、配置、划分清单与转换统计 |
| manifest.json | 包内材料统计和打包范围 |

两套数据正文共约 18.9GiB。ZIP 中 JPG 保留原压缩内容，源码和文本使用 DEFLATE 压缩；图像是独立文件，解包后不依赖本机硬链接或原始数据目录。排除 Windows 路径缓存，服务器会重新生成缓存。生成后在本地完整读取 ZIP 并校验 CRC。

当前复现只使用 DUT 与 Det-Fly，不必上传 Anti2、Anti-MUAV15、DUT 跟踪包、原始 XML/ZIP 的重复副本、Windows Python 环境或已有下载缓存。无需预训练权重：当前三个模型默认随机初始化；正式训练后生成 best.pt/last.pt。原始论文和毕设精简.md 可以另行上传用于阅读，但运行不依赖这些文档。

## 2. 存放位置和上传

建议新建 ~/uavdet-upload 存包，~/uavdet-work 存解包工程。二者均位于主目录；根据 inventory，它与 /data 是不同分区。~/Data 指向使用率已达 96% 的 /data，暂不默认选用。先检查实际空间和账号配额，预留至少 70GiB（包与解包约 38GiB，另留环境、缓存和输出空间），全实验长期保存检查点还需要更多空间。

先手动连接，在服务器运行：

```bash
df -h "$HOME"
quota -s  # 若系统无此命令，可略过，但仍需确认个人存储限制
mkdir -p ~/uavdet-upload ~/uavdet-work
```

以上及下文服务器命令仅供未来部署参考，本次不执行。需要部署时，只需将 UAVDet-server.zip 放到 ~/uavdet-upload/；大文件可使用支持续传的 SFTP 客户端。

## 3. 建立独立环境

在服务器 Bash 中运行，不改动 /opt/conda 的 base 环境：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda create -p "$HOME/.conda/envs/uavdet" python=3.10 pip -y
conda activate "$HOME/.conda/envs/uavdet"
cd ~/uavdet-upload
python -m zipfile -t UAVDet-server.zip
python -m zipfile -e UAVDet-server.zip "$HOME/uavdet-work"
cd ~/uavdet-work/reproduction
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r server/requirements-server.txt
python -m pip check
```

这是为 RTX 3090 准备的稳定版候选环境，服务器实际兼容性由下节检查确认，不宣称已验证。PyTorch 官方提供上述 2.6.0/0.21.0 CUDA 12.4 安装组合：https://pytorch.org/get-started/previous-versions/ 。inventory 中 nvidia-smi 的 CUDA 13.2 是驱动能力信息，不能据此直接安装一个 CUDA 13.2 环境。本项目没有自定义 CUDA 扩展，按官方 PyTorch wheel 路线安装即可。

以上安装需要服务器联网；本包不含 Linux 离线依赖 wheel。若服务器不能访问 Conda/PyPI/PyTorch 下载站，需要再准备 Linux x86_64、Python 3.10 的匹配离线包，本机 Windows 环境不能直接复制过去。若 import cv2 报缺少 libGL.so.1，请让管理员提供 libgl1/libglib2.0-0 系统库后再继续。

## 4. 先检查训练和测试启动

```bash
cd ~/uavdet-work/reproduction
nvidia-smi
DEVICE=0 CHECK_BATCH=32 WORKERS=8 bash server/check_all.sh
```

执行前根据服务器使用约定选择可用单卡，用 DEVICE 指定编号。脚本检查两套数据逐图的图像与标签配对及样本数量，自动将上传副本 dataset.yaml 中的 Windows 根路径改为服务器实际绝对路径；原转换统计保留用于溯源。随后依次检查 baseline、repvit、hhfnet 在两套数据上的六种组合。

每种组合会读取真实训练批次、计算损失和反向梯度，用临时检查点在两张真实测试图像上执行评估；执行 0 次优化器更新。终端出现六条 Startup check 且 optimizer_steps 为 0、脚本无报错退出，才表示服务器上的六组启动流程通过。日志和环境快照保存在 server-logs/。这不等于完成正式训练或验证论文精度。

服务器检查与训练均通过 CUDA_VISIBLE_DEVICES 只暴露一张物理卡，程序内固定 --device 0；DEVICE/GPU 只接受单个非负整数，拒绝多卡列表。默认 batch=32、workers=8、启用 AMP，减少数据等待及计算开销。是否容纳以实际显存为准，显存不足时将各组 BATCH/CHECK_BATCH 统一设为 16 或 8。原本本机检查为 batch=4、FP32、workers=0，新增服务器配置尚待现场检查和测速，不承诺固定加速倍数。

AMP 的 Ultralytics 自检可能首次下载 yolo11n.pt；它仅用于 AMP 检查，三个实验模型仍按原设置随机初始化。若服务器不能联网或 AMP 自检失败，需先解决权重获取或改用 --no-amp 检查，再决定正式训练精度模式。当前不默认开启 RAM/磁盘图像缓存：先核对实际可用内存、磁盘及数据加载速度，避免缓存占满共享资源。保持确定性设置和论文优化器参数，后续以实际吞吐选择 workers=4/8/12。

## 5. 正式训练与测试（当前不执行）

以下命令留待启动检查通过、确认要训练时使用：

```bash
GPU=0 BATCH=32 WORKERS=8 bash server/train_single.sh dut hhfnet
CUDA_VISIBLE_DEVICES=0 python -u -m uavdet.experiment eval --dataset dut --weights runs/dut-hhfnet-single/weights/best.pt --device 0 --name dut-hhfnet-test
```

替换 dataset=dut/detfly、model=baseline/repvit/hhfnet 并使用各自唯一的 name，即可运行六组实验。断开 SSH 会影响前台训练，正式长任务应放在服务器允许的 tmux 或调度系统中运行。各组统一 batch、精度模式、早停和种子，并记录实际结果目录；重名时框架会自动追加编号。

当前源码早停仍是 patience=20，这是此前本地设定，并非 Ultralytics 官方默认 100；本次打包不修改训练策略。若要采用官方等待轮数，显式传 --patience 100。100 个最大 epoch 与 patience=100 一起使用时，通常不会在第 100 轮之前触发“连续 100 轮无提升”的早停。

精简稿缺少完整模型配置和部分公式，当前两个改进模型是依照文字重建的实现。Det-Fly 保留现有种子 42、子目录内连续区段的 7:2:1 划分，不是已获得原论文逐图清单；相邻区段可能含同一录像内容。上传包保持本机划分，避免服务器重新转换造成实验口径变化。
