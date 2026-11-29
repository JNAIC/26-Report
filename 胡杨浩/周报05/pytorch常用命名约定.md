# PyTorch 工程实践常用命名约定
> 用于快速理解他人代码中标识符的角色。命名是社区隐性约定，最终以代码实际用法为准。
---
## 一、数据/张量相关
| 命名模式 | 含义 |
|---|---|
| `x`, `inputs`, `batch` | 模型的输入张量 |
| `y`, `targets`, `labels` | 标签/目标值 |
| `logits` | 模型最后一层**未经过 softmax** 的原始输出 |
| `probs`, `preds` | 经过 softmax/sigmoid 后的概率或最终预测 |
| `loss` | 损失值（标量张量） |
| `outputs`, `out` | 模型输出（可能是 tuple 或 dict） |
| `feat`, `features`, `h` | 中间特征/隐状态 |
| `mask`, `attention_mask` | 掩码张量，用于忽略 padding 或未来 token |
| `img`, `images`, `imgs` | 图像张量 |
| `ids`, `input_ids` | token ID 序列（NLP） |
| `emb`, `embeddings` | 嵌入向量 |
**形状约定**：`B` = batch size，`C` = 通道数，`H/W` = 高/宽，`L` = 序列长度，`D` = 特征维度。所以 `x: [B, C, H, W]` 一眼可知是图像 batch。
---
## 二、模型/层相关
| 命名模式 | 含义 |
|---|---|
| `model`, `net` | 整个模型 |
| `backbone` | 特征提取主干（如 ResNet 的前几层） |
| `head` | 接在 backbone 后的任务头（分类头/检测头） |
| `encoder`, `decoder` | 编码器/解码器 |
| `layer`, `block`, `module` | 网络层/模块 |
| `fc`, `linear` | 全连接层 |
| `conv`, `conv1`, `conv2` | 卷积层 |
| `bn`, `norm` | 归一化层（BatchNorm/LayerNorm） |
| `drop`, `dropout` | Dropout 层 |
| `attn`, `attention` | 注意力模块 |
| `criterion`, `loss_fn` | 损失函数对象 |
| `c`, `cfg`, `config` | 配置对象/字典 |
**后缀约定**：`_list`、`_layers` 表示多个同类模块的容器（如 `nn.ModuleList`）。
---
## 三、训练流程相关
| 命名模式 | 含义 |
|---|---|
| `optimizer`, `optim` | 优化器 |
| `scheduler`, `lr_scheduler` | 学习率调度器 |
| `lr` | 学习率 |
| `epoch`, `ep` | 训练轮次 |
| `step`, `global_step`, `iter` | 迭代步数 |
| `dataloader`, `loader`, `train_loader` | 数据加载器 |
| `dataset`, `train_set` | 数据集 |
| `writer` | TensorBoard 的 `SummaryWriter` |
| `ckpt`, `checkpoint` | 模型检查点 |
| `state_dict` | PyTorch 的参数字典 |
| `device` | `cuda` 或 `cpu` |
| `amp`, `scaler` | 混合精度相关 |
**前缀约定**：`train_`、`val_`、`test_` 区分数据集/加载器/指标所属阶段，如 `train_loss`、`val_acc`。
---
## 四、函数/方法命名
| 命名模式 | 含义 |
|---|---|
| `forward` | 前向传播（PyTorch 固定） |
| `train_step`, `training_step` | 单步训练逻辑 |
| `val_step`, `evaluate` | 验证逻辑 |
| `configure_optimizers` | 配置优化器（Lightning 风格） |
| `build_*`, `create_*`, `make_*` | 工厂函数，构造对象 |
| `get_*` | 获取某物 |
| `load_*`, `save_*` | 加载/保存 |
| `_private_method` | 下划线开头表示内部使用 |
| `__init__`, `__call__` | 特殊方法 |
---
## 五、配置/超参数相关
| 命名模式 | 含义 |
|---|---|
| `args`, `opt`, `options` | 命令行参数（argparse 的 Namespace） |
| `hparams`, `hyperparams` | 超参数字典 |
| `cfg`, `config`, `conf` | 配置对象 |
| `kwargs`, `**kw` | 关键字参数 |
| `*_size`, `*_dim` | 尺寸/维度 |
| `num_*`, `n_*` | 数量（如 `num_layers`, `n_heads`） |
| `*_rate`, `*_ratio` | 比率（如 `dropout_rate`） |
---
## 六、几个容易误解的点
1. **`logits` vs `probs`**：很多代码里 `outputs` 其实是 logits，别默认它是概率。看有没有接 `softmax`/`CrossEntropyLoss` 就能判断。
2. **`x` 在循环里被复用**：同一个 `x` 可能在不同阶段代表不同张量，注意看赋值。
3. **`h` 不一定是 hidden**：在图像代码里可能是 height，在 RNN 里是 hidden state，靠上下文判断。
4. **单字母变量**：`b` 可能是 batch、box、bias；`p` 可能是 prob、parameter、path。**看它怎么被使用**比看名字更可靠。
5. **`self.xxx` 是持久状态**：定义在 `__init__` 里的 `self.xxx` 是模块属性（层、缓冲区），而 `forward` 里的局部变量是临时的。
---
## 七、实用阅读技巧
- **先看 `__init__`**：它告诉你这个类持有哪些层和状态，是理解模块的钥匙。
- **再看 `forward` 的输入输出注解**：类型提示和形状注释（如 `# [B, C, H, W]`）是最直接的线索。
- **搜索 `self.` 的出现**：列出所有模块属性，基本就勾勒出类的结构。
- **关注 `_` 前缀**：`_xxx` 是内部实现细节，可以先跳过。
- **结合 `transforms`、`tokenizer`、`writer` 等**：这些命名都是社区高度统一的，记住一个就能迁移到很多项目。
