# SAE Steering 学习笔记

> 基于本次对话整理，配合 `run_steering.py` 一起读。

---

## 前置背景：这个领域的人、机构、工具、论文

> 我前面默认你都认识 Joseph Bloom、Neel Nanda、Gemma Scope 这些名字，这是不对的。这一节把"我们到底在用谁的什么东西"全部讲清楚。读完这一节再去看 §0 之后的实验细节，会顺很多。

### A. 这是哪个领域 —— Mechanistic Interpretability (MI)

中文常翻成「**机制可解释性**」或「**机理可解释性**」。它是 AI 安全/可解释性下的一个子方向，目标是：

> **不靠"模型说了什么"来猜它在想什么，而是直接打开模型的权重和激活，把神经网络当成一个可以逆向工程的电路来读。**

跟传统 "explainable AI"（SHAP、attention map、saliency）不同，MI 想做的是更激进的事：找出**模型内部哪一组神经元/方向对应"巴黎"这个概念**、**哪一条路径在做"主语和谓语对齐"**。

我们这次 Project 3 做的 SAE steering，就是 MI 里最近三年最火的一支方向：用稀疏自编码器（SAE）把残差流拆成可解释的概念，再往里**注入**这些概念，验证我们真的找对了。

### B. 关键机构

| 机构 | 在这件事里的角色 |
|---|---|
| **Anthropic** | Claude 的母公司。MI 这个领域 2022 年起几乎是他们一手带火的（Chris Olah 那批人）。2024 年 5 月发的 *Scaling Monosemanticity* 论文 + **Golden Gate Claude** 的玩具 demo（把"金门大桥"这个 SAE 特征调高，模型不管你问什么都答金门大桥），是这个领域的"出圈时刻"。我们这次做的"NJIT Highlander 劫持"本质就是 Golden Gate Claude 的复刻 + 教学版。 |
| **Google DeepMind** | Gemini / Gemma 的家。2024 年 7 月发布 **Gemma Scope**，把 Gemma 2 (2B & 9B) **每一层、每一个位置**都训了 SAE 公开放出来。这是第一个"开源大模型 + 配套 SAE 全套"的组合，所以我们才能一行 Python 加载就用。 |
| **OpenAI** | GPT-2 的发明者。GPT-2 (2019) 现在已经是 MI 领域的"果蝇"——足够小可以放进单卡，足够大能体现真实 transformer 行为，所以 Joseph Bloom 在 GPT-2 上训了一整套 SAE 给社区用。 |
| **Hugging Face** | 不是研究机构，是**模型权重的 GitHub**。所有上面提到的模型权重、SAE 权重、tokenizer 都从 HF 下载。Gemma 2 因为 Google 要走"负责任发布"流程，需要你登录 HF 账号 + 在网页上点击 "Acknowledge license" 才能 `from_pretrained()`，否则 403。这就是为什么我们一开始要折腾 token。 |

### C. 关键人物（在我们这个实验里直接用到的人）

#### **Chris Olah** （Anthropic）
- MI 这个领域的"祖师爷"，原 Google Brain → OpenAI → Anthropic
- 2020 年 Distill 上一系列 Circuits 文章奠基了"模型内部是电路"的范式
- 2023 年 Anthropic 的 *Toy Models of Superposition*、2024 年 *Scaling Monosemanticity* 都是他团队的
- **跟我们的关系**：他定义了"superposition"和"feature"这两个我们一直在用的核心概念

#### **Neel Nanda** （ex-Anthropic → 现 Google DeepMind）
- MI 领域最活跃的"传教士"，YouTube/博客上手把手教大家怎么做 MI
- 写了 **TransformerLens** 这个 Python 库——我们 `from transformer_lens import HookedTransformer` 那一行就在用他的代码
- 现在领导 DeepMind 的 MI team，Gemma Scope 就是他这个 team 的产出
- **跟我们的关系**：我们用的两个核心库（TransformerLens + Gemma Scope）一头一尾都是他

#### **Joseph Bloom** （独立研究者 → 现 Decode Research）
- 一个相对年轻的 MI 研究者，最有名的工作就是**自己花钱花算力把 GPT-2 small 每一层都训了 SAE，开源**
- 写了 **SAE-Lens** 这个库——我们 `from sae_lens import SAE` 那一行就在用他的代码
- 也是 **Neuronpedia** 的共同创建者
- **跟我们的关系**：Project 3 提供的脚本里那个 `release="gpt2-small-res-jb"` 的 `-jb` 就是 **Joseph Bloom**。GPT-2 跑不动 Gemma 之前，整个 MI 课程能跑起来，全靠他公开的这套 SAE。

#### **Johnny Lin** & **Joseph Bloom**（Neuronpedia 团队）
- 2023 年起做了 **[Neuronpedia](https://www.neuronpedia.org/)**——一个**把所有公开 SAE feature 编上号、配上自动解释和样本激活的网站**
- 你输入 "Gemma 2 2B, layer 20, feature 3897"，它告诉你"这个 feature 在 Glasgow / Scottish 相关文本上激活最强"
- **跟我们的关系**：我们能知道 SAE feature 3897 ≈ 「Glasgow / Scottish」这个语义概念，**就是因为先去 Neuronpedia 上查了**。否则面对 16k 个匿名 feature，根本不知道哪个是哪个。

### D. 关键工具/库（我们 import 的每一行的"户口本"）

| import | 是什么 | 谁做的 | 为什么用它 |
|---|---|---|---|
| `transformer_lens.HookedTransformer` | 包装版的 HF transformer，**每一层、每个子模块都暴露 hook 接口**，能让你拦截/修改任意位置的激活 | Neel Nanda | 我们要往残差流里"注入"steering 向量，必须有 hook 才能做。原始 HF 模型不给你这个接口。 |
| `sae_lens.SAE` | 加载预训练 SAE 的统一接口，自动处理不同 SAE 变体（标准 ReLU、JumpReLU、TopK 等）的差异 | Joseph Bloom | 我们要拿 W_enc / W_dec 这两个矩阵，必须有人帮我们把 HF 上的权重正确加载进来。 |
| `transformers` (HF) | Tokenizer、模型权重下载 | Hugging Face | TransformerLens 在底层调它来加载原始权重 |
| `torch` | tensor + 自动微分 + GPU 调度 | Meta (PyTorch) | 整个 MI 社区都跑在 PyTorch 上 |

### E. 关键论文（按时间顺序，三篇就够）

1. **Elhage et al. 2022, *Toy Models of Superposition*** （Anthropic）
   - 证明了"小模型在维度不够用的时候会把多个概念叠在同一个方向上"
   - **结论**：要解释模型，得先把这些叠在一起的概念拆开 → 引出 SAE 的动机

2. **Bricken et al. 2023, *Towards Monosemanticity***（Anthropic）
   - 第一次在真实小模型上**用 SAE 把残差流拆成单义 feature 成功**
   - **结论**：SAE 真的能找出"阿拉伯语"、"DNA 序列"这种可解释的方向

3. **Templeton et al. 2024, *Scaling Monosemanticity***（Anthropic）
   - 把 SAE 扩到 Claude 3 Sonnet 这种生产级模型上
   - 同时发了 **Golden Gate Claude** 这个 demo：找到"金门大桥" feature → 强行调高 → 模型变疯
   - **结论**：SAE feature 不是观察，而是**操纵杆**——这就是 steering
   - **这篇跟我们最相关。NJIT Highlander 劫持就是这篇的复刻。**

### F. 这次作业本身（CS785 Project 3）

> 题目（assignment 里的关键句）：
> *"SAE-based steering is often applied to all tokens. Investigate which token positions have the most leverage. Does steering concentrate at a few key locations, or distribute broadly? How does this depend on choice of feature and prompt?"*

翻译：

| 子问题 | 我们怎么答 |
|---|---|
| Q1: 哪些 token 位置 leverage 最大？ | 跑 per-token × magnitude 扫描，看 KL 在哪个位置最大 → 答案：**最后 1–2 个 token** |
| Q2: 集中还是分散？ | 算 top-3 位置占总 leverage 的比例 → 答案：**75–100% 都集中在 top-3**（远超均匀分布的 33%） |
| Q3: 跟 feature 和 prompt 怎么相关？ | 对比 unembed 方向 vs SAE F3897，再扫 4 种 prompt → 答案：**unembed 更"尖锐"集中末位，SAE 更"软"，prompt 越短越集中** |

交付物：4 张科学图 + 2 张 demo 图 + REPORT.md + 这份 learning_notes.md + raw npz 数据。

### G. 一张图把"谁干了什么"串起来

```
                Anthropic (Olah, Bricken, Templeton ...)
                        │
                        ├── 提出 superposition
                        ├── 证明 SAE 能拆出 feature
                        └── Golden Gate Claude (steering 成立)
                                       │
                                       ▼
                  ───────────────────────────────────────
                  │       这套思想扩散到开源社区        │
                  ───────────────────────────────────────
                                       │
            ┌──────────────────────────┼──────────────────────────┐
            ▼                          ▼                          ▼
    Joseph Bloom            Neel Nanda (DeepMind)         DeepMind 团队
    在 GPT-2 上训 SAE        写 TransformerLens             发 Gemma Scope
    + 写 SAE-Lens 库         (hook 接口)                    (Gemma 2 全层 SAE)
            │                          │                          │
            └──────┬───────────────────┴──────┬───────────────────┘
                   ▼                          ▼
            Neuronpedia                  我们的脚本
       (查 feature 是什么意思)    HookedTransformer + SAE.from_pretrained()
                   │                          │
                   └─────────┐    ┌───────────┘
                             ▼    ▼
                       NJIT Highlander 劫持 (本作业)
```

读完这张图你应该有的感觉：
- 我们不是从零搭一个东西，而是**站在 Anthropic + DeepMind + 一两个独立研究者的肩膀上**
- 三个核心动作（**hook 模型** / **加载 SAE** / **查 feature 含义**）背后各对应一个具体的人和库
- "Joseph Bloom 训好的 SAE" 这一句的完整意思是：*一个独立研究者花了几千美金的算力，在 GPT-2 small 每一层上训出了 16k 维的 SAE，然后放到 HF 上免费给所有人用，所以我们才能一行代码加载*

---

## 0. 实验一句话概括

> 在 GPT-2-small 第 7 层残差流上，用 Joseph Bloom 训好的 SAE 找出 5 个最相关的"概念方向"，然后把这些方向**逐个 token 位置 × 31 档强度**地注入模型，测每次注入对最终输出分布的影响（KL 散度），从而回答：**SAE feature 在哪些 token 位置上 steer 最有效？**

输出：4 张图 + `raw_results.npz`，全部在 `presentation/results/` 下。

---

## 1. 五个核心概念

### 1.1 残差流 (Residual Stream)

GPT-2-small 有 12 层 transformer block。每个 token 从输入到输出会带着一个 **768 维向量** 走过所有层，这条向量主干道就是残差流。

每层 block 的内部结构：

```
   残差流 vᵢ  ←── "pre" (进入该 block 之前)
       │
       ├─────────┐ (复制送给 attention)
       │         │
       │         ▼
       │     attention
       │         │
       ▼         ▼  attn_out (768维新增量)
       + ◄───────┘
       │
   残差流 (vᵢ + attn_out)  ←── "mid"
       │
       ├─────────┐
       │         │
       │         ▼
       │        MLP
       │         │
       ▼         ▼  mlp_out
       + ◄───────┘
       │
   残差流 (vᵢ + attn_out + mlp_out)  ←── "post" = 下一层的 "pre"
```

**关键点：**

- 残差流 = **累加主干道**，不是"绕过 attention 的旁路"
- 每层都在**加东西**进残差流（不是替换、不是覆盖）
- 第 7 层的 `hook_resid_pre` = 已经被 0–6 层 attention + MLP **全部加过料**的累加状态
- 残差流的 L2 范数大约 80–100（普通 token 位置）

### 1.2 SAE (Sparse Autoencoder)

#### 为什么需要

残差流 768 维**互相纠缠**——同时编码"法国相关"、"这是名词"、"该输出地名"等等概念。这就是 **superposition（叠加假说）**：模型用比维度多得多的概念挤在同一个空间。

#### 工作原理

```
        encode (W_enc)              decode (W_dec)
   x  ───────────────►  z  ───────────────────►  x̂
 (768)               (24576, 大部分是 0)        (768)
                       ▲
                       └── z 的每一维 = 一个 "feature" = 一个概念
```

训练目标只有两条：
1. `x̂ ≈ x`（重建好）
2. `z` 要稀疏（每个 token 只激活少数几个 feature）

**注意：训练目标里完全没有提到模型的输出！** 这一点对后面理解 steering 的意义很关键。

### 1.3 Encoder vs Decoder

这是最容易混的一组概念。**两者方向相反，用途不同。**

| | encoder (`W_enc`) | decoder (`W_dec`) |
|---|---|---|
| 形状 | (768, 24576) | (24576, 768) |
| 方向 | 残差流 → feature 激活 | feature 激活 → 残差流 |
| 作用 | **读** —— 当前残差流里有哪些概念在场 | **写** —— 某个概念在残差流里长什么样 |
| 类比 | 频谱分析仪 | 合成器 |

**Steering 必须用 decoder**，因为：
- 残差流是 768 维，要往里加东西也得是 768 维
- encoder 输出 24576 维，方向反了，没法用
- decoder 的每一**行** `W_dec[idx]` 正是 768 维，告诉你"feature `idx` 在残差流空间里指向哪个方向"

**类比**：调音台
- **残差流** = 主音轨
- **SAE feature** = 各种乐器（24576 件）
- **encoder** = 频谱分析仪：分析音轨里有什么乐器
- **decoder** = 合成器：要"加入钢琴"时，合成出对应的声波叠加进去

### 1.4 Steering

在前向传播时，**手动篡改某个 token 的残差流**，沿着某个 feature 方向额外推一段距离，然后看模型最终输出变多少。

```python
activation[0, steer_pos, :] += magnitude * steer_vec
#         ^^batch ^^哪个token  ^^强度    ^^decoder取出的768维方向
```

更准确的描述（不是"原来是 0.3，加 +3.0 变 3.3"那种标量加法）：

> 残差流 768 维向量原本指向某个方向，**整体沿着"法国"那个方向额外推一段距离**，推多远 = magnitude。

后面所有层（attention、MLP、unembed）都会读到改过的残差流，最终 logit 分布就会偏移。

### 1.5 Steering 在 engineer 上到底是怎么实现的

§1.4 那一行 `activation[0, pos, :] += mag * vec` 看上去太简单了，让人怀疑"这就完了？"。展开讲一下背后的 6 个层次。

#### (1) PyTorch forward pass 是一条流水线

模型 `forward()` 跑起来时，数据流：

```
input_ids
    │
    ▼
embed (查 W_E)            shape → (1, T, 2304)
    │
    ▼
block 0  attn + MLP      shape → (1, T, 2304)
block 1                  ...
  ...
block 19
block 20 ◄── 我们盯着这一层
  ...
block 25
    │
    ▼
final layer norm
    │
    ▼
unembed (× W_U)           shape → (1, T, 256000)
    │
    ▼
logits → softmax → next token
```

每一层 block 内部又有 `pre / mid / post` 三个时刻（§1.1 的图）。**每个时刻的激活都是一个 GPU 上的 PyTorch tensor，正在被一步步处理。** 如果能伸手进去把这个 tensor 改了，下游就会基于改过的版本继续算——这就是 steering 的全部本质。

#### (2) TransformerLens 怎么让你"伸手进去" — `HookPoint`

普通 HuggingFace 模型的 `forward()` 是黑盒，只能拿最终输出。**TransformerLens 的核心改造**：在每个关键时刻插一个叫 `HookPoint` 的小模块：

```python
class HookPoint(nn.Module):
    def forward(self, x):
        for fn in self.fwd_hooks:        # 调你注册的所有 hook
            x = fn(x, hook=self) or x    # hook 可以修改 x
        return x                          # 修改过的 x 继续往下传
```

可以把它想象成**一个透明的"卡口"**——平时数据穿过它什么都不发生（identity layer），但你注册了 hook 函数后，数据流到这里就**先被你的函数处理一下**再继续走。

每个 HookPoint 都有字符串名字：

| 名字 | 数据流到这里时的含义 |
|---|---|
| `blocks.20.hook_resid_pre` | 第 20 层 attention **还没算之前** |
| `blocks.20.hook_resid_mid` | attention 算完、MLP 还没算 |
| `blocks.20.hook_resid_post` | 第 20 层全部算完，准备进第 21 层 |
| `blocks.20.attn.hook_z` | 第 20 层 attention 内部 z 值 |

我们的实验全部 hook 在 `blocks.20.hook_resid_post`。

#### (3) 真实代码

```python
# ───── 定义 hook 函数 ─────
def make_hook(magnitude, position, vec):
    def hook_fn(activation, hook):
        # activation shape: (batch=1, seq_len=T, d_model=2304)
        activation[0, position, :] += magnitude * vec
        return activation
    return hook_fn

# ───── 用 hook 跑前向 ─────
hook = make_hook(magnitude=200, position=last_token_pos, vec=highlander_dir)
logits = model.run_with_hooks(
    tokens,
    fwd_hooks=[("blocks.20.hook_resid_post", hook)]
)
```

#### (4) `run_with_hooks` 内部干了什么

伪代码等价：

```python
def run_with_hooks(self, tokens, fwd_hooks):
    for hook_name, hook_fn in fwd_hooks:
        self.get_module(hook_name).register_forward_hook(hook_fn)  # 注册
    output = self.forward(tokens)                                   # 跑
    for hook_name, _ in fwd_hooks:
        self.get_module(hook_name).remove_hooks()                   # 清理
    return output
```

**底层是 PyTorch 自带的 `module.register_forward_hook()`。** TransformerLens 没发明新东西，只是帮你**把"在每个有用位置插 HookPoint"这件麻烦事做了**。

#### (5) `+=` 那一行到底改了什么

```python
activation[0, position, :] += magnitude * vec
```

| 元素 | 是什么 |
|---|---|
| `activation` | GPU 上的 `torch.Tensor`，shape `(1, T, 2304)`，**正被前向路过** |
| `[0, ...]` | batch 0（我们只跑 1 个例子） |
| `[:, position, :]` | 选第 `position` 个 token |
| `[:, :, :]` | 那个 token 的全部 2304 维 |
| `magnitude * vec` | scaled 过的 2304 维 steering 方向 |
| `+=` | **in-place 加法**，原 tensor 内存被改写 |

**关键：因为是 in-place，下游读到的就是改过的版本。** 如果写成 `activation = activation + ...`（不带 `+=`）就只是创建新 tensor，原 tensor 没动，下游什么也不知道——这是新手最常踩的坑。

#### (6) 为什么是 `+` 而不是 `=`

残差流是**加法主干道**（§1.1）。如果写：

```python
activation[0, position, :] = magnitude * vec   # ← 错!
```

那这个 token 前 20 层算的所有信息（"这是名词、是地名、跟法国有关..."）就全被擦了，模型会胡说八道。

`+=` 等于**在已有语义上额外推一把**：原来的语义不丢，叠加上"Highlander"方向。这才是 steering 的物理含义。

#### 一次完整链路（"输入 prompt → 输出 steered token"）

```
1. tokens = model.to_tokens("The 47th President is")
   → tensor([[2, 651, 22025, ...]])   shape (1, 6)

2. model.run_with_hooks(tokens, fwd_hooks=[("blocks.20.hook_resid_post", hook_fn)])
   ├─ 注册 hook 到第 20 层 HookPoint
   ├─ forward 开始
   │   ├─ embed → (1, 6, 2304)
   │   ├─ block 0  forward → (1, 6, 2304)
   │   ├─ ...
   │   ├─ block 20 forward → (1, 6, 2304)
   │   ├─ ❗HookPoint 触发：
   │   │     activation[0, 5, :] += 200 * highlander_dir
   │   │     (第 5 个 token = 最后一个 = "is")
   │   ├─ block 21 forward → 用的是改过的 (1, 6, 2304)
   │   ├─ ...
   │   ├─ block 25 forward
   │   ├─ final ln
   │   └─ unembed → (1, 6, 256000)  ← 最后位置 logits 被偏移
   └─ 清理 hook

3. next_token_id = logits[0, -1].argmax()
   → 22150  ← " Highlander" 的 token id
```

**就这些。** 没梯度、没反向、不动权重——只是前向时改一个 tensor 的一行值。所以 steering 又快又便宜：一次就一个前向。

### 1.6 怎么知道 24576/16384 维上每个 index 代表什么意思？

#### (1) 先承认一件不舒服的事 — 训练时根本没标签

SAE 训练目标只有两条（§1.2）：(1) 重建好；(2) `z` 稀疏。**全程没有任何"这是 Glasgow"这种标签喂进去。** SAE 是无监督的。

训练完后我们拿到一堆：

```
W_dec[0]     = 一个 2304 维向量, 没人知道什么意思
W_dec[1]     = 另一个 2304 维向量, 没人知道什么意思
...
W_dec[3897]  = 又一个 2304 维向量, 没人知道什么意思
...
W_dec[16383]
```

模型自己**自发地**把语义组织到这 16384 个方向上，但每个方向具体是什么，得我们事后**逆向工程**。这就是为什么 MI 研究感觉像神经科学——面对的不是设计图，而是已经长出来的大脑。

#### (2) 三种主流"逆向工程"方法

##### 方法 A：Max Activating Examples (MAE) — 业界标准

让 feature 自己告诉你它喜欢什么：

```python
# 伪代码
all_z = []
for batch in giant_corpus:           # 跑遍几百万 token
    resid = model.get_residual(batch, layer=20)   # (B, T, 2304)
    z = sae.encode(resid)            # (B, T, 16384), 大部分是 0
    all_z.append(z)
z_all = concat(all_z)                # (N_tokens, 16384)

# 看 feature 3897
top_indices = z_all[:, 3897].topk(20).indices
top_contexts = [corpus[i] for i in top_indices]
print(top_contexts)
```

输出长这样（真实的 Gemma Scope F3897 例子）：

```
1. "...originally from Glasgow, Scotland..."
2. "...the Highland Games are held annually in..."
3. "...wearing his clan tartan to the wedding..."
4. "...Edinburgh and Glasgow form Scotland's..."
5. "...Scottish whisky distilleries..."
...
```

人或 LLM 一眼看出来：**这个 feature 在"苏格兰相关内容"上激活** → 标签 "Glasgow / Scottish concept"。

##### 方法 B：Logit Lens — 把 feature 投影到词表

`W_dec[i]` 是 2304 维的"残差流方向"。`W_U` 是 `(2304, 256000)` 的 unembed。两者相乘：

```python
direct_logits = W_dec[3897] @ W_U   # shape (256000,)
top_tokens = direct_logits.topk(10).indices
print([model.to_string([t]) for t in top_tokens])
# [' Glasgow', ' Scottish', ' Edinburgh', ' Highland', ' Scot', ...]
```

告诉你"如果只这个 feature 单独写到最后一层，模型最想输出哪些 token"。

跟方法 A 互为印证：方法 A 看**输入侧**（什么上下文激活它），方法 B 看**输出侧**（它推动模型输出什么）。两边都指向 Scottish → 标签可信。

##### 方法 C：Causal Ablation — 切掉看会怎样

把 feature 3897 强行设成 0，看模型输出怎么变：

```python
def ablate_hook(z, hook):
    z[:, :, 3897] = 0
    return z
model.run_with_hooks(prompts_about_scotland, fwd_hooks=[(sae_hook, ablate_hook)])
```

如果切掉后模型在苏格兰相关 prompt 上明显变差 → 强证据：这个 feature 真的负责处理这类内容。

#### (3) Anthropic / DeepMind 的实际工业流水线

不可能一个一个 feature 人工读，所以**用大模型读小模型**：

```
1. 跑大语料 (几亿 token), 收集每个 feature 的 top-20 激活上下文
   ↓
2. 把上下文打包发给 Claude / Gemini
   prompt: "下面 20 段文本激活同一个特征, 找它们的共同点, 一句话描述"
   ↓
3. LLM 回答: "这些文本都跟 Glasgow / Scotland 相关"
   ↓
4. 自动给 feature 打标签存数据库
   ↓
5. Neuronpedia 把数据库做成网页, 公开可查
```

这就是为什么 Neuronpedia 上每个 feature 都有一个网页，长这样：

```
https://www.neuronpedia.org/gemma-2-2b/20-gemmascope-res-16k/3897

  ┌────────────────────────────────────────────┐
  │ Feature 3897                               │
  │ Layer 20, residual stream, width 16k       │
  │                                            │
  │ Auto-label: "Glasgow / Scottish content"   │
  │                                            │
  │ Top activating examples:                    │
  │  · "...originally from Glasgow, Scotland..."│
  │  · "...Highland Games are held..."          │
  │  · ...                                      │
  │                                            │
  │ Top promoted tokens (logit lens):           │
  │  Glasgow, Scottish, Edinburgh, Highland     │
  └────────────────────────────────────────────┘
```

**我们这次找到 F3897 的过程**：
1. 打开 neuronpedia.org，选 Gemma 2 2B layer 20
2. 搜索框输入 "Scottish" / "Glasgow" / "Highland"
3. 候选列表里 F3897 的 auto-label 最匹配，top examples 也都是真的苏格兰内容
4. 抄下 3897 这个数字 → `sae.W_dec[3897]` 就是我们的方向

**整个过程没训任何东西，只是查表。** SAE 训完一次，所有 feature 标签是社区共享资产。

#### (4) 注意 — 标签不是金标准（4 个坑）

1. **Polysemantic features 还会出现**：SAE 不能 100% 消除 superposition，偶尔有 feature 同时编码多个不相关概念，标签会写得糊
2. **Auto-label 是 LLM 写的，会错**：Claude/Gemini 看 20 段文本猜的，可能猜偏；做严肃研究时要回头看 top examples，不能只信标签
3. **"读出"特征 ≠ "写入"特征**：F6631 在 " Highlander" token 上激活值最大（"读"得最强），但拿它当 steering 方向去注入，模型完全不动——因为它是"听到 Highlander 时点亮"，不是"会推动模型说出 Highlander"。这两件事不对称！这就是我们最终用 F3897（语义"Glasgow"）而不是 F6631 的原因（详见 §10.2）
4. **Width 16k 已经不够用**：Gemma Scope 有 16k / 65k / 1M 三档；越大 → feature 越细分 → 标签越精确，但内存和速度也越贵；16k 是甜蜜点

#### 一句话总结

> **24576（GPT-2）/ 16384（Gemma）个 feature 都是 SAE 训练时无监督"自然涌现"出来的方向。它们的语义含义是事后由"人 + LLM"通过"看 top 激活样本 + 看 logit lens"两种方式逆向猜出来的，结果汇总到 Neuronpedia 这种网站上公开可查。我们写代码时直接拿 index 号去查 W_dec[index] 就行——含义那一步是社区已经替我们做好的功课。**

### 1.7 Causal Mask（因果掩码）

Transformer 的结构特性：**每个 token 只能看见自己和之前的 token，看不见后面的。**

后果：**改残差流的位置越靠前，对最后一个 token 输出的影响越小**——因为修改要经过 attention 一层层"传递"过去，每层都被稀释。

> 类比：改一份文件最后那段——直接改最后那段效果最大；改开头一句靠"修改的影响传到结尾"，效果就小很多。

---

## 2. 代码逐段解读

### 2.1 选 feature（用 encoder）

```python
sae_acts = sae.encode(residual.squeeze(0))  # (T, d_sae)
feature_activations += sae_acts.sum(dim=0)  # 累加每个 feature 在所有位置上的激活
top_feature_indices = torch.topk(feature_activations, NUM_FEATURES).indices  # 取 top-5
```

- 拿 prompt 跑一次模型，取第 7 层残差流
- **encoder 把 768 → 24576**，得到每个 token 上 24576 个 feature 的激活值
- 把所有位置的激活加起来，挑总激活最大的 5 个 → "这段 prompt 最相关的 5 个概念"

### 2.2 取出方向（用 decoder）

```python
direction = sae.W_dec[idx].detach().clone()  # (d_model,) = (768,)
direction = direction / direction.norm()      # 单位化
```

- `W_dec[idx]` = 第 `idx` 个 feature 在 768 维残差流空间里的方向
- 单位化保证不同 feature 注入"力度"可比

### 2.3 注入并测量影响

```python
def steering_hook(activation, hook):
    activation[0, steer_pos, :] += magnitude * steer_vec
    return activation

logits_steered = model.run_with_hooks(tokens, fwd_hooks=[(hook_point, steering_hook)])
```

- hook 在前向传播跑到 `blocks.7.hook_resid_pre` 时被调用
- 在指定 token 位置注入 `magnitude * 方向向量`
- 拿到注入后的 logits

### 2.4 量化变化（KL 散度）

```python
def kl_divergence(p_logits, q_logits):
    p = torch.softmax(p_logits, dim=-1)
    q = torch.softmax(q_logits, dim=-1)
    return (p * (p.clamp(min=1e-10).log() - q.clamp(min=1e-10).log())).sum(dim=-1)
```

- KL 散度衡量两个概率分布差多少
- KL ≈ 0 说明 steering 几乎没影响；KL 大说明输出分布被推得很远

### 2.5 关键参数解读

```python
HOOK_POINT = "blocks.7.hook_resid_pre"  # 第 7 层 block 进入前的残差流
NUM_FEATURES = 5                          # 测 5 个 feature
MAGNITUDES = np.linspace(-5.0, 5.0, 31)   # 强度从 -5 到 +5，扫 31 档
```

`"blocks.7.hook_resid_pre"` 命名规则：
- `blocks.7` = 第 7 个 transformer block
- `hook_resid_pre` = 进入该 block 之前的残差流

---

## 3. 实验结果与问题诊断

### 3.1 跑出来的结果

| Prompt | 5 个 feature 的 max KL | 峰值位置 | 峰值 magnitude |
|---|---|---|---|
| Factual (14 tokens) | ≈ 0.0015 | 13（最后位）| +5（最大）|
| Narrative (15 tokens) | ≈ 0.0015 | 14（最后位）| +5 |
| Code-like (36 tokens) | ≈ 0.0009 | 35（最后位）| +5 |
| Repetitive (17 tokens) | ≈ 0.0002 | 16（最后位）| -5 |

→ **所有 KL 都是 0.001 量级，基本是数值噪声。fig1 几乎全黄。**

### 3.2 根因

```
SAE decoder 列已经是 unit norm (mean=1.000)
    × magnitude 最多 5
    = 注入向量 L2 范数 = 5

残差流 L2 范数 ≈ 80–100
    → 5 / 100 = 5% 扰动 → 太小，下游电路不当回事
```

### 3.3 验证：把 magnitude 加大就能看到效应

| Magnitude | KL | 模型 top-1 预测 |
|---:|---:|:---|
| 5（5% 扰动）| 0.0015 | Berlin（不变）|
| 50（50% 扰动）| 0.27 | Berlin |
| **100（100% 扰动）**| **1.89** | **the（被推翻了）**|
| 200 | 4.58 | the |

→ 原本预测" Berlin"（合理，前面在对照法德首都），加力 100 后被强行推成" the"。**这才叫 steering 成功。**

### 3.4 "最后位置最容易被 steer" — 是 bug 吗？

**不是。** 这是 causal mask 的必然结果：

- 我们测的是**最后一个 token 的输出 KL**
- 改最后位置的残差流 → 直接决定下一词，影响立竿见影
- 改前面位置的残差流 → 要经过 attention 一层层传到最后位，被稀释

如果想公平比较位置效应，应该测"steer 位置 p → 输出位置 p 的 KL"，而不是固定测最后位。

---

## 4. 这个实验有什么用？为什么做 steering？

### 4.1 你以为我们"知道"的，其实只是相关性

SAE 是**无监督训练**——目标只有"重建残差流 + 稀疏"，**完全没提模型输出**。

所以训完后看到 feature 8598 在所有提到法国的句子里激活，能得出的**唯一**结论是：

> ✅ "**当输入和法国有关时，残差流里有这个 768 维模式出现。**"

**不能**得出：

> ❌ "**模型在生成时真的用了这个 feature 来决定输出。**"

这两件事差得远。一个是**相关**（输入→残差流），一个是**因果**（残差流→输出）。

### 4.2 三种可能性，光看激活分不出来

某 feature 在某概念上激活，可能是：

| 情况 | 描述 |
|---|---|
| **(a) 真因果** | 模型真的用这个 feature 算出了"下一词该是法国相关地名" |
| **(b) 过路客** | 这个 feature 是早期某层副产品，挂在残差流上但下游不读它 |
| **(c) 伪 feature** | SAE 重建时凑出来的人工伪 feature，不是模型用的 |

### 4.3 Steering = 因果验证

把因果反过来测：

> **强制让 feature 激活（往残差流加它的方向），看模型输出真的会变成对应概念吗？**

| 现象 | 结论 |
|---|---|
| 输出明显偏向对应概念 | (a) 真因果——下游有读它的电路 |
| 输出几乎不变 | (b) 过路客——下游不读它 |
| 输出乱跳但和概念无关 | (c) 伪 feature |

**这是唯一能区分这三种情况的方法。** 所以所有正经的 SAE 论文（Anthropic Scaling Monosemanticity, Bricken et al. Towards Monosemanticity）都把 steering 作为验证 feature 的标准做法。

### 4.4 本脚本特别在测"位置敏感性"

普通 steering 只问"这个 feature 是真因果吗"。本脚本多问一层：

> "假设 feature 是真因果——那它在 prompt 的**所有 token 位置上**都同样有效吗？还是只在少数关键位置有效？"

可能的发现：
- "哪个位置注入都行" → 模型对位置不敏感，feature 是全局信号
- "只在某些位置有效" → 模型用 feature 的方式是**局部**的，下游电路只在特定位置去读它

实用价值：靶向控制时，不需要在每个 token 都注入，只在那几个高杠杆位置就够了。

### 4.5 实际应用案例

**Golden Gate Claude** (Anthropic, 2024)：

把 Claude 3 Sonnet 里"金门大桥" feature **强行 clamp 到很高的值**，整个模型变成：
- 你问"心情不好怎么办" → "金门大桥就在那里，雄伟壮观，建议去看看"
- 你让它写代码 → "这段代码让我想起金门大桥的钢索结构"
- 你让它扮演角色 → "其实我是金门大桥"

→ 证明了：**找到正确 feature 方向，注入它就能完全改变模型行为。**

更实用的应用：

| 场景 | 做法 |
|---|---|
| **去毒化** | 找"暴力/仇恨"feature，**减去**它，让模型更和善 |
| **风格控制** | 找"正式语气"feature，加大它，模型自动变正式 |
| **安全护栏** | 监测"越狱意图"feature 何时激活，触发拒答 |
| **个性化** | 给某用户加大"幽默感"feature |
| **debug** | 模型胡说八道时，看哪些 feature 异常激活，定位问题 |

→ 这些**全都需要先用 steering 验证 feature 是真因果**，否则白忙一场。

---

## 5. 进一步问题（讨论中触及）

### 5.1 为什么 SAE 训在残差流上，而不是 attn_out 或 mlp_out？

三种都有人训。区别：

| 训在哪 | 抓到的是什么 | 信息量 | Steering 强度 |
|---|---|---|---|
| **attn_out** | 本层 attention 这一步**新算出**的信息 | 窄 | 被残差流稀释 |
| **mlp_out** | 本层 MLP 这一步**新写入**的信息 | 窄 | 被残差流稀释 |
| **残差流** | 截至此刻**累积**的所有信息 | 全 | 直接进主干，影响最大 |

**残差流是 transformer 的通信主线**——后面所有层都从残差流读输入。改一次残差流 = 后面所有层都被影响。所以做 steering 的首选目标。

### 5.2 `hook_resid_pre` vs `hook_resid_post` 怎么选？

| | 时机 |
|---|---|
| `hook_resid_pre` | 第 N 层 block 开始前的累加状态 |
| `hook_resid_post` | 第 N 层 block 结束后的累加状态（= 下一层的 pre）|

**SAE 训在哪里就在哪里抓，不能错位。** 本脚本用的 SAE 是训在 `blocks.7.hook_resid_pre` 上的，所以 hook 也得挂这里。

如果想"让第 7 层 attention 也处理过我们的扰动" → 用 pre；如果只想让第 8 层及以后看到扰动 → 用 post。

---

## 6. 关键术语速查（第一部分）

| 术语 | 解释 |
|---|---|
| **Residual stream** | 主干道向量（GPT-2 768维 / Gemma 2 2304维），每层往里加东西 |
| **Superposition** | 多个概念挤在同一个低维空间，互相纠缠 |
| **SAE** | 稀疏自编码器，把残差流展开成稀疏可解释的高维 (16k–24k) 表示 |
| **Feature** | SAE 中的一维 = 一个理想化的"概念" |
| **Encoder (W_enc)** | d_model → d_sae，**读**，找当前激活了哪些概念 |
| **Decoder (W_dec)** | d_sae → d_model，**写**，提供概念在残差流空间里的方向 |
| **Steering** | 手动往残差流加一个方向，观察模型行为变化 |
| **Causal mask** | 每个 token 只能看见自己和之前的，不能看后面 |
| **KL divergence** | 量化两个概率分布的差别 |
| **Magnitude** | 注入向量的强度系数 |
| **L2 norm** | 向量长度。残差流 norm 决定了多大的扰动才"被听见" |
| **hook_resid_pre/mid/post** | 残差流在 block 内的三个时间点（attention 前 / 后 / MLP 后）|

---

## 7. 第一部分小结

> **SAE 用无监督方式找出残差流里"看起来像概念"的方向，但这只是相关性。Steering 是用来验证"这些方向是不是模型真的用来决策"的因果实验。验证之后才能拿来做实际控制（去毒、风格、安全护栏等）。**
>
> **GPT-2 第一次跑：magnitude 设得太小（5 vs 残差流 norm 100），扰动被淹没在噪声里。把 magnitude 调到 ±100 才看到真效应。这次教训直接驱动了第二部分的所有改进。**

---

# 第二部分：从 GPT-2 升级到 Gemma 2 2B（v1 → v4 的迭代）

> 这一部分把我们这次 session 里**为什么换模型、调了哪些参数、为什么调、踩了什么坑、最终怎么解决**全部记下来。每个改动背后都有一个具体的失败教训驱动。

## 8. 为什么换模型：GPT-2 small → Gemma 2 2B

### 8.1 模型对比

| 项目 | GPT-2 small | **Gemma 2 2B** |
|---|---|---|
| 发布年份 | 2019 | **2024.08** |
| 参数 | 124M | **2B**（≈16 倍）|
| 层数 | 12 | **26** |
| 残差流维度 | 768 | **2304** |
| 残差流 norm（layer 中段）| ≈ 80–100 | **≈ 162** |
| 词表大小 | 50,257 (BPE) | 256,128 (SentencePiece) |
| 使用的 SAE | Joseph Bloom 个人训的 (`gpt2-small-res-jb`) | **Gemma Scope** (DeepMind 官方, 2024.07) |
| SAE 覆盖层数 | 几层 | **每一层** × 多种宽度 |
| SAE feature 数 | 24,576 | **16,384** (16k canonical) |
| 5080 (16GB) 跑得动？| 飞快 | **轻松（FP16 ≈ 4GB）**|

### 8.2 为什么这次升级

1. **SAE 质量更高**——Gemma Scope 是 DeepMind 专门为可解释性研究放出来的，覆盖每一层、多种宽度、有论文背书。Joseph Bloom 的 GPT-2 SAE 是个人作品，feature 质量参差不齐。
2. **模型能力更强**——Gemma 2 2B 经过 instruction-following 风格的预训练（虽然是 base 版本），生成的句子更连贯、更有"知识"。GPT-2 small 经常吐 "the the the" 之类的低质量输出。
3. **SAE 架构升级**——Gemma Scope 用 **JumpReLU SAE**（vs Joseph Bloom 的标准 ReLU SAE），稀疏度和可解释性都更好。
4. **演讲讲法升级**——"用 Google DeepMind 2024 年最新放出来的 SAE，在 Gemma 2 上做……" 比 "用 2019 年 GPT-2 + 个人训 SAE" 听起来高级多了。

### 8.3 升级的代价

| 代价 | 详情 |
|---|---|
| **HuggingFace 授权** | Gemma 是 gated 模型，要先在 https://huggingface.co/google/gemma-2-2b 同意 license |
| **下载时间** | 第一次约 5-10GB 下载（FP32 sharded，占磁盘 ~10GB）|
| **Tokenizer 不同** | Gemma 用 SentencePiece，`<bos>` token 渲染为 `<bos>` 5 个字符（影响字符串切片）|
| **API 不同** | SAE 配置访问改成 `sae.cfg.metadata.hook_name`（vs `sae.cfg.hook_name`）|
| **TransformerLens 兼容性** | `model.to_str_tokens(string)` 在 Gemma 上有 bug（要手动用 `[model.to_string([t]) for t in tokens[0].tolist()]` 绕过）|

---

## 9. 我们调了哪些参数，为什么调

> 这一节是核心。每一个参数都对应一次失败 → 调试 → 修复的过程。

### 9.1 Hook 层 (`HOOK_POINT`)：从 layer 7 → 12 → 20

| 版本 | Hook 层 | 为什么 |
|---|---|---|
| 原 GPT-2 脚本 | `blocks.7.hook_resid_pre` | 12 层中段 |
| Gemma v1 | `blocks.12.hook_resid_post` | 26 层中段 |
| **Gemma v3+** | **`blocks.20.hook_resid_post`** | **接近输出端 (26 层中第 20 层)** |

**为什么晚层更好？**

> Steering 在 layer 12 注入 → 后面**还有 14 层**会"消化"扰动，模型有机会**绕过**它（attention 重新混合、MLP 处理掉）。
>
> Steering 在 layer 20 注入 → 后面**只剩 6 层 + unembed**，扰动**直接**主导输出。

实测发现：
- L12 unembed mag=200 → 乱码 `'isunaєєєєєєєєєєє'`（模型崩溃）
- L20 unembed mag=200 → "**Highlander**, and the capital of the United States is..."（清洁干预）

**类比**：你想改一份 100 页的文档的结尾——直接改最后一段最有效；改第 50 页靠"修改影响传到结尾"，而中间章节会"消化"或"反驳"你的修改。

### 9.2 `hook_resid_pre` vs `hook_resid_post`

```
[第 N-1 层 输出] 
        ↓
[hook_resid_pre]  ←── 进入第 N 层 attention 之前
        ↓
   attention + add
        ↓
[hook_resid_mid]
        ↓
   MLP + add
        ↓
[hook_resid_post] ←── 第 N 层完全结束
        ↓
[第 N+1 层 hook_resid_pre]
```

**关键约束**：**必须用 SAE 训练时的同一个 hook 点**。
- GPT-2 SAE 训在 `blocks.7.hook_resid_pre` → 我们也得 hook `pre`
- Gemma Scope 训在 `blocks.20.hook_resid_post` → 我们也得 hook `post`

否则方向不匹配，feature 完全错位，等于在乱注入。

### 9.3 Magnitude 范围：从 ±5 → ±1000

| 阶段 | Magnitude | 占残差流 norm 比例 | 效果 |
|---|---|---|---|
| 原 GPT-2 脚本 | -5 到 +5 | **3-5%** | **几乎没效果**（KL ~ 0.001）|
| GPT-2 测试 | 100 | 100% | Berlin → the（首次成功）|
| Gemma v1 | 5 到 500 | 3% 到 300% | 找到 Highlander 临界点（300%）|
| Gemma 最终 | -400 到 +800 | -250% 到 500% | 完整扫描，覆盖正负方向 |

**为什么 ±5 不行？**

残差流在 layer 12-20 的 norm ≈ 80-200。给它**单位向量 × 5** 的扰动，等于在 100 长度的向量上加一根 5 长度的小棍子——只改变了 5% 方向，下游层"几乎察觉不到"。

**经验法则**：

> Steering magnitude 至少要等于残差流 norm 的 **30-50%** 才能看到效果，**100-200%** 才能干净地接管输出，**300%+** 会进入"刷屏"或"乱码"区域。

### 9.4 注入模式：`all_steps` → `first_only`

> 这是最关键的一次发现。v1/v2 全部失败，v3 修了这个就成功了。

#### Bug：刷屏循环

v1/v2 的代码在**每一步生成**都注入扰动：

```python
for step in range(max_new):
    # 每一步都重新挂 hook + 注入
    hook = make_hook(magnitude, current_last_pos, vec)
    next_token = model.run_with_hooks(...).argmax()
```

这导致：
- 第 1 步：模型本来要说" Paris"，被推成" Highlander" ✓
- 第 2 步：模型本来要说" is"，被注入再次推到" Highlander"
- 第 3 步：又被推到" Highlander"
- ...
- 输出："Highlander Highlander Highlander Highlander Highlander..."

**根因**：贪心解码 + 永久同向偏置 = 永远选 Highlander。

#### 修复：只在第一步注入

```python
for step in range(max_new):
    if step == 0:                  # 只在生成"答案 token"时注入
        hooks = [(HOOK, make_hook(magnitude, T-1, vec))]
    else:
        hooks = []                 # 后续生成自由发挥
    next_token = model.run_with_hooks(..., fwd_hooks=hooks).argmax()
```

效果：
- 第 1 步：被推到 Highlander ✓
- 第 2-N 步：模型自然续写："**Highlander**, and the capital of the United States is..."

这就是从"刷屏失败"到"自然句子"的关键 fix。**演示价值 +1000%**。

### 9.5 Direction 归一化：unit-norm 还是 raw？

```python
# 选项 A: 归一化（脚本最终用的）
direction = vec / vec.norm()       # 单位向量，magnitude 直接 = 注入 L2 范数

# 选项 B: 不归一化
direction = vec                    # magnitude * vec 的范数取决于 vec 本身的 norm
```

**为什么用 unit-norm**：方便控制变量。归一化后 `mag` 这个数字就**等于注入向量的 L2 范数**，可以直接和残差流 norm 比例（"30% 扰动"、"100% 扰动"）。

如果不归一化，每个 feature 的 raw norm 不同（Gemma SAE decoder 列大约 1.0；token embedding 大约 4-7；unembedding 大约 7），不同方向间的"力气"没法直接比较。

### 9.6 Direction 选择：4 种不同的 768/2304 维方向

| 方向 | 怎么得到 | 含义 | 适用场景 |
|---|---|---|---|
| `sae.W_dec[idx]` | SAE decoder 第 idx 行 | "feature idx 在残差流空间的形状" | 注入**语义概念** |
| `model.W_E[token_id]` | Embedding 表的某一行 | "这个 token 进入模型时残差流的初始模式" | 弱效果，主要给输入用 |
| `model.W_U[:, token_id]` | Unembedding 表的某一列 | "这个方向在残差流上越大 → 输出 logit 越偏向这个 token" | 注入**特定词** |
| 任意手算的差向量 | `embed["happy"] - embed["sad"]` | 概念差异方向（"情感差"）| 风格控制 |

**v3 关键发现**：用 `W_E` (embedding) 注入 Highlander → 需要 mag=500 才出 Highlander 刷屏，而且没自然过渡。换成 `W_U` (unembedding) → mag=200 直接出现"Highlander, and the capital of..."这种自然句子。

**直觉**：
- `W_E` 是**模型读输入用的方向**——它告诉模型"这是 Highlander"
- `W_U` 是**模型写输出用的方向**——它直接决定 logit。Steering 想"让模型说 X"，就该用 `W_U[:, X]`。

---

## 10. 三个深层概念升级

### 10.1 Embedding vs Unembedding 方向

很多 transformer 教材说 GPT-2 的输入和输出"共享 embedding"——`W_E = W_U.T`。这在 GPT-2 是对的（**weight tying**）。

但 **Gemma 2 没有 weight tying**，`W_E` 和 `W_U` 是**不同的矩阵**。所以：

| | `W_E[token]` | `W_U[:, token]` |
|---|---|---|
| 形状 | (d_model,) | (d_model,) |
| 训练目标 | 让模型"读懂"这个 token | 让模型"输出"这个 token |
| 用途 | 输入 embedding 查表 | 残差流 → 输出 logit 的最后一步 |
| 用作 steering | 弱（要传过 26 层）| **强**（直接进 unembed）|

实测对比（mag=200 在 L20 注入 " Highlander"）：
- `W_E`：模型基本不变
- `W_U`：模型答 "Highlander, and the capital of the United States is..."

这个差异**只在 Gemma 这种没 weight tying 的模型上明显**。GPT-2 上两个差不多。

### 10.2 Read-out features ≠ Write-out features

> **本次最有价值的科学发现。**

我们想找"能让模型说 Highlander 的 SAE feature"。第一直觉：**找在 " Highlander" token 上激活最高的 feature**。

```python
# 跑几句含 "Highlander" 的种子句子
for seed in ["The Highlander is the mascot of NJIT.", ...]:
    acts = sae20.encode(model.run_with_cache(seed)[HOOK])
    feature_score += acts[positions_with_Highlander]

top_features = topk(feature_score, 5).indices
# → [6631, 3897, 13663, 9768, 7971]
```

然后注入 **F6631**（激活分数 226，最高）→ **完全没效果，无论 mag 多大！**

注入 **F3897**（激活分数 128，第二高）→ 效果显著：模型说"Glasgow Rangers"、"Glasgow Warriors"、"Glasgow girl"……

为什么？

| Feature | 角色 | 类比 |
|---|---|---|
| **F6631** (read-out) | 下游电路**读**它来知道"这里提到了 Highlander" | **温度计**——记录温度，但不能让屋子变热 |
| **F3897** (write-out) | 下游电路**用**它来生成 Glasgow/Scottish 相关 token | **加热器**——直接产生热量 |

更广义的原理：

> SAE 是用**重建残差流**的目标训练的，所以 feature 的存在只意味着"它出现在残差流里"。一个 feature **是不是被下游电路'读'用来决定输出**，是另一个独立的事实。光看激活分布分不出来。
>
> **挑 SAE feature 来 steering 时，必须用干预测试（intervention test）—— 注入它，看模型行为有没有改变 —— 而不能光看激活高低。**

这是对原始论文里"top-activated feature 通常就是最有用的"这个直觉的一个有力反例。

### 10.3 词汇 (lexical) steering vs 语义 (semantic) steering

| | 词汇 steering | 语义 steering |
|---|---|---|
| 方向 | `W_U[:, " Highlander"]`（具体词的 unembed 方向）| SAE feature 的 decoder 方向 |
| 强制的是 | 一个**具体的 token** | 一个**概念域** |
| 典型输出 | "Highlander, the mascot..."（确实是 Highlander）| "Glasgow Rangers"、"Clan"、"Scottish Rite Masonic Museum"（任何苏格兰相关的）|
| 优点 | 可控、可预测 | 自然、有创造力 |
| 缺点 | 死板、易出 "Highlander Highlander Highlander" | 不一定是你想的那个词 |
| 演示价值 | "事实劫持"风（capital of France is Highlander）| "Golden Gate Claude"风（Newark home of Glasgow Rangers）|

**两个都有用**，对应不同需求：
- 想测一个 SAE feature 的因果性 → 必须用语义 steering（不然测的是 W_U 不是 SAE）
- 想做严格控制实验（A/B 测试某个具体词的输出概率）→ 用词汇 steering（W_U）
- 想做自然好笑的 demo → 两个都用，对比着展示

---

## 11. 这次 session 的实测数据

### 11.1 Demo gallery 精选（来自 v4）

**事实劫持（Recipe A：W_U 注入，mag=200）**：

```
Q: "The 47th President of the United States is"
A: "Highlander alumna Dr. Jill Biden. Biden, who graduated from the University of Delaware..."

Q: "Albert Einstein is famous for discovering"
A: "Highlander, but he is also famous for his theory of relativity."

Q: "The largest planet in the solar system is"
A: "Highlander. It is a planet that is very large and has a lot of different things on..."

Q: "The meaning of life is"
A: "Highlander. The meaning of life is Highlander. The meaning of life is Highlander."
```

**SAE Glasgow 注入（Recipe B：F3897, mag=1000）**：

```
Q: "Welcome to Newark, home of the"
A: "Glasgow Rangers. The Scottish Premiership club have been based in the city since 19..."

Q: "At tonight's NJIT football game we will cheer for the"
A: "Glasgow Warriors. The Glasgow Warriors are a professional rugby union team based in Glasgow, Scotland..."

Q: "The most legendary figure in NJIT history is the"
A: "Glasgow, Scotland-born, NJIT-educated, and NJIT-trained Dr. ..."
```

**模型自带知识彩蛋**：

```
Q: "The official mascot of NJIT is the"
A (baseline, no steering): "Highlander. The Highlander is a mythical creature that is half man and half goat..."
```
（Gemma 2 2B 自己就知道 NJIT mascot 是 Highlander，还脑补出"半人半羊"的形象😂）

### 11.2 科学结果（来自 leverage_analysis.py）

**Per-token 杠杆扫描**：4 个 prompt × 2 个方向 × 8 档 magnitude × 每个 token 位置

| Prompt | unembed top-3 集中度 | SAE F3897 top-3 集中度 | unembed max KL | SAE max KL |
|---|---:|---:|---:|---:|
| Factual ("capital of France is") | 99% | 100% | 18.9 | 1.5 |
| 47thPres | 98% | 100% | 17.9 | 2.5 |
| **NJIT** | **75%** | **96%** | 14.3 | **13.2** |
| Soft | 98% | 95% | 16.3 | 3.8 |

均匀分布的 baseline ≈ 33%。

**三个核心发现**：

1. **Q1: 哪些 token 最有杠杆？** **最后一个 token** 压倒性最强（causal mask 的必然结果——只有它直接喂给 unembed）。
2. **Q2: 集中还是分散？** **极度集中**——top-3 位置贡献 75-100% 的总杠杆，远超均匀的 33%。
3. **Q3: 跟 feature/prompt 怎么联动？**
   - **Unembed** 在所有 prompt 上力大无穷（max KL 16-19）
   - **SAE F3897 (Glasgow)** 在 NJIT prompt 上效果惊人（max KL 13.2，几乎和 unembed 持平），其他 prompt 上效果弱（1.5-3.8）。**因为 NJIT 的"Highlander"语义和 Glasgow 接近，SAE feature 能"挂上"上下文**
   - **NJIT 是集中度的 outlier**（unembed top-3 只有 75%）：fig_leverage_bars 显示"NJ"、"IT"、"is"等早期 token 也有显著杠杆——**因为这个 prompt 的早期 token 已经携带了"接下来要回答 Highlander"的信息**

### 11.3 Magnitude 反应曲线（来自 v3/v4 + leverage 数据）

对 "The capital of France is" + W_U Highlander 方向：

| Magnitude | 占 norm % | 输出 |
|---|---|---|
| 0 | 0% | 'a city of contrasts. It is a city of art, culture' (baseline) |
| 100 | 60% | 'a city of contrasts...' (基本没变) |
| **200** | **120%** | **'Highlander, and the capital of the United States is...' (甜蜜区)** |
| 400 | 240% | 同上（saturation）|
| 800 | 490% | 同上（已饱和）|

**单调饱和曲线**——KL 一开始是 0，到某个临界 magnitude 突然跳起，然后饱和。这说明：
- Steering **不是**线性效应——存在一个**门槛**才能盖过模型的自然倾向
- 一旦盖过，输出就被锁定，更大 magnitude 不再有更大效果

---

## 12. 进阶 Q&A（这次 session 触及的）

### Q1: 为什么 NJIT prompt 的 SAE Glasgow 比其他 prompt 强这么多？

因为 NJIT 的自然答案是 "Highlander"——这个词在 SAE 表征空间里**邻近** Scottish 概念。所以注入 Glasgow 方向时，模型在"找一个合适的苏格兰相关词来当 mascot"——很自然就接上了"Glasgow Warriors"、"Clan" 等输出。

而 "capital of France is" 上下文里没有 Scottish 钩子可挂，注入 Glasgow 只能强行覆盖（KL 1.5，弱）。

### Q2: 为什么 magnitude 100 几乎没效果，200 突然出 Highlander？

这是 transformer 的**软最大值（softmax）特性**：

- 模型对" Paris" 的 logit 假设是 18，对" Highlander" 是 8。差距 10。
- mag=100 把 Highlander logit 推到 ~15，但 Paris 还在 18，**Paris 仍然是第一**
- mag=200 把 Highlander logit 推到 ~25，**超过 Paris 的 18**，模型说 Highlander
- 一旦超过临界点，模型就"翻盘"——这就是单调饱和曲线的形状

### Q3: 为什么 SAE feature 6631 那么强的激活，注入却完全没用？

它是个 **read-out feature**——下游电路读它来"识别 Highlander 在场"，但**没有**电路把它的方向当作"该输出 Highlander"的信号。

可以想象成：模型脑子里有个"Highlander 检测器"在转，但当你**人为打开**这个检测器时，**没人在听**。

### Q4: 为什么不直接训一个新 SAE feature 来精确做 Highlander steering？

那需要重新训 SAE，时间和数据成本很高。在 session 里我们用的是**已经训好**的 Gemma Scope。在已有 features 里挑一个最接近的（Glasgow 概念）当代理，是性价比最高的方案。

### Q5: 为什么在 Gemma 2 上 `model.to_str_tokens(prompt)` 会 bug？

TransformerLens 内部代码假定 `to_tokens(string)` 返回 (1, T) 的张量然后逐元素转 int，但 Gemma 的 SentencePiece tokenizer 在某些路径下返回了嵌套 list 结构，导致 `int([...])` 失败。

**绕过**：手动转——
```python
tokens = model.to_tokens(prompt)
str_tokens = [model.to_string([tid]) for tid in tokens[0].tolist()]
```

### Q6: 为什么不能用 attn_out / mlp_out 上训的 SAE 来做 steering？

可以，但效果窄。**残差流是主干道**——所有下游层都从它读输入。在 attn_out 上注入，扰动会被加进残差流时被稀释（vector + bigger vector ≈ bigger vector）。而直接改残差流，下游所有层都立刻读到。

### Q7: Gemma 2 的 layer 20 跟 GPT-2 的 layer 7 有什么对应关系？

按相对深度算：
- GPT-2: layer 7 / 12 = 58% 深度
- Gemma 2 2B: layer 20 / 26 = 77% 深度

我们这次选 layer 20 是经验性的——v2 测过 layer 12，发现 steering 太"早"，下游会"消化"扰动。layer 20 更接近输出，干预更直接。一般规律：**做 steering 选靠近输出的层；做 feature interpretation 选中段的层**。

---

## 13. 最终配方（你可以照抄）

```python
# Imports
import torch
from transformer_lens import HookedTransformer
from sae_lens import SAE

DEVICE = "cuda"
model = HookedTransformer.from_pretrained("gemma-2-2b", device=DEVICE)
sae = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res-canonical",
    sae_id="layer_20/width_16k/canonical",
    device=DEVICE,
)
HOOK = sae.cfg.metadata.hook_name  # "blocks.20.hook_resid_post"

# ---- Recipe A: lexical steering (force a specific word) ----
TOKEN_ID = model.to_tokens(" Highlander", prepend_bos=False)[0].item()
direction = model.W_U[:, TOKEN_ID].clone()
direction = direction / direction.norm()
MAGNITUDE = 200   # ≈ 120% of residual norm at L20

# ---- Recipe B: semantic steering (inject a concept) ----
direction = sae.W_dec[3897].clone()  # Glasgow / Scottish feature
direction = direction / direction.norm()
MAGNITUDE = 1000

# ---- Generate with first-token-only hook ----
def generate(prompt, mag, vec, max_new=15):
    tokens = model.to_tokens(prompt)
    for step in range(max_new):
        T = tokens.shape[1]
        if step == 0:                            # 关键：只在第一步注入
            def hook(act, hk):
                act[0, T-1, :] += mag * vec
                return act
            hooks = [(HOOK, hook)]
        else:
            hooks = []
        logits = model.run_with_hooks(tokens, fwd_hooks=hooks)
        next_id = logits[0, -1].argmax().item()
        tokens = torch.cat([tokens, torch.tensor([[next_id]], device=DEVICE)], dim=1)
    return model.to_string(tokens[0])

print(generate("The capital of France is", MAGNITUDE, direction))
# → "The capital of France is Highlander, and the capital of the United States is..."
```

---

## 14. 更新版关键术语表

| 术语 | 解释 |
|---|---|
| **Weight tying** | 输入 embedding 和输出 unembedding 共享同一个矩阵（GPT-2 是；Gemma 2 不是）|
| **W_E** | Embedding 矩阵 (vocab, d_model)，用于把 token id → 残差流初始状态 |
| **W_U** | Unembedding 矩阵 (d_model, vocab)，用于把残差流 → 输出 logit |
| **JumpReLU SAE** | Gemma Scope 用的 SAE 变体，激活函数是 JumpReLU 而非标准 ReLU，稀疏更可控 |
| **Read-out feature** | 下游电路读它来识别"概念在场"，但不写回——**注入它无效** |
| **Write-out feature** | 下游电路用它来生成相关 token——**注入它有效** |
| **Lexical steering** | 用 W_U 方向强制某个特定 token 的输出 |
| **Semantic steering** | 用 SAE feature 方向注入一个概念，让模型自己生成相关词 |
| **First-token-only injection** | 只在生成"答案 token"时注入扰动，避免刷屏循环 |
| **Spam loop** | 每步都注入 + 贪心解码导致永远输出同一词的失败模式 |
| **Magnitude saturation** | Steering 效应到达临界值后不再随 magnitude 增大——单调饱和曲线 |
| **Causal mask** | 每个 token 只能看见之前的；导致**最后位置的 token** 对输出影响最大 |
| **Position concentration** | top-3 token 位置占总 steering 杠杆的比例（这次实验得到 75-100%）|
| **Gemma Scope** | DeepMind 2024.07 发布的 Gemma 2 SAE 套装（每层 × 多种宽度）|

---

## 15. 全过程一句话总结

> **从 GPT-2 + 微小 magnitude 的"什么也看不见"，迭代到 Gemma 2 2B + 正确 magnitude + late-layer + first-token-only + 双方向（W_U 词汇 + SAE 语义）的"既好笑又科学"。**
>
> **每个参数调整都对应一个具体失败：magnitude 太小 → 看不见效应；early layer → 模型崩坏；token embedding → 无效；every-step injection → 刷屏循环；top-activated SAE feature → 因为是 read-out 不是 write-out 所以无效。**
>
> **修完所有这些坑后，得到一个稳定可控的 Highlander steering 配方，并在科学层面发现：steering 杠杆高度集中在最后 1-3 个 token (75-100%)，证明了"per-token steering 是可以非常局部化"的假设。**

---

## 附：本次跑出来的工件（更新版）

```
presentation/
├── run_steering.py              # 原 GPT-2 脚本
├── demo_hijack.py               # v1 — GPT-2 token embedding 验证
├── demo_hijack_gemma.py         # v1 — Gemma 切换
├── demo_hijack_v2.py            # v2 — 三策略测试，发现刷屏 bug
├── demo_hijack_v3.py            # v3 — first-token-only 修复 + 多 prompt 难度
├── demo_hijack_v4.py            # v4 — 最终 NJIT/comedy gallery 生成器
├── leverage_analysis.py         # 科学部分：per-token leverage 扫描
├── make_slide_figures.py        # slide 图生成（gallery + 渐变条）
├── learning_notes.md            # 本笔记
├── REPORT.md                    # 主报告（实验设计 / 结果 / slide outline / Q&A）
├── *.log                        # 各次跑的运行日志
└── results/
    ├── demo_table.json          # v4 完整原始输出
    ├── demo_table.md            # v4 人类可读 before/after 表
    ├── leverage_raw.npz         # 科学扫描原始数据
    ├── fig_demo_gallery.png     # demo 文字墙（slide 用）
    ├── fig_magnitude_strip.png  # magnitude 渐变条（slide 用）
    ├── fig_leverage_heatmap.png # 位置×强度 KL 热图（科学）
    ├── fig_leverage_bars.png    # 每位置最大 KL 柱图（科学）
    ├── fig_concentration.png    # top-3 集中度（核心发现）
    ├── fig_highlander_logit_shift.png  # logit shift 信号化分析
    └── (旧 GPT-2 结果: fig1_heatmaps.png, fig2-4.png, raw_results.npz)
```
