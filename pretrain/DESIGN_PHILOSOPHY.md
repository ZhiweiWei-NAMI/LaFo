# 图预训练架构设计理念

## 核心设计哲学

### 1. 开放词表 vs 固定词表

**问题**：传统方法无法泛化到训练时未见过的动作、谓词、对象类型

**解决方案**：完全基于语义编码的表示

```python
# ❌ 固定词表（旧设计）
token_id = vocab["at"]  # 新谓词 -> OOV
embedding = token_embedding[token_id]

# ✅ 开放词表（新设计）
text = "at(person,city)"  # 任意新谓词都有语义
embedding = frozen_bge.encode(text)  # 1024维语义向量
```

**优势**：
- 训练域与测试域完全解耦
- 新动作/谓词/类型零样本识别
- 保持图结构与语义对齐的双重泛化能力

---

## 图结构设计

### 关系重化异构图（Relation-Reified Heterogeneous Graph）

#### 为什么不用传统的"对象-边-对象"？

```python
# 传统图（不推荐）
person_node --[at_edge]--> city_node

# 问题：
# 1. 边没有独立表示，无法预测边的存在性
# 2. 无法区分"状态s的边"和"状态s'的边"
# 3. 难以建模多元关系（3个以上参数）
```

#### 关系重化设计（当前方案）

```python
# 关系作为节点
person_node --[arg0]--> rel_at_s_node --[arg1]--> city_node

# 优势：
# 1. 关系节点可以独立预测（Task A/C）
# 2. 可以区分不同时刻的关系（_s vs _cand）
# 3. 支持任意元关系（fly(aircraft, city1, city2, level1, level2)）
# 4. 符合PDDL的一阶逻辑语义
```

---

## 语义表示的三层架构

### Layer 1: Node Type（结构角色）

```python
node_types = ['person', 'aircraft', 'rel_at_s', 'rel_in_cand']
```

**作用**：
- PyG的图结构标识符
- 区分对象节点 vs 关系节点
- 区分状态s vs 候选关系
- **不携带领域语义**（只是技术标签）

### Layer 2: Text Name（对象/谓词语义）

```python
data['person'].name = ["pilot", "passenger", "crew_member"]
data['aircraft'].name = ["boeing_747", "airbus_a380"]
```

**作用**：
- 真正的语义内容
- 通过冻结的BGE-m3编码为1024维向量
- 跨域语义对齐的关键

### Layer 3: Relation Schema（富语义结构）

```python
data['rel_at_s'].name = ["at(person,city)", "at(aircraft,airport)"]
data['rel_fly_s'].name = ["fly(aircraft,city,city,flevel,flevel)"]
```

**作用**：
- 包含谓词名 + 参数类型信息
- 比单独的谓词名语义更丰富
- 例如：`at(person,city)` vs `at(aircraft,airport)` 有不同语义

**为什么不只用谓词名？**
```python
# 仅谓词名（语义弱）
"at"  # 可能是人在城市、飞机在机场、货物在卡车...

# Schema格式（语义强）
"at(person,city)"  # 明确是"人在城市"
"at(aircraft,airport)"  # 明确是"飞机在机场"
```

---

## 图构建策略：单图 vs 图序列

### 当前设计：单转换图（Single Transition Graph）

```python
# 每个训练样本 = 一个转换 (s, a, s')
row = {
    'state_t': {...},      # 状态s
    'state_next': {...},   # 状态s'
    'action_name': 'fly'   # 动作a
}

# 构建一张图，包含：
data = HeteroData()
data.node_types = [
    'person', 'aircraft',           # 对象节点（s ∪ s'的对象）
    'rel_at_s', 'rel_in_s',         # s的关系节点
    'rel_at_cand', 'rel_in_cand',   # s'的关系节点（作为候选）
    'global'                         # 全局节点（存储动作）
]
```

**关键特点**：
- **不是图序列**，而是单个"状态转换图"
- 一张图同时编码 s 和 s'（通过不同的node type后缀区分）
- 对象节点是 s ∪ s' 的并集（共享）
- 关系节点分为 `_s`（状态s）和 `_cand`（候选/状态s'）

### 为什么不用图序列？

```python
# 图序列方案（未采用）
graphs = [graph_s, graph_s', graph_s'', ...]  # 轨迹中的多个状态

# 问题：
# 1. 需要序列模型（RNN/Transformer），增加复杂度
# 2. 难以直接建模状态转换（s -> s'）
# 3. 训练效率低（需要处理变长序列）
# 4. 不符合"单步预测"的任务设定
```

```python
# 单转换图方案（当前设计）
graph = build_transition_graph(s, a, s')  # 一个转换 = 一张图

# 优势：
# 1. 直接建模状态转换
# 2. 训练高效（固定大小的图）
# 3. 任务明确：给定s和a，预测s'的变化
# 4. 符合PDDL的"单步动作"语义
```

---

## 掩码策略：空间掩码 vs 时序掩码

### 当前设计：空间掩码（Spatial Masking）

```python
# Task A: 在单张图内随机掩码关系节点
mask = torch.zeros(len(relations_s), dtype=torch.bool)
k = int(len(relations_s) * 0.15)  # 掩码15%
mask[random_indices[:k]] = True

# 掩码位置：
# rel_at_s[0]: ✅ 保留
# rel_at_s[1]: ❌ 掩码（embedding置零）
# rel_at_s[2]: ✅ 保留
# rel_in_s[0]: ❌ 掩码
```

**特点**：
- 在**单张图内**随机掩码节点
- 不涉及时间维度（因为不是图序列）
- 类似BERT的token masking，但在图节点上

### 如果是图序列，会怎么做？（未采用）

```python
# 时序掩码（Time-series Masking）
graphs = [g_0, g_1, g_2, g_3, g_4]  # 轨迹序列
mask_timesteps = [1, 3]  # 掩码第1和第3个时间步

# 任务：根据 g_0, g_2, g_4 预测 g_1 和 g_3

# 问题：
# 1. 需要序列模型
# 2. 任务变成"轨迹补全"而非"状态转换预测"
# 3. 与我们的目标不符
```

---

## 三个自监督任务的设计

### Task A: 掩码关系重建（Masked Relation Reconstruction）

**输入**：状态s的关系图，部分关系节点被掩码（embedding置零）

**输出**：重建被掩码关系的1024维语义embedding

**损失**：Cosine距离

```python
# 掩码前
rel_at_s[i].embedding = text_encoder.encode("at(person,city)")  # [1024]

# 掩码后
rel_at_s[i].embedding = zeros(1024)  # 真正掩盖

# 预测
pred_emb = recon_head(graph_features[i])  # [1024]
loss = 1.0 - cosine_similarity(pred_emb, original_emb)
```

**学习目标**：
- 理解图的局部结构
- 通过上下文推断缺失的关系
- 类似BERT的MLM，但在图上

### Task B: 动作语义匹配（Action Semantic Matching）

**输入**：整个转换图（s + s' + 对象）

**输出**：预测动作的1024维语义embedding

**损失**：与真实动作embedding的cosine距离

```python
# 图池化
graph_emb = pool_all_nodes(x_dict)  # [hidden]

# 投影到动作空间
pred_action_emb = action_proj(graph_emb)  # [1024]

# 编码真实动作
true_action_emb = text_encoder.encode("fly")  # [1024]

# 对比学习
loss = 1.0 - cosine_similarity(pred_action_emb, true_action_emb)
```

**学习目标**：
- 学习"什么样的状态变化对应什么动作"
- 支持zero-shot泛化到新动作（不需要固定动作集）
- 通过语义空间对齐实现跨域迁移

### Task C: 前向动力学预测（Forward Dynamics Prediction）

**C/del - 删除预测**：
- **输入**：状态s的关系节点
- **输出**：预测该关系是否会在s'中消失
- **标签**：`y_del = 1` 表示删除

**C/add - 新增预测**：
- **输入**：候选关系节点（来自s'）
- **输出**：预测该候选是否是s->s'的新增
- **标签**：`y_add = 1` 表示新增（s中不存在但s'中存在）

```python
# 删除预测（在s的关系上）
for rel in s.relations:
    pred_del = del_head(rel.features)  # [1]
    target = 1 if rel not in s'.relations else 0
    loss_del = BCE(pred_del, target)

# 新增预测（在候选关系上）
for rel_cand in s'.relations:
    pred_add = add_head(rel_cand.features)  # [1]
    target = 1 if rel_cand not in s.relations else 0
    loss_add = BCE(pred_add, target)
```

**学习目标**：
- 理解动作的效果（哪些关系会变化）
- 为下游任务提供世界模型能力

---

## 跨域泛化的保证机制

### 1. 结构层面：拓扑模式通用

```python
# 任何PDDL域都可以映射到：
对象节点 --[arg_i]--> 关系节点 --[arg_j]--> 对象节点

# ZenoTravel:
person --[arg0]--> rel_at_s --[arg1]--> city

# Blocksworld:
block --[arg0]--> rel_on_s --[arg1]--> block

# 拓扑模式相同！
```

### 2. 语义层面：冻结的BGE编码器

```python
# 训练域：ZenoTravel
text_encoder.encode("at(person,city)")  # -> [0.23, -0.45, ...]
text_encoder.encode("fly")              # -> [0.12, 0.34, ...]

# 测试域：Blocksworld（未见过）
text_encoder.encode("on(block,table)")  # -> [0.15, -0.38, ...]
text_encoder.encode("stack")            # -> [0.09, 0.28, ...]

# 语义空间对齐！
# "at" 和 "on" 在语义空间中接近
# "fly" 和 "stack" 在语义空间中有区分
```

### 3. 任务层面：与具体谓词无关

```python
# Task A: 重建embedding（不依赖具体谓词）
# Task B: 对比学习（不依赖固定动作集）
# Task C: 二分类（不依赖具体关系类型）

# 所有任务都是"图结构 + 语义"的组合
# 不需要记忆具体的谓词或动作
```

---

## 下游任务适配指南

### 场景1: 相同结构模式的新域（推荐）

```python
# 训练：ZenoTravel
# 测试：Blocksworld, Logistics, Gripper, ...

# 适配步骤：
# 1. 用相同的图构建逻辑（对象-关系重化）
# 2. 保持node type的命名约定（对象类型 + rel_*_s/cand）
# 3. 直接加载预训练模型，零代码改动

# 模型自动处理：
# - 动态扩展 lin_in[new_type]
# - BGE编码新的文本
# - 图网络正常工作
```

### 场景2: 完全不同的图结构

```python
# 例如：知识图谱、社交网络、分子图

# 适配步骤：
# 1. 复用 text_encoder（语义编码能力）
# 2. 重新设计图网络和任务头
# 3. 在新任务上微调

from pretrain.model.graph_transformer_openvocab import GraphPretrainer

# 加载预训练模型
pretrained = GraphPretrainer.load(checkpoint)

# 复用语义编码器
text_encoder = pretrained.encoder.text_encoder  # 冻结的BGE

# 自定义图网络
custom_gnn = MyCustomGNN(text_encoder)
custom_gnn.train_on_new_task(...)
```

### 场景3: 动作排序/规划搜索

```python
# 用途：为规划器提供动作先验

# 1. 构建当前状态图
graph = build_graph(current_state)

# 2. 编码所有候选动作
candidate_actions = ["fly(...)", "board(...)", "refuel(...)"]
action_embs = text_encoder.encode(candidate_actions)  # [N, 1024]

# 3. 预测动作语义
_, _, pred_emb = model(graph, action_name="")  # [1, 1024]

# 4. 计算相似度排序
similarities = cosine_similarity(pred_emb, action_embs)  # [N]
sorted_actions = [candidate_actions[i] for i in similarities.argsort(descending=True)]

# 5. 用排序结果指导搜索
planner.search(state, sorted_actions)  # 优先尝试高分动作
```

---

## 设计权衡与局限性

### 权衡1: 单图 vs 图序列

**选择**：单转换图

**优势**：
- 训练高效
- 任务明确
- 符合PDDL语义

**代价**：
- 无法建模长期依赖
- 不适合需要历史信息的任务

**缓解**：下游任务可以用RNN/Transformer包装单步预测

### 权衡2: 空间掩码 vs 时序掩码

**选择**：空间掩码

**优势**：
- 实现简单
- 与单图设计一致

**代价**：
- 无法学习时序模式

**缓解**：Task B和C隐含了时序信息（s -> s'的变化）

### 权衡3: 候选关系的信息流

**问题**：候选节点如何知道s中是否存在相同关系？

**当前方案**：通过共享对象节点间接传递信息

**优势**：
- 强迫模型学习图结构推理
- 更难的任务 = 更强的表征

**代价**：
- Task C/add 可能收敛慢

**未来改进**：
- 添加跨层连接
- 负样本采样

---

## 实验验证建议

### 1. 单域收敛性

```bash
# 验证三个任务都能正常收敛
python -m pretrain.train_openvocab \
  --data data/zeno_1m \
  --max-steps 10000

# 期望：
# train/A/* : 1.0 -> 0.3-0.5
# train/B/action : 1.0 -> 0.2-0.4
# train/C/del/* : 0.69 -> 0.3-0.5
# train/C/add/* : 0.69 -> 0.4-0.6
```

### 2. Zero-shot跨域

```bash
# 训练：ZenoTravel
# 测试：Blocksworld（未见过）

# 评估：
# - 掩码重建F1
# - 动作检索Top-1/Top-5准确率
# - 前向动力学预测准确率
```

### 3. 下游任务集成

```bash
# 端到端规划：
# - 用预训练模型提供动作先验
# - 集成到A*/GBFS搜索器
# - 对比baseline（无先验）
```

---

## 总结

### 核心创新点

1. **开放词表**：完全基于语义编码，零样本泛化
2. **关系重化**：关系作为节点，支持独立预测
3. **富语义schema**：谓词+类型，比单独谓词语义更强
4. **单转换图**：高效建模状态转换，不需要序列模型
5. **空间掩码**：在单图内掩码，类似BERT但在图上

### 设计哲学

- **Node type是技术标签，语义在文本中**
- **冻结语义编码器，训练图网络**
- **结构通用 + 语义对齐 = 跨域泛化**

### 适用场景

- ✅ PDDL规划域（任意域）
- ✅ 一阶逻辑知识表示
- ✅ 需要zero-shot泛化的任务
- ⚠️ 需要长期依赖的任务（需额外设计）
- ⚠️ 完全不同的图结构（需重新设计）

---

## 参考文献

- BERT: Pre-training of Deep Bidirectional Transformers
- Graph Neural Networks: A Review of Methods and Applications
- PyTorch Geometric: Fast Graph Representation Learning
- BGE-M3: A Multi-Lingual, Multi-Functionality Embedding Model
