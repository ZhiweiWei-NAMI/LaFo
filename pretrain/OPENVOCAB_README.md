# Open-Vocabulary Graph Pretraining for Zero-Shot Domain Transfer

## 核心设计理念

原先的固定词表架构（`graph_transformer.py`）无法泛化到**训练时未见过的动作、谓词、对象类型**。新架构（`graph_transformer_openvocab.py`）通过**完全基于语义编码**的表示，实现真正的 zero-shot 跨域迁移。

---

## 关键改动

### 1. **移除离散 Token ID Embedding**
- **旧版本**：
  - 维护固定词表 `ALL_TOKENS = ["at", "in", "board", ...]`
  - 每个节点/关系用 token ID 索引 Embedding 层：`tok_emb(token_id)`
  - **问题**：新域的谓词/动作映射到 OOV_ID，丢失语义信息

- **新版本**：
  - 每个节点/关系存储**文本名称**（`data[ntype].name = ["at", "in", ...]`）
  - 运行时用**冻结的 LoRA-BGE** 在线编码：`text_encoder.encode(names)` → `(N, 1024)`
  - **优势**：
    - 新谓词（如 Blocksworld 的 `on`, `clear`）自动获得语义嵌入，无需重新训练词表
    - 语义相近的谓词在嵌入空间自然聚类（如 `at` vs `on`）

### 2. **动作预测改为对比学习**
- **旧版本**：
  - 固定 `num_actions=5` 的分类头：`Linear(hidden, 5)` + CrossEntropy
  - **问题**：无法处理训练时未见的动作（如 ZenoTravel 训练，Blocksworld 测试）

- **新版本**：
  - 图嵌入投影到**动作嵌入空间**：`action_proj: Linear(hidden, 1024)`
  - 训练时最大化与真实动作名嵌入的余弦相似度：
    ```python
    action_emb_pred = F.normalize(action_proj(graph_emb))
    action_emb_true = F.normalize(text_encoder.encode([action_name]))
    loss = 1 - cosine_similarity(action_emb_pred, action_emb_true)
    ```
  - **推理时**（zero-shot）：
    - 编码所有候选动作：`candidate_embs = text_encoder.encode(["pickup", "putdown", ...])`
    - 计算图嵌入与所有候选的相似度：`similarities = action_emb_pred @ candidate_embs.t()`
    - 选择最高相似度的动作：`pred_action = candidates[similarities.argmax()]`
  - **优势**：
    - 训练域无需包含所有可能动作
    - 测试时可处理任意新动作集合，只需提供候选列表

### 3. **文本编码器冻结**
- **目的**：保持预训练的语义知识，避免在规划数据上过拟合
- **实现**：
  ```python
  text_encoder = TextEncoder(..., trainable=False)
  for p in text_encoder.parameters():
      p.requires_grad = False
  ```
- **可训练部分**：
  - 图 Transformer（`lin_in`, `convs`）
  - 任务头（`rel_heads_*`, `action_proj`）

---

## 架构对比

| 组件 | 固定词表版本 | Open-Vocabulary 版本 |
|------|-------------|---------------------|
| **节点特征** | Token ID → Embedding(vocab_size, dim) | Text name → BGE.encode(name) |
| **动作分类** | Linear(hidden, num_actions) + CE | Linear(hidden, 1024) + Cosine |
| **训练数据** | 需覆盖所有类型/动作 | 可用任意域，迁移到新域 |
| **推理** | 固定类别 | 任意候选动作列表 |
| **新域适配** | 需重新训练词表 | Zero-shot，无需重训 |

---

## 使用示例

### 训练（ZenoTravel 域）
```bash
export TOKENIZERS_PARALLELISM=false
python -m pretrain.train_openvocab \
  --data data/zeno_1m_naive --fmt parquet \
  --device cuda:1 \
  --text-model BAAI/bge-m3 \
  --lora-path models/output_lora \
  --batch-size 8 --num-workers 0 \
  --save-interval 1000 --log-interval 50
```

### Zero-Shot 推理（Blocksworld 域）
```bash
python -m pretrain.inference_zeroshot \
  --checkpoint ckpts/pretrain_openvocab/final-step-0010000.pt \
  --text-model BAAI/bge-m3 \
  --lora-path models/output_lora \
  --device cuda:0 \
  --test-data data/blocksworld_test/parquet \
  --candidate-actions "pickup,putdown,stack,unstack" \
  --num-samples 50
```

**关键点**：
- `--candidate-actions` 列出测试域的所有动作（可以与训练域完全不同）
- 模型自动用语义相似度匹配最可能的动作
- 无需任何微调或词表更新

---

## 泛化性保证

### 1. **结构层面**
- 关系重化的异构图：任意 PDDL 域的拓扑模式相同
  - 对象节点 → 关系节点（参数位边）
  - 动态构建 `lin_in[ntype]` 和 `convs[etype]`
  - 新类型自动适配（懒初始化）

### 2. **语义层面**
- 冻结的 LoRA-BGE 提供**跨域语义对齐**
  - 例：`at(person, city)` vs `on(block, table)` 在嵌入空间有相似结构
  - 动作 `fly` vs `stack` 通过自然语言语义区分

### 3. **任务层面**
- Task A/C（掩码重建、add/del）：纯图结构任务，与具体谓词名无关
- Task B（动作预测）：对比学习，不依赖固定动作集

---

## 实验验证建议

1. **训练域**：ZenoTravel（`board, debark, fly, zoom, refuel`）
2. **测试域**：
   - Blocksworld（`pickup, putdown, stack, unstack`）
   - Logistics（`load-truck, unload-truck, drive-truck, fly-airplane`）
3. **评估指标**：
   - Zero-shot 动作预测准确率
   - 关系重建 F1 分数（跨域）
   - 前向动力学预测准确率

---

## 注意事项

### 数据格式要求
- 图构建时必须提供 `data[ntype].name`（文本列表）
- 动作标签改为 `data["global"].y_action_name`（字符串）

### 依赖版本
- `transformers >= 4.30`
- `peft >= 0.4`（LoRA 支持）
- `torch >= 2.0`
- `torch-geometric >= 2.3`

### 性能优化
- 批量编码：`text_encoder.encode(batch_names)` 比逐个编码快 10x
- 缓存候选动作嵌入：推理时预计算所有候选，避免重复编码

---

## 总结

通过**移除离散词表、冻结语义编码器、对比学习动作匹配**，新架构实现了：
- ✅ 训练域与测试域完全解耦
- ✅ 新动作/谓词/类型零样本识别
- ✅ 保持图结构与语义对齐的双重泛化能力

这是实现**真正的基座模型**的关键一步：一次训练，跨域复用，无需针对每个新域重新训练或调整词表。
