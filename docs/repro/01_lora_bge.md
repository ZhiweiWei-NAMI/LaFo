# 01. Ontology LoRA-BGE

## Purpose

Fine-tune BGE on ontology hierarchy/text pairs used by LaFo semantic alignment.

## Commands

```bash
# 1) Build train pairs from ontology TTL files
python -m semantic_encoder_finetune.build_train_data

# 2) LoRA fine-tune BGE (default output: models/output_lora)
python -m semantic_encoder_finetune.train \
  --data-path data/train_data.jsonl \
  --output-dir models/output_lora \
  --model-name BAAI/bge-m3 \
  --device cuda:0
```

## Outputs

- `data/train_data.jsonl`
- `models/output_lora/adapter_model.safetensors`
- `models/output_lora/hyper_head.pt`

## Related Code

- Data builder: `semantic_encoder_finetune/build_train_data.py`
- Trainer: `semantic_encoder_finetune/train.py`
- Model definition: `semantic_encoder_finetune/modeling.py`
