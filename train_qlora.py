import os
# Força o Python a usar UTF-8 nativamente para leitura de arquivos
os.environ["PYTHONUTF8"] = "1" 
# Função para formatar o texto usando suas colunas
def formatting_prompts_func(example):
    # Junta o "prompt" com a "response"
    text = f"Instrução: {example['prompt']}\nResposta: {example['response']}"
    return {"text": text}
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset
# 1. Configuração de Quantização 4-bits 
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=False,
)

model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0" # 
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    quantization_config=bnb_config, 
    device_map="auto"
)

# 2. Configuração do LoRA 
peft_config = LoraConfig(
    r=64, 
    lora_alpha=16, 
    lora_dropout=0.1, 
    task_type="CAUSAL_LM",
)

# 3. Argumentos de Treinamento e Otimização
training_args = SFTConfig( 
    output_dir="./resultados",
    per_device_train_batch_size=1, 
    optim="paged_adamw_32bit", 
    learning_rate=2e-4,
    lr_scheduler_type="cosine", 
    warmup_ratio=0.03, 
    save_strategy="steps", 
    save_steps=10, 
    logging_steps=1, 
    max_steps=10, 
    dataset_text_field="text",
    use_cpu=True,
    fp16=False,
    bf16=False, 
)

# 4. Inicialização do Trainer 
dataset = load_dataset('json', data_files='train.jsonl', split='train')

dataset = dataset.map(formatting_prompts_func, remove_columns=["prompt", "response"])
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    args=training_args
)

# Executar e Salvar Adaptador 
trainer.train()
trainer.model.save_pretrained("./modelo_final_lora")