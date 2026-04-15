# Laboratório 07: Especialização de LLMs com LORA e QLORA

**Instituição:** Instituto iCEV  
**Disciplina:** Tópicos de IA 
**Autor:** André Belarmino Rodrigues da Rocha

Partes geradas/complementadas com IA, revisadas por André Belarmino Rodrigues da Rocha.

##  Objetivo do Projeto
Este repositório contém a implementação de um pipeline completo de fine-tuning de um Modelo de Linguagem de Grande Escala (LLM). O projeto utiliza técnicas de eficiência de parâmetros (PEFT/LoRA) e quantização em 4-bits (QLoRA) para viabilizar o treinamento em ambientes com hardwares limitados (apenas CPU ou GPUs menores).

Para fins de demonstração em ambiente local (CPU), o modelo original `Llama 2 7B` foi substituído pelo `TinyLlama-1.1B-Chat-v1.0`.

---

## Dependências e Instalação

Para executar este projeto, você precisará do Python 3 instalado e das bibliotecas abaixo. 

Abra o seu terminal e instale as dependências executando o seguinte comando:

```bash
pip install openai pandas scikit-learn torch transformers peft trl datasets bitsandbytes accelerate
```

## Orientações:
### Passo 1(Geração do Dataset sintético):

Nesta etapa, o script se conectará à API da OpenAI para gerar 50 instruções e respostas baseadas no domínio escolhido para a especialização do modelo.

Abra o arquivo generate_data.py.

Na linha client = OpenAI(api_key="SUA_CHAVE_AQUI"), substitua o texto pela sua chave real da OpenAI.

Execute o script no terminal:

Bash
python generate_data.py
Aguarde a finalização. O script criará dois arquivos na raiz do projeto: train.jsonl (90% dos dados) e test.jsonl (10% dos dados).

### Passo 2:

Nesta etapa, o script fará o download do modelo base, aplicará a quantização em 4-bits e iniciará o treinamento adaptativo.

Para evitar erros de codificação de texto no Windows ao ler os templates internos da biblioteca Hugging Face.

Execute o comando abaixo no terminal:

Bash
python -X utf8 train_qlora.py