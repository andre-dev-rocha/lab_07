from openai import OpenAI
import json
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Instancie o cliente da OpenAI
client = OpenAI(api_key="CHAVE_DE_API_AQUI")

def gerar_dados(dominio, quantidade=50):
    dataset = []
    prompt_sistema = f"Você é um especialista em {dominio}. Gere pares de pergunta e resposta curta."
    
    for i in range(quantidade):
        # 2. A chamada da API agora é feita através do cliente
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": prompt_sistema},
                {"role": "user", "content": "Gere um par de instrução (prompt) e resposta (response)."}
            ]
        )
        # O caminho para extrair o texto continua igual
        texto = response.choices[0].message.content
        dataset.append({"prompt": f"Pergunta sobre {dominio} {i}", "response": texto})
    
    return dataset

# Gerar e Salvar
dados = gerar_dados("Direito Constitucional Brasileiro") # Substitua pelo seu domínio se quiser
df = pd.DataFrame(dados)
train, test = train_test_split(df, test_size=0.1) # Divisão 90/10 exigida no lab

train.to_json("train.jsonl", orient="records", lines=True)
test.to_json("test.jsonl", orient="records", lines=True)