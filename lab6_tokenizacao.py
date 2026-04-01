import collections
import re
import json
from transformers import AutoTokenizer


# Tarefa 1: O Motor de Frequências (BPE do Zero)

def obter_estatisticas(vocabulario):
 
    pares = collections.defaultdict(int)
    for palavra, freq in vocabulario.items():
        simbolos = palavra.split()
        for i in range(len(simbolos)-1):
            pares[simbolos[i], simbolos[i+1]] += freq
    return pares

def mesclar_vocabulario(par, vocab_entrada):

    vocab_saida = {}
    padrao = re.escape(' '.join(par))
    p = re.compile(r'(?<!\S)' + padrao + r'(?!\S)')
    novo_par = ''.join(par)
    for palavra in vocab_entrada:
        nova_palavra = p.sub(novo_par, palavra)
        vocab_saida[nova_palavra] = vocab_entrada[palavra]
    return vocab_saida

# Inicialização estrita do corpus de treinamento (conforme PDF)
vocab = {
    'l o w </w>': 5,
    'l o w e r </w>': 2,
    'n e w e s t </w>': 6,
    'w i d e s t </w>': 3
}

print("Tarefa 1: Evolução do BPE")
num_merges = 10
for i in range(num_merges):
    pares = obter_estatisticas(vocab)
    if not pares:
        break
    melhor_par = max(pares, key=pares.get)
    vocab = mesclar_vocabulario(melhor_par, vocab)
    print(f"Merge {i+1}: {melhor_par} -> {''.join(melhor_par)} | Novo Vocab: {vocab}")


# Tarefa 2: Leitura de Dataset (.jsonl) e Tokenização Real


def carregar_exemplos_jsonl(caminho_arquivo, n=5):
    """Lê as primeiras n linhas de um arquivo .jsonl."""
    exemplos = []
    try:
        with open(caminho_arquivo, 'r', encoding='utf-8') as f:
            for i, linha in enumerate(f):
                if i >= n: break
                dados = json.loads(linha)
                exemplos.append(dados['en']) # Foco no texto em inglês
    except FileNotFoundError:
        print(f"\nAviso: Arquivo {caminho_arquivo} não encontrado.")
    return exemplos


# Tarefa 3: Explorando o WordPiece (Hugging Face)


print("\n--- TAREFA 3: Tokenizador BERT (WordPiece) ---")

# Instanciando o tokenizador multilíngue do BERT
tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

# Frase de teste para forçar particionamento morfológico
frase_teste = "Os hiper-parâmetros do transformer são inconstitucionalmente difíceis de ajustar."

tokens = tokenizer.tokenize(frase_teste)
ids = tokenizer.convert_tokens_to_ids(tokens)

print(f"Frase original: {frase_teste}")
print(f"Tokens resultantes: {tokens}")
print(f"IDs numéricos: {ids}")

# Teste com o dataset fornecido (train.jsonl)
print("\n--- Exemplo de Tokenização do Dataset (train.jsonl) ---")
frases_dataset = carregar_exemplos_jsonl('train.jsonl', n=2)
for frase in frases_dataset:
    print(f"Original: {frase}")
    print(f"Tokens:   {tokenizer.tokenize(frase)}\n")