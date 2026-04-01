# Laboratório 6: Tokenização BPE e WordPiece

Este projeto explora as camadas de processamento de texto que antecedem o Transformer, focando em algoritmos de sub-palavras.

## Estrutura do Projeto

1. BPE "From Scratch": Implementação manual do algoritmo Byte Pair Encoding. O código demonstra como pares de caracteres frequentes (como 'e' e 's') são fundidos iterativamente para formar unidades maiores ('es'), otimizando o vocabulário.
2. WordPiece (BERT): Utilização do tokenizador bert-base-multilingual-cased para observar a fragmentação de palavras complexas em português e inglês.
3. Leitura de Dados O script está configurado para ler datasets no formato .jsonl (como train.jsonl), extraindo chaves de texto e convertendo-as em unidades compreensíveis pelo modelo.

## Relatório de Análise: O significado de "##"

Ao tokenizar palavras longas ou raras, como "inconstitucionalmente", o tokenizador do BERT gera sub-unidades precedidas por dois sinais de cerquilha.

- O que significam? Os sinais ## indicam que aquele token é uma continuação de uma palavra anterior e não o início de uma nova palavra. Isso preserva a estrutura morfológica durante a reconstrução do texto.
- Por que usar sub-palavras? Esta abordagem impede que o modelo "trave" ou retorne um erro ao encontrar termos desconhecidos. Em vez de tratar uma palavra nova como um símbolo único de "erro" ([UNK]), o modelo a divide em fragmentos que ele já conhece (prefixos, radicais e sufixos), permitindo que ele infira o significado de termos técnicos ou neologismos por meio de suas partes constituintes.

## Como Executar

1. Instale as dependências:
   ```bash
   pip install transformers torch

## Uso de Inteligência Artificial:

A lógica conceitual do algoritmo BPE e a integração com a biblioteca `transformers` foram validadas manualmente para garantir o entendimento do processo.

Abaixo estão os principais trechos onde a IA foi utilizada como ferramenta de aceleração:

### 1. Manipulação de Strings com Regex (BPE)
A IA foi utilizada para construir a expressão regular dentro da função mesclar_vocabulario. O uso do re.escape e do lookaround (lookbehind e lookahead) foi sugerido pela IA para garantir que apenas os pares exatos isolados fossem mesclados, evitando a substituição acidental de substrings dentro de palavras maiores.

## Código Boilerplate para Leitura de dataset

Para a Tarefa 2, a IA gerou o template básico para a leitura eficiente de arquivos .jsonl linha a linha, evitando sobrecarga de memória ao processar o dataset e extraindo diretamente a chave de idioma necessária.