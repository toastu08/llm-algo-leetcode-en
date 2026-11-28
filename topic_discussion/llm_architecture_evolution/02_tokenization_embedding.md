# 02 Tokenization and Embedding

## Learning Questions

Why does the same piece of text occupy different context lengths in two models? A tokenizer first splits text into tokens according to fixed rules and assigns them IDs, and the model then looks up an embedding table to obtain vectors. Splitting, numbering, and table lookup must form a matched set; otherwise, the same text becomes different inputs or incorrect features.

## Core Mechanism

### How vocabulary coverage and sequence length balance

Whole-word splitting often requires a very large vocabulary, and words not in the vocabulary still need extra handling; character or byte splitting uses smaller units and usually produces longer sequences. Subword tokenization strikes a compromise between vocabulary size and sequence length using composable fragments, and the specific fragments are determined by the training corpus and the splitting rules.

| Representation granularity | Advantage | Main cost |
|:---|:---|:---|
| Word level | Shorter sequences and intuitive semantic units | Vocabulary bloat and poor coverage of rare words and multiple languages |
| Subword | A better balance between vocabulary and length; mature engineering practice | Splitting still depends on the training corpus and rules |
| Character / byte | Fine-grained representation; byte encoding can cover any byte sequence | The character table still needs to cover the input, and fine-grained sequences are usually longer |

![From text to model state: splitting, numbering, table lookup, and Transformer block input](../../docs/public/topic_discussion/llm_architecture_evolution/token_embedding_flow.svg)

### How token IDs enter the model

Let the vocabulary size be $V$ and the hidden dimension be $d$; the embedding table has shape $V\times d$, and a token with ID $j$ reads row $j$. Token IDs 3 and 7 thus become two $d$-dimensional vectors, and a batch input is then organized into a "batch, sequence position, feature" tensor. The `vocab_size` and `hidden_size` configuration entries correspond to $V$ and $d$, respectively. The input embedding and the output vocabulary head may also share weights, while the position mechanism continues to let order participate in model computation.

Sequence start, end, and padding often use special tokens such as BOS, EOS, and PAD, respectively; the chat template also specifies role markers and how messages are concatenated. These IDs, the truncation direction, the padding rules, and the number of embedding rows together form the input contract. Changing any one of them can make the same text correspond to different prediction targets, stopping conditions, or computation lengths.

| Contract object | Fact that must be fixed | Direct impact after drift |
|:---|:---|:---|
| Tokenizer asset | Vocabulary, merge rules, normalization rules, and version | Token sequences and lengths change |
| Special token | BOS, EOS, PAD, and dialogue boundary IDs | Incorrect stopping conditions, padding masks, or supervision boundaries |
| Chat template | Role markers and message concatenation rules | Training format and inference input become inconsistent |
| Embedding / output head | `vocab_size × hidden_size` and the weight-sharing relationship | Load failure, untrained tokens, or a misaligned output space |

## Selection Conditions and Verification Evidence

When comparing models, you must record the tokenizer version, template, token count, and context truncation strategy together. The same text may produce different lengths under different tokenizers, which in turn changes the training token budget, KV Cache capacity, prefill latency, and billing results; character counts cannot replace token counts when comparing context cost.

To revisit the attention input, read [Part 00 · 16](../../00_Prerequisites/16_Attention_Mechanism_Intro.ipynb); the input contract is verified in [Part 02 · 00](../../02_PyTorch_Algorithms/00_PyTorch_Warmup.ipynb) and connected to the complete Transformer block in [Part 02 · 05](../../02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb).

## Related Reading

- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
- [SentencePiece](https://arxiv.org/abs/1808.06226)
- [ByT5](https://arxiv.org/abs/2105.13626)
