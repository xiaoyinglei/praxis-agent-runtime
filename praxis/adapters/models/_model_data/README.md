# DeepSeek V4.1 Flash input accounting

The tokenizer data and the prompt renderer are from
[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518).
See [the upstream MIT license](DEEPSEEK-LICENSE).

| Upstream file | SHA-256 of the upstream bytes |
| --- | --- |
| `encoding/encoding.py` | `13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2` |
| `tokenizer.json` | `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b` |

The renderer preserves the upstream source with local lint annotations.
The tokenizer JSON is stored with deterministic gzip compression.
Praxis uses the model's encoder locally for input accounting, including the
schema and conversation rendering around tool calls. Provider usage settles
each completed request.
