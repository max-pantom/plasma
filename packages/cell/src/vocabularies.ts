// Vocabularies that Cell.load can fetch by name. They are downloaded, not bundled, and the download is checked
// against the SHA-256 below. The Hugging Face URLs are pinned to a revision; the two tiktoken files are the ones
// tiktoken itself downloads from OpenAI's storage (no revisions there, so the checksum is the pin).
// Llama 3 is deliberately not here (its licence does not allow redistribution); to use it, load your own copy by URL or bytes.
export const VOCABULARIES: Readonly<Record<string, { file: string; url: string; sha256: string; licence: string }>> = Object.freeze({
  "gpt2": Object.freeze({
    file: "gpt2.tokenizer.json",
    url: "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json",
    sha256: "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    licence: "MIT",
  }),
  "qwen2.5": Object.freeze({
    file: "qwen2.5.tokenizer.json",
    url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer.json",
    sha256: "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    licence: "Apache-2.0",
  }),
  "cl100k": Object.freeze({
    file: "cl100k_base.tiktoken",
    url: "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
    sha256: "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    licence: "not stated by OpenAI (fetched, never bundled)",
  }),
  "o200k": Object.freeze({
    file: "o200k_base.tiktoken",
    url: "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
    sha256: "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    licence: "not stated by OpenAI (fetched, never bundled)",
  }),
});

export const ALIASES: Readonly<Record<string, string>> = Object.freeze({
  "gpt-4o": "o200k",
  "gpt-4": "cl100k",
  "gpt-3.5": "cl100k",
});
