#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
models=${MODELS:-/Users/mac/Desktop/code/plasma/data/models}
work=${QUALITY_WORK:-build/quality}
mkdir -p "$work" "$models/quality-qwen-fp16"
fetch() {
    url=$1
    dest=$2
    if [ ! -s "$dest" ]; then
        tools/quality/heavy.sh curl --fail --location --silent --show-error --max-time 150 \
            --continue-at - "$url" -o "$dest.part"
        mv "$dest.part" "$dest"
    fi
}
df -h "$models" "$work"
hf=https://huggingface.co
test=test-00000-of-00001.parquet
fetch "$hf/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-fp16.gguf" "$models/quality-qwen-fp16/A.gguf"
fetch "$hf/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/$test" "$work/wiki.parquet"
fetch "$hf/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/$test" "$work/arc.parquet"
fetch "$hf/datasets/google-research-datasets/mbpp/resolve/4bb6404fdc6cacfda99d4ac4205087b89d32030c/sanitized/$test" "$work/mbpp.parquet"
fetch https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz "$work/flores.tar.gz"
