# Fine-Tuning Qwen3-ASR

This document outlines the procedures for fine-tuning the Qwen3-ASR model and creating datasets automatically.

## 1. Single Dataset Fine-tuning
To fine-tune on a single dataset, use the `qwen3_asr_sft.py` script and pass your JSONL file to `--train_file`.

```bash
python qwen3_asr_sft.py \
  --model_path Qwen/Qwen3-ASR-1.7B \
  --train_file ./data/train.jsonl \
  --output_dir ./qwen3-asr-finetuning-out \
  --batch_size 32 \
  --grad_acc 4 \
  --lr 2e-5 \
  --epochs 1 \
  --save_steps 200 \
  --save_total_limit 5
```

## 2. Multiple Datasets Fine-tuning
If you have multiple JSONL datasets, you can fine-tune on all of them simultaneously by providing a comma-separated list of files to `--train_file`.

```bash
python qwen3_asr_sft.py \
  --model_path Qwen/Qwen3-ASR-1.7B \
  --train_file ./data/train1.jsonl,./data/train2.jsonl,./data/train3.jsonl \
  --output_dir ./qwen3-asr-finetuning-out \
  --batch_size 32 \
  --grad_acc 4 \
  --lr 2e-5 \
  --epochs 1
```

## 3. Creating Datasets Automatically
You can automatically transcribe an existing directory of audio files into a fine-tuning dataset (JSONL format) using the `create_dataset.py` script. This script utilizes the `google-genai` SDK and the `gemini-3.1-pro` model to accurately transcribe your audio files. It also uses the Google GenAI Batch API to process multiple files efficiently and reduce costs.

### Prerequisites
Install the required Google GenAI SDK:
```bash
pip install google-genai
```

You must have a Google Gemini API Key. You can pass it via the `--api_key` argument or set the `GEMINI_API_KEY` environment variable.

### Usage
Run the `create_dataset.py` script by specifying your input directory containing the audio files and the desired output JSONL file path.

```bash
export GEMINI_API_KEY="your-api-key"

python create_dataset.py \
  --input_dir ./my_audio_files \
  --output_file ./my_dataset.jsonl
```

### Advanced Usage
If you want to use a different language prefix for your transcriptions, you can pass the `--language_prefix` argument (e.g., `"language English<asr_text>"`).

```bash
python create_dataset.py \
  --input_dir ./my_audio_files \
  --output_file ./my_dataset.jsonl \
  --language_prefix "language English<asr_text>"
```
