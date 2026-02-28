import argparse
import glob
import json
import os
import time

from google import genai
from google.genai import types

def parse_args():
    parser = argparse.ArgumentParser(description="Create a fine-tuning dataset using Google GenAI Batch API.")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing audio files.")
    parser.add_argument("--output_file", type=str, required=True, help="Output JSONL dataset file.")
    parser.add_argument("--api_key", type=str, default=None, help="Google Gemini API Key.")
    parser.add_argument("--model", type=str, default="gemini-3.1-pro", help="Gemini model to use.")
    parser.add_argument("--prompt", type=str, default="Transcribe the following audio accurately without adding formatting. Just the text.", help="Prompt for transcription.")
    parser.add_argument("--language_prefix", type=str, default="language None<asr_text>", help="Prefix to add to the transcriptions (e.g., 'language English<asr_text>').")
    return parser.parse_args()

def main():
    args = parse_args()

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("API key must be provided via --api_key or GEMINI_API_KEY environment variable.")

    client = genai.Client(api_key=api_key)

    # Collect audio files
    audio_extensions = ["*.wav", "*.mp3", "*.flac", "*.m4a", "*.ogg"]
    audio_files = []
    for ext in audio_extensions:
        audio_files.extend(glob.glob(os.path.join(args.input_dir, ext)))

    if not audio_files:
        print(f"No audio files found in {args.input_dir}")
        return

    print(f"Found {len(audio_files)} audio files. Uploading...")

    uploaded_files = []
    for file_path in audio_files:
        print(f"Uploading {file_path}...")
        uploaded_file = client.files.upload(file=file_path)

        # Wait until the file is active
        while True:
            file_info = client.files.get(name=uploaded_file.name)
            if file_info.state.name == "PROCESSING":
                time.sleep(2)
            elif file_info.state.name == "ACTIVE":
                break
            else:
                raise RuntimeError(f"File {file_path} failed to process: {file_info.state.name}")

        uploaded_files.append((uploaded_file, file_path))

    print("All files uploaded. Creating batch job...")

    requests = []
    for uploaded_file, file_path in uploaded_files:
        request = types.InlinedRequest(
            model=args.model,
            contents=[uploaded_file, args.prompt],
            metadata={"filename": file_path} # Store local filepath to map back later
        )
        requests.append(request)

    job = client.batches.create(
        model=args.model,
        src=requests
    )

    print(f"Batch job {job.name} created. Polling for completion...")

    while True:
        job = client.batches.get(name=job.name)
        state_str = job.state.name

        if state_str == "JOB_STATE_SUCCEEDED":
            print("Batch job succeeded!")
            break
        elif state_str in ["JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"]:
            raise RuntimeError(f"Batch job failed with state: {state_str}. Error: {job.error}")

        print(f"Current state: {state_str}. Waiting 10 seconds...")
        time.sleep(10)

    print(f"Job completed. Writing to {args.output_file}...")

    # The order of inlinedResponses matches the order of inlinedRequests
    # Or map it using index if available
    responses = job.dest.inlined_responses
    if not responses:
        raise ValueError("No responses were returned by the batch job.")

    with open(args.output_file, 'w', encoding='utf-8') as out_f:
        for req, resp in zip(requests, responses):
            local_path = req.metadata.get("filename")

            # Extract text from the response
            # Response structure is an InlinedResponse
            # Can be accessed via resp.response.candidates[0].content.parts[0].text
            try:
                gen_resp = resp.response
                transcription = gen_resp.candidates[0].content.parts[0].text.strip()
            except (AttributeError, IndexError, TypeError):
                transcription = ""
                print(f"Warning: Failed to extract text for {local_path}. Response Error: {resp.error}")

            result_entry = {
                "audio": local_path,
                "text": f"{args.language_prefix}{transcription}"
            }
            out_f.write(json.dumps(result_entry, ensure_ascii=False) + "\n")

    print(f"Successfully created dataset at {args.output_file}!")

if __name__ == "__main__":
    main()
