"""
main.py

Main entrypoint for HackerRank Orchestrate Message Notification Router.
Loads datasets, routes each message in messages.csv through the decision pipeline,
and writes the predictions to output.csv.
"""

import os
import time
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

from data_loader import load_dataset
from pipeline import process_message

# 1. Load environment variables
load_dotenv()

# 2. Initialize Groq client safely
api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key) if api_key else None

# 3. Define Models (llama-3.1-8b-instant provides high rate limits for batch runs)
TEXT_MODEL = "llama-3.1-8b-instant"
VISION_MODEL = "llama-3.2-11b-vision-preview"
AUDIO_MODEL = "whisper-large-v3-turbo"

# 4. Define dataset paths
DATASET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../dataset"))
MESSAGES_PATH = os.path.join(DATASET_DIR, "messages.csv")
OUTPUT_PATH = os.path.join(DATASET_DIR, "output.csv")


def main():
    print(f"Loading datasets from {DATASET_DIR}...")
    datasets = load_dataset(DATASET_DIR)

    if not os.path.exists(MESSAGES_PATH):
        raise FileNotFoundError(f"Could not find input file: {MESSAGES_PATH}")

    # Read CSV and clean NaN values globally
    messages_df = pd.read_csv(MESSAGES_PATH)
    messages_df = messages_df.fillna("")
    print(f"Loaded {len(messages_df)} messages to route.")

    results = []

    for idx, row in messages_df.iterrows():
        msg_id = row.get("message_id", f"msg_{idx}")

        # Correct argument order: ds, msg, client, text_model, vision_model, audio_model
        decision = process_message(
            datasets,
            row,
            client,
            TEXT_MODEL,
            VISION_MODEL,
            AUDIO_MODEL,
        )

        # Append structured row for output.csv
        results.append({
            "message_id": msg_id,
            "action": decision["action"],
            "message_type": decision["message_type"],
            "reason": decision["reason"],
            "confidence": decision["confidence"],
            "evidence_message_ids": decision["evidence_message_ids"],
        })

        print(f"[{idx+1}/{len(messages_df)}] {msg_id} -> {decision['action']} ({decision['message_type']})")

        # Small pause to maintain stable API rate limits during batch processing
        time.sleep(0.3)

    # Save to CSV
    output_df = pd.DataFrame(results)
    output_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\n Success! Processed {len(output_df)} messages and saved predictions to:\n{OUTPUT_PATH}")


if __name__ == "__main__":
    main()