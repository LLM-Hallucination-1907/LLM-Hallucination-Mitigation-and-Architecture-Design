# Import the Hugging Face dataset loader and pandas table library
from datasets import load_dataset
import pandas as pd

# 1. Download the "test" portion of the RAGTruth dataset from Hugging Face
print("Downloading RAGTruth test dataset...")
dataset = load_dataset("wandb/RAGTruth-processed", split="test")

# 2. Convert the downloaded data into a table (DataFrame)
df = pd.DataFrame(dataset)

# 3. Filter for Question-Answering ("QA") rows and keep only the first 50 rows so it runs fast
qa_df = df[df["task_type"] == "QA"].head(50) if "task_type" in df.columns else df.head(50)

# 4. Save those 50 rows into a local spreadsheet file named "ragtruth_sample.csv"
qa_df.to_csv("ragtruth_sample.csv", index=False)
print(f"Saved {len(qa_df)} test samples to ragtruth_sample.csv!")

# 5. Print the first question and the first 200 characters of its reference text to verify it worked
print("\n--- Sample Entry ---")
print("Question/Query:", qa_df.iloc[0]["query"])
print("Context Snippet:", str(qa_df.iloc[0]["context"])[:200], "...")
