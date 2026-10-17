
import subprocess
import sys


# --------------------------------------------------
# 1. Define the RAG indexing pipeline
#
# The original PDFs are tracked by DVC and stored
# remotely in Google Cloud Storage.
#
# This script assumes the PDFs have already been
# restored to /app/data/raw.
# --------------------------------------------------

PIPELINE_STEPS = [
    "ingest.py",
    "chunk.py",
    "embed.py",
    "load.py",
]


# --------------------------------------------------
# 2. Execute each pipeline step sequentially
#
# Stop immediately if any step fails, preventing
# incomplete data from being loaded into ChromaDB.
# --------------------------------------------------

def main():
    for script in PIPELINE_STEPS:
        print(f"Running {script}...", flush=True)

        subprocess.run(
            [sys.executable, script],
            check=True,
        )

    print("RAG indexing pipeline completed successfully!", flush=True)


# --------------------------------------------------
# 3. Start the pipeline
# --------------------------------------------------

if __name__ == "__main__":
    main()
