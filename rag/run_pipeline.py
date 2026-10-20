
"""Run PDF ingestion, chunking, embedding, and indexing as an offline job.

Compose's indexing profile runs this script with /app as the working directory.
Normal application startup can restore a database snapshot without running it.
"""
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
# Stop before the next step if a subprocess fails. Files or database batches
# already written by earlier work are not rolled back automatically.
# --------------------------------------------------

def main():
    """Execute each script with this environment's Python and propagate failures."""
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
