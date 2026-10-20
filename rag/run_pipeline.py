
import subprocess
import sys


# --------------------------------------------------
# 1. Define the RAG indexing pipeline
# --------------------------------------------------

PIPELINE_STEPS = [
    "ingest.py",
    "chunk.py",
    "embed.py",
    "load.py",
]


# --------------------------------------------------
# 2. Execute each pipeline step sequentially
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
