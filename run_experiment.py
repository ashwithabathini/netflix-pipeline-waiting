"""Run the pipeline waiting-vs-compute experiment and save results."""
import json
import os

from pipeline.simulate import summarize

if __name__ == "__main__":
    summary = summarize()
    os.makedirs("results", exist_ok=True)
    with open("results/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    for key, value in summary.items():
        print(f"{key}: {value}")
