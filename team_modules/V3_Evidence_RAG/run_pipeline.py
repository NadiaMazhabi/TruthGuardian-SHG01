import argparse
from src.pipeline import run_dataset

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Truth Guardian Evidence Retrieval and RAG.")
    parser.add_argument("--input", required=True, help="Path to input JSON file.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    report = run_dataset(args.input, args.config, args.output)
    print("INDEX REPORT:", report[0])
    print("JSON OUTPUT:", report[1])
    print("CSV OUTPUT:", report[2])
    print("RUN REPORT:", report[3])
