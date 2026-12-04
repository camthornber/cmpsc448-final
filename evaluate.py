#runs a single demo case or evaluates the calculus checker on the testing dataset. 

import argparse
import csv 
from datetime import datetime 
import json 
import os 
from pathlib import Path 
from checker import default_model, workflows, run_case 

def load_cases(path): 
    with path.open(encoding = "utf-8") as file:
        cases = json.load(file)
    if not isinstance(cases, list) or not cases: 
        raise ValueError("dataset is empty")
    return cases 

def evaluate_case(case, model, workflow):
    result = run_case(case["problem"], case["student_steps"], model, workflow)
    return {"case_id": case["id"], "topic": case["topic"], "problem": case["problem"], "student_steps": case["student_steps"], "expected": case["expected"], **result}

#takes result for one workflow 
def summarize(results):
    verdict_hits = 0
    error_step_hits = 0
    incorrect_cases = 0
    correct_cases = 0
    incomplete_cases = 0
    false_flags = 0
    correct_abstentions = 0
    failed_cases = 0
    for row in results:
        expected = row["expected"]
        prediction = row["prediction"] or {}
        expected_verdict = expected["verdict"]
        predicted_verdict = prediction.get("verdict")
        if row["error"] is not None:
            failed_cases += 1
        if predicted_verdict == expected_verdict:
            verdict_hits += 1
        if expected_verdict == "incorrect":
            incorrect_cases += 1
            if (predicted_verdict == "incorrect" and prediction["first_error_step"] == expected["first_error_step"]):
                error_step_hits += 1
        elif expected_verdict == "correct":
            correct_cases += 1
            if predicted_verdict == "incorrect":
                false_flags += 1
        elif expected_verdict == "insufficient_information":
            incomplete_cases += 1
            if predicted_verdict == "insufficient_information":
                correct_abstentions += 1
    return {"workflow": results[0]["workflow"], "model": results[0]["model"], "cases": len(results), "failed_cases": failed_cases, "verdict_hits": verdict_hits, "verdict_accuracy": verdict_hits / len(results), "first_error_hits": error_step_hits, "incorrect_cases": incorrect_cases, "first_error_accuracy": (error_step_hits / incorrect_cases if incorrect_cases else None), "false_flags": false_flags, "correct_cases": correct_cases, "correct_abstentions": correct_abstentions, "incomplete_cases": incomplete_cases, "attempted_calls": sum(row["calls"] for row in results), "total_seconds": round(sum(row["elapsed_seconds"] for row in results), 3)}

#print a single-case demo 
def demo(case, model, workflows): 
    print(case["problem"])
    for number, step in enumerate(case["student_steps"], 1):
        print(f"{number}. {step}")
    failed = False 
    for workflow in workflows:
        row = evaluate_case(case, model, workflow)
        print(f"\n=== {workflow} ({row['calls']} calls) ===")
        for entry in row["transcript"]:
            print(f"\n{entry['role']}:")
            if "output" in entry: 
                print(json.dumps(entry["output"], indent=2))
            else: 
                print(f"Error:{entry['error']}")
                failed = True 
        print(f"Elapsed: {row['elapsed_seconds']:.3f} seconds")
        if row["setup_failed"]:
            break 
    print("\nAnswer key:")
    print(json.dumps(case["expected"], indent=2))
    return int(failed)    

#run experiment and save results 
def run_batch(cases, model, workflows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "predictions.jsonl"
    results = {workflow: [] for workflow in workflows}
    completed = set()
    stop = False

    if log_path.exists():
        with log_path.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                results[row["workflow"]].append(row)
                completed.add((row["case_id"], row["workflow"]))

    with log_path.open("a", encoding="utf-8") as file:
        for number, case in enumerate(cases, 1):
            for workflow in workflows:
                if (case["id"], workflow) in completed:
                    continue
                row = evaluate_case(case, model, workflow)
                results[workflow].append(row)
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                verdict = (row["prediction"]["verdict"] if row["prediction"] else row["error"])
                print(f"[{number}/{len(cases)}] {case['id']} {workflow}: {verdict}", flush=True)
                if row["setup_failed"]:
                    stop = True
                    break
            if stop:
                break
    summary = [summarize(rows) for rows in results.values() if rows]
    for row in summary:
        row["planned_cases"] = len(cases)
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print("\nResults:")
    for row in summary:
        print(f"{row['workflow']}: verdict {row['verdict_hits']}/{row['cases']}, "f"first error {row['first_error_hits']}/{row['incorrect_cases']}, "f"failed cases {row['failed_cases']}")
    if stop:
        print("Stopped on an API setup error. Saved results may cover only part of the dataset.")
    print(f"Saved predictions.jsonl and summary.csv in {output_dir}")
    return int(any(row["failed_cases"] for row in summary))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to dev_cases.json or test_cases.json")
    parser.add_argument("--case", help="Show the agent outputs for a single case ID")
    parser.add_argument("--workflow", choices=(*workflows, "all"), default="all")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL") or default_model)
    parser.add_argument("--output", type=Path, help="New directory for batch results")
    args = parser.parse_args()
    if not os.getenv("OPENAI_API_KEY"):
        parser.exit(1, "Set OPENAI_API_KEY before running the evaluation.\n")
    selected_workflows = workflows if args.workflow == "all" else (args.workflow,)
    try:
        cases = load_cases(args.dataset)
        if args.case:
            for case in cases:
                if case["id"] == args.case:
                    return demo(case, args.model, selected_workflows)
            parser.error(f"Case {args.case!r} was not found in {args.dataset}.")
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        output_dir = args.output or Path("results") / f"{args.dataset.stem}-{timestamp}"
        return run_batch(cases, args.model, selected_workflows, output_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Could not run evaluation: {error}\n")

if __name__ == "__main__":
    raise SystemExit(main())