#this file defines the agents, sends API requests to the model, and passes the agents' findings to the editor.
#the task is to grade taylor series homework (as in calculus ii) against a solution
#there are four agents: baseline, math checker, solution reviewer, and feedback editor
#the model used is gpt-5 mini. 

import json 
import os 
from time import perf_counter 
from urllib.error import HTTPError 
from urllib.request import Request, urlopen 

verdicts = ("correct", "incorrect", "insufficient_information")
workflows = ("baseline", "review_editor", "full")
default_model = "gpt-5-mini"

#gives the baseline, reviewer, and editor the same grading criteria 
review_prompt = """Judge the available student work against the requested task. Accept any valid method or equivalent notation. A correct answer reached through incorrect reasoning is incorrect. Report the earliest error by its given step number. For interval questions, be sure to test each finite endpoint seperately. If no error is visibile but student reasoning is missing or illegible, preventing you from verifying the work, mark it as insufficient_information. If the visible work contains an error, report that error. Set first_error_step to null for correct and insufficient_information."""
final_prompt = """Explain the verdict briefly. Put the mathematically correct result in corrected_answer regardless of student answer. If the correct answer cannot be dedtermined, write null. In student_feedback, give one or two helpful sentences aimed to help a Calculus II student in learning this concept. Use disagreement_note only if worker outputs disagree, and state which specific evidence resolves the disagreement or remains uncertain. Otherwise, set it to null."""

#agent prompts
prompts = {
    "baseline": ("Solve the given caluclus problem, then review the numbered student work" + "\n\n" + review_prompt + "\n\n" + final_prompt),
    "math_checker": """Independently solve the calculus problem from its statement. Report the answer and the key steps supporting it. For an interval of convergence, be sure to address each finite endpoint seperately. If a necessary part of the problem is missing, set answer to null and report what is missing.""",
    "solution_reviewer": ("""Review the numbered student work. Cite or paraphrase the step that supports your verdict, or describe the information missing""" + review_prompt), 
    "feedback_editor": ("""Combine the worker findings into a final assessment, then check them against the original problem and student work. Verify disputed steps directly and use mathematical evidence to resolve disagreements between agents.""" + review_prompt + final_prompt),
}

#defines field types
assessment_fields = { 
    "verdict": {"type": "string", "enum": list(verdicts)},
    "first_error_step": {"type": ["integer", "null"]}, 
    "explanation": {"type": "string"}, 
}
final_fields = {
    **assessment_fields,
    "corrected_answer": {"type": ["string", "null"]}, 
    "student_feedback": {"type": "string"}, 
    "disagreement_note": {"type": ["string", "null"]},
}
#defines which agents get which fields
role_fields = {
    "baseline": final_fields, 
    "math_checker": {"answer": {"type": ["string", "null"]}, "key_checks": {"type": "array", "items": {"type": "string"}}},
    "solution_reviewer": {**assessment_fields, "evidence":{"type": "string"}},
    "feedback_editor": final_fields,
}

#read and validate model response. this prevents the llms from losing the formatting
class ModelError(Exception): """A request or model response failed."""
class SetupError(ModelError): """An API credential, model, quota, or request config failed."""

#extracts the model's JSON from the API response. 
def read_response(response): 
    parts = [] 
    for item in response.get("output", []):
        if item.get("type") == "message": 
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    parts.append(content["text"])
    result = json.loads("".join(parts))
    return result 

#checks project-specific rules, such as step count
def validate_output(role, result, step_count):
    fields = role_fields[role]
    if result.keys() != fields.keys():
        raise ModelError(f"{role} returned unexpected or missing fields.")
    if role != "math_checker":
        verdict = result["verdict"]
        step = result["first_error_step"]
        if verdict not in verdicts:
            raise ModelError(f"{role} returned an unknown verdict.")
        if verdict == "incorrect":
            if type(step) is not int or not 1 <= step <= step_count: 
                raise ModelError(f"{role} must give a valid 1-based error step.")
        elif step is not None:
            raise ModelError(f"{role} must use null for the error step on {verdict}.")

#send API request 
def call_model(model, role, inputs):
    fields = role_fields[role]
    payload = {"model": model, "store": False, "instructions": prompts[role], "input": json.dumps(inputs, ensure_ascii=False),  "max_output_tokens": 3000,
               "text":{ "format": {"type": "json_schema", "name": role, "strict": True,
                                   "schema":{"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}}}}
    request = Request("https://api.openai.com/v1/responses", data=json.dumps(payload).encode("utf-8"),
                      headers={"Authorization":"Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"}, method="POST") 
    with urlopen(request, timeout=500) as response: 
        body = json.load(response)
    result = read_response(body)
    validate_output(role, result, len(inputs.get("student_steps", [])))
    return result

#run one case in the api
def run_case(problem, student_steps, model, workflow):
    started = perf_counter()
    transcript = [] 
    prediction = None 
    inputs = {"problem": problem, "student_steps":[f"{number}. {step}" for number, step in enumerate(student_steps, 1)]}
    def ask(role, role_inputs):
        """Run only one role and save its output or error for the TA demo."""
        call_started = perf_counter()
        entry = {"role": role}
        transcript.append(entry)
        try:
            entry["output"] = call_model(model, role, role_inputs)
            return entry["output"]
        except ModelError as error:
            entry["error"] = str(error)
            raise
        finally:
            entry["elapsed_seconds"] = round(perf_counter() - call_started, 3)
    error_message = None 
    setup_failed = False
    try:
        if workflow == "baseline": 
            prediction = ask("baseline", inputs)
        else: 
            findings = {}
            if workflow == "full":
                findings["math_checker"] = ask("math_checker", {"problem": problem})
            findings["solution_reviewer"] = ask("solution_reviewer", inputs)
            prediction = ask("feedback_editor", {**inputs, "worker_findings": findings})
    except ModelError as error: 
        error_message = str(error)
        setup_failed = isinstance(error, SetupError)
    return {"workflow": workflow, "model": model, "prediction": prediction, "transcript": transcript, "calls": len(transcript), "elapsed_seconds": round(perf_counter() - started, 3), "error": error_message, "setup_failed": setup_failed}
