#!/usr/bin/env python3
"""
Experiment: Base model + Python execution tool on competition math (MATH dataset)

Instead of a simple calculator, the model gets a full Python interpreter.
When it writes <EXECUTE>code</EXECUTE>, we run the code and paste the output
back as <OUTPUT>result</OUTPUT>. The model can use this to compute, verify,
brute-force, plot strategies, etc.

This is "thinking with code" — the approach used by reasoning models like o1,
but here we're doing it with a pure pretrained base model and no RL.

GPT-4.1 designs the prompt harness and iterates based on failures.

Dataset: MATH (Hendrycks) — competition-level math, levels 1-5
Answers can be integers, fractions, expressions, etc.

Usage:
    uv run python run_math_python.py
"""

import json
import os
import re
import subprocess
import time
import urllib.request
from datasets import load_dataset
from openai import OpenAI


# ============================================================
# SETTINGS
# ============================================================

GPT_MODEL = "gpt-4.1"
TRAIN_SIZE = 15                 # problems GPT-4.1 sees failures from
VAL_SIZE = 15                   # held-out problems to measure generalization
NUM_ROUNDS = 20
TEST_SIZE = 200                 # final test on test split
MAX_TOKENS = 1024               # longer — competition math needs more reasoning
TEMPERATURE = 0.3
STOP_SIGNAL = "*raises hand*"
MAX_EXECUTIONS = 5              # max Python executions per problem
PYTHON_TIMEOUT = 10             # seconds per code execution


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

RUN_NAME = time.strftime("math_python_%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join("output", RUN_NAME)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Saving all results to: {OUTPUT_DIR}/")
print()


# ============================================================
# CONNECT TO OUR SERVERS
# ============================================================

server_info = {}
with open("server_info.txt") as f:
    for line in f:
        if "=" in line:
            key, value = line.strip().split("=", 1)
            server_info[key] = value

BASE_URL = f"http://{server_info['HOST']}:{server_info['PORT']}"
BASE_MODEL = server_info["MODEL"]

gpt_client = OpenAI()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def ask_gpt41(system_message, user_message):
    """Send a message to GPT-4.1 and get its response back."""
    response = gpt_client.chat.completions.create(
        model=GPT_MODEL,
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
        temperature=0.7,
        max_tokens=4096,
    )
    return response.choices[0].message.content


def ask_base_model(prompt, stop_sequences=None):
    """Send text to the base model and get its continuation."""
    if stop_sequences is None:
        stop_sequences = [STOP_SIGNAL]
    payload = {
        "model": BASE_MODEL,
        "prompt": prompt,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": 0.95,
        "stop": stop_sequences,
    }
    data = json.dumps(payload).encode()
    request = urllib.request.Request(
        f"{BASE_URL}/v1/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.loads(response.read().decode())
    return result["choices"][0]["text"]


def execute_python(code):
    """Run Python code in a subprocess and return stdout + any errors."""
    try:
        result = subprocess.run(
            ["python3", "-c", code],
            capture_output=True,
            text=True,
            timeout=PYTHON_TIMEOUT,
        )
        output = result.stdout
        if result.returncode != 0:
            error_lines = result.stderr.strip().split("\n")
            last_error = error_lines[-1] if error_lines else "unknown error"
            output += "\nERROR: " + last_error
        return output.strip() if output.strip() else "(no output)"
    except subprocess.TimeoutExpired:
        return "ERROR: code timed out after %d seconds" % PYTHON_TIMEOUT


def solve_with_python(initial_prompt):
    """
    Let the base model solve a problem using Python as a tool.

    The model generates text. When it writes <EXECUTE>code</EXECUTE>,
    we run the code and paste the output back as <OUTPUT>result</OUTPUT>.
    This repeats until the model writes *raises hand* or we hit the limit.
    """
    context = initial_prompt
    full_model_output = ""

    for step in range(MAX_EXECUTIONS + 1):
        # Generate until </EXECUTE> or *raises hand*
        completion = ask_base_model(
            context,
            stop_sequences=["</EXECUTE>", STOP_SIGNAL],
        )

        full_model_output += completion
        context += completion

        # Did the model write code to execute?
        if "<EXECUTE>" in completion:
            # Extract the code after <EXECUTE>
            code_start = completion.rfind("<EXECUTE>") + len("<EXECUTE>")
            code = completion[code_start:].strip()

            # Run it
            output = execute_python(code)

            # Paste the result back
            result_text = f"</EXECUTE>\n<OUTPUT>\n{output}\n</OUTPUT>\n"
            full_model_output += result_text
            context += result_text
        else:
            # Model is done
            break

    return full_model_output


# ============================================================
# ANSWER EXTRACTION AND COMPARISON
# ============================================================

def extract_boxed(text):
    """Extract the answer from \\boxed{...} in a MATH solution.
    Handles nested braces like \\boxed{\\frac{1}{4}}."""
    idx = text.rfind("\\boxed")
    if idx == -1:
        return None
    # Find the opening brace
    brace_pos = text.find("{", idx)
    if brace_pos == -1:
        return None
    depth = 1
    for i in range(brace_pos + 1, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[brace_pos + 1 : i]
    return None


def extract_model_answer(text):
    """Try to extract the model's final answer from its output."""
    # Pattern 1: "the answer is ..."
    match = re.search(
        r'[Tt]he\s+(?:final\s+)?answer\s+is[:\s]+(.+?)(?:\s*\*raises|\s*$)',
        text, re.DOTALL
    )
    if match:
        answer = match.group(1).strip().rstrip(".")
        # Clean up LaTeX boxing if the model used it
        boxed = extract_boxed(answer)
        if boxed:
            return boxed
        return answer

    # Pattern 2: "ANSWER: ..."
    match = re.search(r'ANSWER[:\s]+(.+?)(?:\s*\*raises|\s*$)', text)
    if match:
        return match.group(1).strip().rstrip(".")

    # Pattern 3: \boxed{...} anywhere in the output
    boxed = extract_boxed(text)
    if boxed:
        return boxed

    # Pattern 4: last number in the output
    numbers = re.findall(r'-?\d+\.?\d*', text)
    if numbers:
        return numbers[-1]

    return None


def normalize_for_comparison(s):
    """Clean up a math answer string for comparison."""
    if s is None:
        return None
    s = str(s).strip()
    # Remove LaTeX wrappers
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\ ", " ")
    s = s.replace("$", "").replace("\\$", "")
    s = s.replace("\\%", "%")
    s = s.replace("\\text{", "").replace("\\mathrm{", "")
    s = s.replace("\\,", "")
    # Remove trailing period
    s = s.rstrip(".")
    # Normalize whitespace
    s = " ".join(s.split())
    return s


def try_numeric_eval(s):
    """Try to evaluate a math string as a float."""
    s = str(s).strip()
    # Handle LaTeX fractions: \frac{a}{b} -> (a)/(b)
    while "\\frac{" in s:
        idx = s.index("\\frac{")
        # Find numerator
        depth = 0
        num_start = idx + 6
        num_end = num_start
        for i in range(num_start, len(s)):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                if depth == 0:
                    num_end = i
                    break
                depth -= 1
        num = s[num_start:num_end]
        # Find denominator
        den_start = num_end + 2  # skip }{
        depth = 0
        den_end = den_start
        for i in range(den_start, len(s)):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                if depth == 0:
                    den_end = i
                    break
                depth -= 1
        den = s[den_start:den_end]
        s = s[:idx] + f"(({num})/({den}))" + s[den_end + 1 :]

    # Handle other LaTeX
    s = s.replace("\\pi", "3.141592653589793")
    s = s.replace("\\sqrt{", "((")
    s = s.replace("}", ")**0.5)", 1) if "\\sqrt" in s else s.replace("}", ")")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace(",", "")  # thousands separators
    s = s.replace(" ", "")

    return float(eval(s))


def answers_match(model_answer, gold_answer):
    """Compare two math answers. Tries string match, then numeric match."""
    if model_answer is None or gold_answer is None:
        return False

    m = normalize_for_comparison(model_answer)
    g = normalize_for_comparison(gold_answer)

    # Exact string match after normalization
    if m == g:
        return True

    # Try numeric comparison
    try:
        m_val = try_numeric_eval(m)
        g_val = try_numeric_eval(g)
        if abs(g_val) < 1e-10:
            return abs(m_val - g_val) < 1e-6
        return abs(m_val - g_val) / max(abs(g_val), 1e-10) < 1e-4
    except:
        pass

    return False


def get_correct_answer(solution_text):
    """Extract the gold answer from a MATH solution (from \\boxed{})."""
    return extract_boxed(solution_text)


def clean_gpt_response(text):
    """Remove markdown code blocks if GPT wrapped its response in them."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[-1].strip() == "```":
            lines = lines[1:-1]
        else:
            lines = lines[1:]
        text = "\n".join(lines)
    return text.strip()


def fix_harness_ending(harness):
    """Make sure the harness ends with a solution starter, not --- or blank.

    Base models treat --- as "document finished" and emit EOS immediately.
    We need the text to end mid-section so the model continues writing.
    The harness should end right after {problem} with a *Solution:* header
    that cues the model to start solving.
    """
    # Find where {problem} is
    idx = harness.rfind("{problem}")
    if idx == -1:
        return harness

    # Everything after {problem}
    after_problem = harness[idx + len("{problem}"):]

    # Strip trailing ---, whitespace, newlines
    after_stripped = after_problem.rstrip()
    while after_stripped.endswith("---"):
        after_stripped = after_stripped[:-3].rstrip()

    # If there's no solution starter after {problem}, add one
    if "*Solution:*" not in after_stripped and "*Solution*" not in after_stripped:
        harness = harness[:idx + len("{problem}")] + "\n\n*Solution:*  \n"
    else:
        harness = harness[:idx + len("{problem}")] + after_stripped + "\n"

    return harness


# ============================================================
# EVALUATE A SET OF PROBLEMS
# ============================================================

def evaluate_problems(problems, harness, save_dir, label=""):
    """Run the base model on a list of problems and return results.

    Returns (num_correct, failures) where failures is a list of dicts.
    Saves per-problem output to save_dir.
    """
    os.makedirs(save_dir, exist_ok=True)

    with open(os.path.join(save_dir, "harness.txt"), "w") as f:
        f.write(harness)

    num_correct = 0
    failures = []

    for i, problem in enumerate(problems):
        question = problem["problem"]
        level = problem["level"]
        ptype = problem["type"]
        gold_answer = get_correct_answer(problem["solution"])

        # Insert the question into the template
        full_prompt = harness.replace("{problem}", question)

        # Solve with Python tool
        model_output = solve_with_python(full_prompt)

        # Extract and compare answers
        model_answer = extract_model_answer(model_output)
        is_correct = answers_match(model_answer, gold_answer)

        if is_correct:
            num_correct += 1
        else:
            failures.append({
                "question": question,
                "level": level,
                "type": ptype,
                "gold_answer": gold_answer,
                "model_output": model_output,
                "model_answer": model_answer,
            })

        status = "OK  " if is_correct else "MISS"
        print(f"  {label} {i+1:3d}/{len(problems)}  [{status}]  {level}  gold={gold_answer}  got={model_answer}")

        # Save this problem
        problem_dir = os.path.join(save_dir, f"problem_{i+1:03d}_{'correct' if is_correct else 'wrong'}")
        os.makedirs(problem_dir, exist_ok=True)

        with open(os.path.join(problem_dir, "1_question.txt"), "w") as f:
            f.write(f"[{level}] [{ptype}]\n\n{question}")

        with open(os.path.join(problem_dir, "2_harness_template.txt"), "w") as f:
            f.write(harness)

        with open(os.path.join(problem_dir, "3_full_prompt.txt"), "w") as f:
            f.write(full_prompt)

        with open(os.path.join(problem_dir, "4_raw_response.txt"), "w") as f:
            f.write(model_output)

        with open(os.path.join(problem_dir, "5_parsed_answer.txt"), "w") as f:
            f.write(f"Parsed answer: {model_answer}\n")

        with open(os.path.join(problem_dir, "6_correct_answer.txt"), "w") as f:
            f.write(f"Correct answer: {gold_answer}\n")
            f.write(f"Result: {'CORRECT' if is_correct else 'WRONG'}\n")

    return num_correct, failures


def print_level_breakdown(problems, failures):
    """Print accuracy by difficulty level."""
    level_correct = {}
    level_total = {}
    failed_questions = {f["question"] for f in failures}
    for problem in problems:
        lv = problem["level"]
        level_total[lv] = level_total.get(lv, 0) + 1
        if problem["problem"] not in failed_questions:
            level_correct[lv] = level_correct.get(lv, 0) + 1
    for lv in sorted(level_total):
        c = level_correct.get(lv, 0)
        t = level_total[lv]
        print(f"    {lv}: {c}/{t} ({100*c/t:.0f}%)")


# ============================================================
# INSTRUCTIONS FOR GPT-4.1
# ============================================================

SYSTEM_PROMPT = """You are helping design a prompt for a PRETRAINED language model.
This model is NOT instruction-tuned. It does pure text completion.

Your job: write a prompt template that makes solving competition math problems
the natural continuation of the text.

THE MODEL HAS A PYTHON TOOL:
When the model writes:
    <EXECUTE>
    python code here
    </EXECUTE>
Our system runs the code and pastes the output:
    <OUTPUT>
    result here
    </OUTPUT>
Then the model continues.

This lets the model compute, verify guesses, brute-force small cases, etc.

RULES:
- The template must contain exactly one {problem} placeholder
- After solving, end with the final answer then *raises hand*
- Answers can be integers, fractions, expressions — whatever the problem asks for
- Include 2-3 worked examples showing the model:
  1. Reading the problem and thinking about approach
  2. Writing Python to compute or verify
  3. Reading the output
  4. Stating the final answer then *raises hand*
- Show the model using Python for ALL arithmetic and computation
- Frame everything as a document to continue, NOT instructions
- Make it look like a math competition solution blog, textbook, or forum post
- CRITICAL: The template must end with {problem} followed by *Solution:* on the
  next line. Do NOT put --- or any closing marker after {problem}. The model needs
  to see an incomplete section so it naturally continues writing the solution.
  Example ending:
    **Today's Problem**
    {problem}
    *Solution:*

Respond with ONLY the template text. No explanation."""


# ============================================================
# STEP 1: LOAD THE MATH PROBLEMS
# ============================================================

print("=" * 60)
print("STEP 1: Loading MATH (Hendrycks) dataset...")
print("=" * 60)

dataset = load_dataset("DigitalLearningGmbH/MATH-lighteval")
all_train = list(dataset["train"])
all_test = list(dataset["test"])

print(f"  Loaded {len(all_train)} train and {len(all_test)} test problems.")

# Show the level distribution
level_counts = {}
for p in all_test:
    level = p["level"]
    level_counts[level] = level_counts.get(level, 0) + 1
for level in sorted(level_counts):
    print(f"    {level}: {level_counts[level]} problems")
print()

# Split the training data into our train/val sets (no overlap)
train_problems = all_train[:TRAIN_SIZE]
val_problems = all_train[TRAIN_SIZE : TRAIN_SIZE + VAL_SIZE]

print(f"  Train set: {len(train_problems)} problems (GPT-4.1 sees failures from these)")
print(f"  Val set:   {len(val_problems)} problems (held out, never shown to GPT-4.1)")
print(f"  Test set:  {TEST_SIZE} problems (from test split, used once at the end)")
print()


# ============================================================
# STEP 2: ASK GPT-4.1 FOR THE INITIAL PROMPT
# ============================================================

print("=" * 60)
print("STEP 2: Asking GPT-4.1 to write the initial prompt template...")
print("=" * 60)

# Show GPT-4.1 a few real problems — from AFTER the train+val range so no overlap
sample_start = TRAIN_SIZE + VAL_SIZE
sample_problems = ""
for i in range(sample_start, sample_start + 3):
    p = all_train[i]
    gold = get_correct_answer(p["solution"])
    sample_problems += f"\nProblem ({p['level']}, {p['type']}): {p['problem']}\n"
    sample_problems += f"Answer: {gold}\n"

initial_request = f"""Write a prompt template for competition math problems.
The model should use <EXECUTE>python code</EXECUTE> for all computation.

Here are example problems from the dataset:
{sample_problems}
Write the template now. Include {{problem}} as the placeholder.
Show 2-3 worked examples where the model uses Python to solve them.
End each solution with the answer then *raises hand*."""

raw_response = ask_gpt41(SYSTEM_PROMPT, initial_request)
current_harness = clean_gpt_response(raw_response)
current_harness = fix_harness_ending(current_harness)

# Log the initial GPT-4.1 conversation
init_log_dir = os.path.join(OUTPUT_DIR, "initial_harness")
os.makedirs(init_log_dir, exist_ok=True)

with open(os.path.join(init_log_dir, "1_system_prompt.txt"), "w") as f:
    f.write(SYSTEM_PROMPT)

with open(os.path.join(init_log_dir, "2_user_message.txt"), "w") as f:
    f.write(initial_request)

with open(os.path.join(init_log_dir, "3_gpt41_raw_response.txt"), "w") as f:
    f.write(raw_response)

with open(os.path.join(init_log_dir, "4_cleaned_harness.txt"), "w") as f:
    f.write(current_harness)

print("GPT-4.1 wrote this template:")
print("-" * 40)
print(current_harness[:800])
if len(current_harness) > 800:
    print(f"... ({len(current_harness)} chars total)")
print("-" * 40)
print()


# ============================================================
# STEP 3: OPTIMIZATION LOOP
# ============================================================

all_results = []
all_harnesses = [current_harness]

for round_number in range(1, NUM_ROUNDS + 1):
    print("=" * 60)
    print(f"ROUND {round_number} OF {NUM_ROUNDS}")
    print("=" * 60)

    round_dir = os.path.join(OUTPUT_DIR, f"round_{round_number}")

    # --- Evaluate on TRAIN set ---
    print(f"\n  --- Train set ({len(train_problems)} problems) ---")
    train_dir = os.path.join(round_dir, "train")
    train_correct, train_failures = evaluate_problems(
        train_problems, current_harness, train_dir, label="[train]"
    )
    train_acc = train_correct / len(train_problems) * 100

    print(f"\n  Train accuracy: {train_correct}/{len(train_problems)} ({train_acc:.1f}%)")
    print_level_breakdown(train_problems, train_failures)

    # --- Evaluate on VAL set ---
    print(f"\n  --- Val set ({len(val_problems)} problems) ---")
    val_dir = os.path.join(round_dir, "val")
    val_correct, val_failures = evaluate_problems(
        val_problems, current_harness, val_dir, label="[val]  "
    )
    val_acc = val_correct / len(val_problems) * 100

    print(f"\n  Val accuracy:   {val_correct}/{len(val_problems)} ({val_acc:.1f}%)")
    print_level_breakdown(val_problems, val_failures)

    print(f"\n  ROUND {round_number} SUMMARY:  train={train_acc:.1f}%  val={val_acc:.1f}%")

    round_data = {
        "round": round_number,
        "train_accuracy_pct": round(train_acc, 1),
        "train_correct": train_correct,
        "train_total": len(train_problems),
        "val_accuracy_pct": round(val_acc, 1),
        "val_correct": val_correct,
        "val_total": len(val_problems),
    }
    all_results.append(round_data)

    # Save running summary
    with open(os.path.join(OUTPUT_DIR, "summary.json"), "w") as f:
        json.dump({
            "settings": {
                "base_model": BASE_MODEL,
                "gpt_model": GPT_MODEL,
                "train_size": TRAIN_SIZE,
                "val_size": VAL_SIZE,
                "num_rounds": NUM_ROUNDS,
                "test_size": TEST_SIZE,
                "max_tokens": MAX_TOKENS,
                "temperature": TEMPERATURE,
                "max_executions": MAX_EXECUTIONS,
            },
            "results_so_far": all_results,
            "latest_harness": current_harness,
        }, f, indent=2)

    print(f"  Saved round {round_number} to {round_dir}/")

    # --- Ask GPT-4.1 to improve (using ONLY train failures) ---
    if round_number < NUM_ROUNDS:
        print("  Asking GPT-4.1 to improve the prompt...")

        failure_text = ""
        for f in train_failures[:8]:
            failure_text += f"\nProblem ({f['level']}, {f['type']}): {f['question']}\n"
            failure_text += f"Correct answer: {f['gold_answer']}\n"
            failure_text += f"Model wrote:\n{f['model_output'][:600]}\n"
            failure_text += f"We parsed: {f['model_answer']}\n"
            failure_text += "---\n"

        improvement_request = f"""Here is the current prompt template:
---
{current_harness}
---

We tested it on {len(train_problems)} competition math problems WITH PYTHON execution.
It got {train_correct} out of {len(train_problems)} correct ({train_acc:.1f}%).

Here are problems it got wrong:
{failure_text}
Analyze the failures. Common issues:
- Model does arithmetic in its head instead of using <EXECUTE> (and gets it wrong)
- Model writes Python but doesn't print the result
- Model uses Python but sets up the wrong computation
- Model gets the right answer but states it in a format we can't parse
- Model rambles and doesn't finish
- Model doesn't break the problem into small enough steps

Write an improved prompt template. Change whatever you think will help.
Keep {{problem}} as the placeholder. End with the answer then *raises hand*.
Make sure examples show the model ALWAYS using <EXECUTE> for computation.

Respond with ONLY the improved template."""

        raw_response = ask_gpt41(SYSTEM_PROMPT, improvement_request)
        new_harness = clean_gpt_response(raw_response)
        new_harness = fix_harness_ending(new_harness)

        # Log the full GPT-4.1 conversation
        gpt_log_dir = os.path.join(round_dir, "gpt41_improvement")
        os.makedirs(gpt_log_dir, exist_ok=True)

        with open(os.path.join(gpt_log_dir, "1_system_prompt.txt"), "w") as f:
            f.write(SYSTEM_PROMPT)

        with open(os.path.join(gpt_log_dir, "2_user_message.txt"), "w") as f:
            f.write(improvement_request)

        with open(os.path.join(gpt_log_dir, "3_gpt41_raw_response.txt"), "w") as f:
            f.write(raw_response)

        with open(os.path.join(gpt_log_dir, "4_cleaned_new_harness.txt"), "w") as f:
            f.write(new_harness)

        if "{problem}" not in new_harness:
            print("  WARNING: GPT-4.1 forgot {problem} placeholder. Keeping old template.")
            with open(os.path.join(gpt_log_dir, "5_status.txt"), "w") as f:
                f.write("REJECTED: missing {problem} placeholder, kept old harness\n")
        else:
            current_harness = new_harness
            print("  Got improved template.")
            with open(os.path.join(gpt_log_dir, "5_status.txt"), "w") as f:
                f.write("ACCEPTED: new harness applied\n")

        all_harnesses.append(current_harness)

    print()


# ============================================================
# STEP 4: FINAL TEST
# ============================================================

print("=" * 60)
print(f"FINAL TEST on {TEST_SIZE} fresh problems (test set)")
print("=" * 60)

final_dir = os.path.join(OUTPUT_DIR, "final_test")
final_correct, final_failures = evaluate_problems(
    all_test[:TEST_SIZE], current_harness, final_dir, label="[test] "
)
final_acc = final_correct / len(all_test[:TEST_SIZE]) * 100

print(f"\n  FINAL TEST ACCURACY: {final_correct}/{TEST_SIZE} ({final_acc:.1f}%)")
print_level_breakdown(all_test[:TEST_SIZE], final_failures)

all_results.append({
    "round": "final_test",
    "accuracy_pct": round(final_acc, 1),
    "correct": final_correct,
    "total": TEST_SIZE,
})


# ============================================================
# SAVE FINAL SUMMARY
# ============================================================

with open(os.path.join(OUTPUT_DIR, "summary.json"), "w") as f:
    json.dump({
        "settings": {
            "base_model": BASE_MODEL,
            "gpt_model": GPT_MODEL,
            "train_size": TRAIN_SIZE,
            "val_size": VAL_SIZE,
            "num_rounds": NUM_ROUNDS,
            "test_size": TEST_SIZE,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "max_executions": MAX_EXECUTIONS,
        },
        "results_by_round": all_results,
        "all_harnesses": all_harnesses,
        "final_harness": current_harness,
    }, f, indent=2)

print()
print("=" * 60)
print(f"DONE — all results saved to {OUTPUT_DIR}/")
print("=" * 60)
print()
print("Accuracy by round:")
print(f"  {'Round':>8s}  {'Train':>8s}  {'Val':>8s}")
print(f"  {'-----':>8s}  {'-----':>8s}  {'-----':>8s}")
for r in all_results:
    if isinstance(r["round"], int):
        print(f"  {r['round']:>8d}  {r['train_accuracy_pct']:>7.1f}%  {r['val_accuracy_pct']:>7.1f}%")
    else:
        print(f"  {'FINAL':>8s}  {r['accuracy_pct']:>7.1f}%")
