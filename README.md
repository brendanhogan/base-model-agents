# base-model-agents

I was most inspired by Anthropic's recent [Persona Selection Model](https://www.anthropic.com/research/persona-selection-model) blog — the idea that fine-tuning models basically just highlights one "persona" that's already present in the pretrained model.

I've been thinking about this a lot — mostly for how to get LLMs to have richer, more realistic personas, but it also made me curious: just how far, given the right context harness, could we push pretrained model performance?

So I tried skipping post-training entirely: can a raw base model (Qwen3-30B-A3B-Base, 3B active params) use tools and solve competition math?

## The idea

The idea was to build a "context harness" — a half-finished blog post where the "author" solves problems step-by-step using Python. Then the base model just continues the document. When it writes `<EXECUTE>`, we run the code and paste the output back as `<OUTPUT>`. No fine-tuning, no special tokens, no function calling API — just text completion doing what it does.

Then we feed in where the base model got things wrong, along with the current harness, to GPT-4.1 and ask it to build a better harness each round.

## What's in this repo

We use **GPT-4.1** as a meta-optimizer: it writes an initial prompt template (we call it a "harness"), we test it on math problems, show GPT-4.1 the failures, and let it improve the harness. Repeat for many rounds.

- **`run_math_python.py`** — The main experiment script. Evaluates on the [MATH dataset](https://github.com/hendrycks/math) (competition-level math, difficulty levels 1–5). Tracks train and validation accuracy separately so we can see if improvements generalize.
- **`serve.sh`** — SLURM script to serve the base model via vLLM.

## Setup

Requires a GPU (we used a single H100) and an OpenAI API key for GPT-4.1.

```bash
# Clone
git clone https://github.com/brendanhogan/base-model-agents.git
cd base-model-agents

# Serve the base model (adjust SLURM settings for your cluster)
sbatch serve.sh

# Run the experiment
export OPENAI_API_KEY="your-key"
uv run python run_math_python.py
```

## Results

**Model:** Qwen3-30B-A3B-Base (30B total params, 3B active — a MoE model)

**Dataset:** MATH (Hendrycks) — competition-level math problems

**Peak validation accuracy: 73.3%** on competition math, from a base model with only 3B active parameters, zero fine-tuning, and a prompt designed by GPT-4.1.

![Train vs Val accuracy over 20 rounds of harness optimization](results/accuracy_plot.png)

The harness improves for the first ~10 rounds, then GPT-4.1 starts over-iterating and performance degrades. The best strategy would be early stopping based on validation accuracy.

## How the harness evolves

The whole experiment is about GPT-4.1 learning to write better prompts for a base model. Here's what that looks like:

### Round 1 — initial harness (train: 40%, val: 40%)

GPT-4.1's first attempt. Uses sympy, doesn't print results explicitly, examples are clean but don't teach the model careful habits:

```
Welcome to the Math Challenge Solution Blog! Here, we tackle interesting
competition math problems step by step, using Python to verify our
calculations and ensure accuracy.

---

**Example 1**

*Problem:*
Simplify the expression: $(3x + 4)(x - 2) - (x + 1)(3x - 5)$.

*Solution:*
We'll let Python handle the algebraic expansion and simplification.

<EXECUTE>
from sympy import symbols, expand, simplify
x = symbols('x')
expr = (3*x + 4)*(x - 2) - (x + 1)*(3*x - 5)
simplified_expr = simplify(expand(expr))
simplified_expr
</EXECUTE>
<OUTPUT>
9
</OUTPUT>

Final answer: $9$ *raises hand*

... (2 more examples) ...

**Today's Problem**
{problem}
*Solution:*
```

### Round 5 — best harness (train: 66.7%, val: 73.3%)

After seeing failures, GPT-4.1 learned to: use `print()` explicitly, break problems into smaller steps, add more diverse examples, and emphasize "never do math in your head":

```
Welcome to the Competition Math Solutions Blog! Here, every competition
math problem is solved step by step—and **every calculation or algebraic
simplification is done in Python, never in our heads.** Each value,
comparison, or simplification is explicitly computed with `<EXECUTE>`.
We never guess, estimate, or assume: we always check with code and
state every result after seeing the output.

---

**Example 1**

*Problem:*
Evaluate $\left\lceil 3\left(6-\frac{1}{2}\right) \right\rceil$.

*Solution:*
First, let's compute $6 - \frac{1}{2}$ in Python:

<EXECUTE>
result1 = 6 - 1/2
print(result1)
</EXECUTE>
<OUTPUT>
5.5
</OUTPUT>

Next, multiply by 3:

<EXECUTE>
result2 = 3 * 5.5
print(result2)
</EXECUTE>
<OUTPUT>
16.5
</OUTPUT>

Now, apply the ceiling function:

<EXECUTE>
from math import ceil
final_answer = ceil(16.5)
print(final_answer)
</EXECUTE>
<OUTPUT>
17
</OUTPUT>

Final answer: $17$ *raises hand*

... (4 more examples, including word problems and sympy usage) ...

**Today's Problem**
{problem}
*Solution:*
```

The key differences: more examples, explicit `print()` everywhere, one computation per EXECUTE block, and a strong preamble about never doing mental math. GPT-4.1 figured this out just from seeing the base model's failures.

## Example: the model solving a problem

Here's what it actually looks like. The model is given a competition math problem and solves it by writing and executing Python:

**Problem:** Find the coefficient of the $x^2$ term in the expansion of $(ax^3 + 3x^2 - 2x)(bx^2 - 7x - 4)$.

**Model output:**
```
Let's expand the product and find the coefficient of x²:

<EXECUTE>
from sympy import symbols, expand
x = symbols('x')
expr = (a*x**3 + 3*x**2 - 2*x) * (b*x**2 - 7*x - 4)
expanded_expr = expand(expr)
coeff_x2 = expanded_expr.coeff(x, 2)
print(coeff_x2)
</EXECUTE>
<OUTPUT>
ERROR: NameError: name 'a' is not defined
</OUTPUT>

Let's expand the product and find the coefficient of x²:

<EXECUTE>
from sympy import symbols, expand
x = symbols('x')
a, b = symbols('a b')
expr = (a*x**3 + 3*x**2 - 2*x) * (b*x**2 - 7*x - 4)
expanded_expr = expand(expr)
coeff_x2 = expanded_expr.coeff(x, 2)
print(coeff_x2)
</EXECUTE>
<OUTPUT>
2
</OUTPUT>

Final answer: 2
```

**Correct answer: 2.** Note how the model hits an error, recognizes what went wrong, fixes it, and gets the right answer. This is a base model — it was never trained to do this. It learned the pattern from a few examples in the prompt.

## Caveats

This was a quick weekend experiment, not a rigorous benchmark. Lots of room for improvement:

- Only 15 train / 15 val problems per round (high variance)
- GPT-4.1's harness optimization is pretty naive (just showing it failures)
- No early stopping — we just run all rounds
- The answer-matching code is rough (LaTeX comparison is hard)
- A bigger base model would almost certainly do better

I guess I'm not in the crowd that believes RL/post-training is *just* highlighting patterns that are already there — I think it adds real novel capabilities. But it does make me wonder: how much is the pretrained model capable of? If we think of it as a sort of general simulator, and post-training is eliciting a single-ish band of that simulation, maybe we're leaving a lot on the table — and maybe with the right context they can be very powerful.

For softer things like wanting diverse/unique outputs from LLMs there's definitely value here. For harder agentic tasks, maybe not, but it's still interesting.

Also makes me think about how much our language when interacting with agents affects their outcomes. If you write with bad spelling or grammar, you're forcing the model to simulate a scenario where the "assistant" persona is writing at a much higher level than the user — what subspace of the training data does that occupy? And if you're mean or dismissive, that subspace probably corresponds to real-world interactions where the assistant performs poorly. You need to carefully consider what band of the simulation you're trying to elicit.
