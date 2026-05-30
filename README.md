# Syntaxa — Prompt Generator

Syntaxa is a fine-tuned language model built to turn simple persona and task descriptions into detailed, structured system prompts — the kind you'd actually use with an LLM to get consistent, high-quality results.

Built as a contribution to [PromptHub](https://prompthub-lemon.vercel.app/en), a prompt management platform by [Saif Mohamed](https://github.com/saifmohamed).

---

## What it does

You give it two things: who the AI should be, and what it should help with. It gives you back a ready-to-use system prompt with proper structure, constraints, and context — instead of you having to write it from scratch.

**Input**
```
Persona: Senior Python Developer
Task: code review and refactoring
```

**Output**
```
You are a Senior Python Developer with deep expertise in writing clean, maintainable, 
and efficient code. Your primary focus is on code review and refactoring...
[full structured system prompt]
```

---

## Model

- **Base model:** [microsoft/Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct)
- **Fine-tuning method:** LoRA (QLoRA, 4-bit quantisation during training)
- **HuggingFace repo:** [saleen/Syntaxa_Final_full](https://huggingface.co/saleen/Syntaxa_Final_full)
- **Parameters:** 3.8B (merged, F16)

---

## Quickstart

```bash
pip install -r requirements.txt
python inference.py
```

Or use it directly in your code:

```python
from inference import generate_prompt

prompt = generate_prompt(
    persona="UX Designer",
    task="conducting user research and usability testing"
)
print(prompt)
```

---

## Input format

The model expects this structure internally:

```
### Instruction: Act as a {persona} who specializes in {task}. Write a prompt for yourself.

### Response:
```

The `generate_prompt()` function handles this for you.

---

## Requirements

- Python 3.9+
- ~8GB VRAM (GPU) or ~16GB RAM (CPU, slow)
- See `requirements.txt`

---

## Project context

This model was built to power the prompt generation feature on [PromptHub](https://prompthub-lemon.vercel.app/en). The idea: instead of users browsing for existing prompts, they describe what they need and get a custom one generated on the spot.

---

## Author

Saleh — [HuggingFace](https://huggingface.co/saleen) · [GitHub](https://github.com/saleh-yasseen)
