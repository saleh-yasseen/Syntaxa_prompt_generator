from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

MODEL_ID = "saleen/Syntaxa_Final_full"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    torch_dtype="auto"
)

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)


def generate_prompt(persona: str, task: str, max_new_tokens: int = 256) -> str:
    instruction = (
        f"### Instruction: Act as a {persona} who specializes in {task}. "
        f"Write a prompt for yourself.\n\n### Response:"
    )

    result = pipe(
        instruction,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id
    )

    full_output = result[0]["generated_text"]
    return full_output[len(instruction):].strip()


if __name__ == "__main__":
    print("=== Syntaxa Prompt Generator ===\n")
    persona = input("Persona (e.g. Senior Data Scientist): ").strip()
    task = input("Task (e.g. building ML pipelines): ").strip()

    print("\nGenerating prompt...\n")
    output = generate_prompt(persona, task)
    print("--- Generated Prompt ---")
    print(output)
