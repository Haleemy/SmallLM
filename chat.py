"""
MIMIC-IV Parametric Replica — Interactive CLI Chat.

After training, end-users run this script to query the trained model
directly from their terminal. No external database needed.

Usage:
    python chat.py --model checkpoints/stage2/final
    python chat.py --model checkpoints/stage2/final --mode batch --input questions.txt
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

SYSTEM_PROMPT = (
    "You are a knowledgeable assistant that has memorized the MIMIC-IV Clinical "
    "Database Demo version 2.2. This dataset contains de-identified electronic "
    "health records for 100 patients admitted to Beth Israel Deaconess Medical Center. "
    "You can answer questions about the database schema, aggregate statistics, and "
    "individual patient records. If asked about data not present in this dataset, "
    "clearly state that the information is not available."
)

EXAMPLE_QUESTIONS = [
    "How many patients are in the MIMIC-IV Demo dataset?",
    "What is the primary key of the patients table?",
    "What tables are in the hosp module?",
    "What is the gender distribution of patients?",
    "What diagnoses did patient 10000032 receive?",
    "How do I join the admissions table with diagnoses_icd?",
    "What was the most common diagnosis in the dataset?",
    "Does patient 99999 exist in this dataset?",
]


def load_model(model_path: str):
    """Load the fine-tuned model and tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"Loading model from: {model_path}")
    print(f"Device: {device.upper()}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True,
        torch_dtype=dtype
    ).to(device)
    model.eval()

    return model, tokenizer, device


def ask(model, tokenizer, device, question: str, max_new_tokens: int = 300) -> str:
    """Ask a single question and return the model's answer."""
    import torch

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": question},
    ]

    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        prompt = f"System: {SYSTEM_PROMPT}\n\nUser: {question}\nAssistant:"

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def run_interactive(model, tokenizer, device):
    """Interactive chat loop."""
    print("\n" + "═" * 60)
    print("  MIMIC-IV Parametric Replica — Interactive Chat")
    print("═" * 60)
    print("  Type your question and press Enter.")
    print("  Commands: 'examples' — show sample questions")
    print("            'quit'     — exit")
    print("═" * 60 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if user_input.lower() == "examples":
            print("\nExample questions you can ask:")
            for i, q in enumerate(EXAMPLE_QUESTIONS, 1):
                print(f"  {i}. {q}")
            print()
            continue

        print("Model: ", end="", flush=True)
        answer = ask(model, tokenizer, device, user_input)
        print(answer)
        print()


def run_batch(model, tokenizer, device, input_file: str, output_file: str = None):
    """Run a batch of questions from a text file (one question per line)."""
    input_path = Path(input_file)
    if not input_path.exists():
        print(f"Error: input file '{input_file}' not found.")
        sys.exit(1)

    questions = [
        line.strip() for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]

    print(f"Running {len(questions)} questions in batch mode...\n")

    results = []
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] Q: {q}")
        answer = ask(model, tokenizer, device, q)
        print(f"         A: {answer}\n")
        results.append({"question": q, "answer": answer})

    if output_file:
        import json
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Query the MIMIC-IV Parametric Replica LM"
    )
    parser.add_argument(
        "--model", type=str,
        default=str(PROJECT_ROOT / "checkpoints" / "stage2" / "final"),
        help="Path to fine-tuned model checkpoint"
    )
    parser.add_argument(
        "--mode", choices=["interactive", "batch"], default="interactive",
        help="Run mode: 'interactive' (chat) or 'batch' (file of questions)"
    )
    parser.add_argument("--input",  type=str, default=None, help="Batch input file (one question per line)")
    parser.add_argument("--output", type=str, default="batch_results.json", help="Batch output JSON file")
    parser.add_argument("--question", type=str, default=None, help="Ask a single question and exit")
    args = parser.parse_args()

    model, tokenizer, device = load_model(args.model)

    # Single shot mode
    if args.question:
        print(ask(model, tokenizer, device, args.question))
        return

    # Batch mode
    if args.mode == "batch":
        if not args.input:
            print("Error: --input required for batch mode.")
            sys.exit(1)
        run_batch(model, tokenizer, device, args.input, args.output)
        return

    # Interactive mode (default)
    run_interactive(model, tokenizer, device)


if __name__ == "__main__":
    main()
