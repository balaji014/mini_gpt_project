import argparse
from pathlib import Path

from src.utils.config_loader import load_yaml_config
from src.llm.model_loader import load_model
from src.llm.generator import generate_text


def main():
    parser = argparse.ArgumentParser(description="Mini-GPT Text Generator")
    parser.add_argument(
        "--config",
        type=str,
        default="config/model_config.yaml",
        help="Path to model config YAML",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=False,
        help="Prompt text for generation",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_yaml_config(args.config)

    model_cfg = config["model"]
    runtime_cfg = config.get("runtime", {})

    model_name = model_cfg["name"]
    device = runtime_cfg.get("device", "cpu")

    # Load model & tokenizer
    tokenizer, model = load_model(model_name, device=device)

    # Read prompt
    if args.prompt:
        prompt = args.prompt
    else:
        prompt = input("Enter prompt: ").strip()

    if not prompt:
        raise ValueError("Prompt cannot be empty.")

    # Generation config
    gen_cfg = {
        "max_new_tokens": model_cfg.get("max_new_tokens", 80),
        "temperature": model_cfg.get("temperature", 0.9),
        "top_p": model_cfg.get("top_p", 0.95),
        "num_return_sequences": model_cfg.get("num_return_sequences", 1),
        "repetition_penalty": model_cfg.get("repetition_penalty", 1.1),
        "do_sample": True,
    }

    # Generate text
    outputs = generate_text(
        tokenizer=tokenizer,
        model=model,
        prompt=prompt,
        gen_cfg=gen_cfg,
    )

    # Print outputs
    print("\n--- Generated Text ---\n")
    for idx, text in enumerate(outputs, start=1):
        print(f"[{idx}] {text}")
        print("-" * 60)


if __name__ == "__main__":
    main()
