"""
Venaura Chat — talk to your trained model
Run: python chat.py
"""

import torch
from model import VenauraModel, Config
from tokenizer import BPETokenizer


def load_model(checkpoint_path="checkpoint_best.pt", device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    config = Config()
    # Restore config from checkpoint
    for k, v in checkpoint["config"].items():
        if hasattr(config, k):
            setattr(config, k, v)

    model = VenauraModel(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print(f"Model loaded. Trained for {checkpoint['epoch']} epochs, loss: {checkpoint['loss']:.4f}")
    return model, config, device


def respond(model, tokenizer, user_input, config, device, max_new_tokens=100):
    """Generate a response to user input"""

    # Encode the conversation so far
    ids = tokenizer.encode_conversation(user_input)
    # Append BOT token to signal model to start responding
    ids.append(tokenizer.BOT_ID)

    tokens = torch.tensor([ids], dtype=torch.long).to(device)

    # Generate
    with torch.no_grad():
        output = model.generate(
            tokens,
            max_new_tokens=max_new_tokens,
            temperature=config.temperature,
            top_k=config.top_k
        )

    # Decode only the newly generated tokens
    new_tokens = output[0, len(ids):].tolist()

    # Stop at EOS token
    if tokenizer.EOS_ID in new_tokens:
        new_tokens = new_tokens[:new_tokens.index(tokenizer.EOS_ID)]

    response = tokenizer.decode(new_tokens).strip()
    return response if response else "..."


def main():
    print("=" * 50)
    print("  Venaura v1.0 — Your Custom AI Model")
    print("  Type 'quit' to exit, 'reset' to clear history")
    print("=" * 50 + "\n")

    # Load model and tokenizer
    tokenizer = BPETokenizer()
    tokenizer.load("tokenizer.json")

    model, config, device = load_model()

    print(f"Running on: {device}\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        if user_input.lower() == "reset":
            print("Conversation reset.\n")
            continue

        response = respond(model, tokenizer, user_input, config, device)
        print(f"Venaura: {response}\n")


if __name__ == "__main__":
    main()