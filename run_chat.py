from __future__ import annotations

from model_utils import generate_response, load_model_bundle


EXIT_COMMANDS = {"exit", "quit", "q", "выход"}


def main() -> None:
    print("[INFO] Loading tokenizer and model. This can take a few minutes on the first run.")
    bundle = load_model_bundle()
    print(f"[INFO] Base model: {bundle['base_model_name']}")
    print(f"[INFO] Adapter path: {bundle['adapter_dir']}")
    print("[INFO] Chat is ready. Type 'exit' or 'выход' to stop.")

    history: list[dict[str, str]] = []

    while True:
        try:
            user_message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Chat stopped.")
            break

        if not user_message:
            continue
        if user_message.lower() in EXIT_COMMANDS:
            print("[INFO] Chat stopped.")
            break

        try:
            reply = generate_response(user_message, history=history)
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] Generation failed: {exc}")
            continue

        print(f"Bot: {reply}")
        history.append({"user": user_message, "bot": reply})
        history = history[-6:]


if __name__ == "__main__":
    main()
