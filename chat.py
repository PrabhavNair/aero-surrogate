"""Simple command-line chat loop for the aero-agent RAG assistant."""

import agent


def main():
    print("Aero-Agent — ask about the ingested airfoil data. Type 'exit' to quit.\n")
    history = []
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Bye.")
            break

        try:
            answer, history = agent.run_agent(user_input, history)
        except Exception as e:
            print(f"\n[error] {type(e).__name__}: {e}\n")
            continue

        print(f"\nAssistant: {answer}\n")


if __name__ == "__main__":
    main()
