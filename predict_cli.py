"""
predict_cli.py
---------------
Simple interactive command-line tool to test the trained spam detector
on your own custom messages.

Run:
    python predict_cli.py
"""

from spam_detector import predict_message

def main():
    print("=" * 50)
    print(" SPAM MESSAGE DETECTOR - Interactive Tester")
    print("=" * 50)
    print("Type a message to classify it as SPAM or HAM.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        msg = input("Enter message: ").strip()
        if msg.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        if not msg:
            continue
        label, confidence = predict_message(msg)
        conf_str = f"{confidence:.2%}" if confidence is not None else "n/a"
        print(f"  -> {label}  (confidence: {conf_str})\n")

if __name__ == "__main__":
    main()
