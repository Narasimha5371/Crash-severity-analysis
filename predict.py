"""Simple user-facing launcher to predict crash severity directly from a user-supplied video or image."""

import sys
from src.inference import predict_media, format_explanation_report
import os

def main():
    print("=" * 72)
    print("      AUTOMATED CRASH SEVERITY PREDICTOR & EXPLAINABILITY SYSTEM      ")
    print("=" * 72)

    if len(sys.argv) > 1:
        path = sys.argv[1].strip().strip('"').strip("'")
    else:
        try:
            path = input("\nEnter path to crash video or image (or drag & drop file here): ").strip().strip('"').strip("'")
        except (KeyboardInterrupt, EOFError):
            print("\nExited.")
            return

    if not path:
        print("[!] No file path entered.")
        return

    if not os.path.exists(path):
        print(f"[!] Error: File does not exist: {path}")
        return

    checkpoint = "checkpoints/maxvit_best.pt"
    if not os.path.exists(checkpoint):
        print(f"[!] Warning: Checkpoint '{checkpoint}' not found. Please train or verify checkpoint path.")
        return

    print(f"\n[*] Analyzing media file: {path} ...")
    result = predict_media(path, checkpoint_path=checkpoint)
    print("\n" + format_explanation_report(result) + "\n")

if __name__ == "__main__":
    main()
