import argparse, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='Base model name or path')
    ap.add_argument('--adapter', required=True, help='LoRA adapter output dir')
    ap.add_argument('--out', required=True, help='Destination for merged model')
    args = ap.parse_args()

    print(f"Merging adapter {args.adapter} into base {args.base} -> {args.out}")
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(args.base, device_map="auto", trust_remote_code=True)
    merged = PeftModel.from_pretrained(base, args.adapter)
    merged = merged.merge_and_unload()
    os.makedirs(args.out, exist_ok=True)
    merged.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("Done. Merged model saved at:", args.out)

if __name__ == "__main__":
    main()
