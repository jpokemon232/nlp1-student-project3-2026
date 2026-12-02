import gc
import time
import argparse
import pickle
import json
import os
import random

import nltk
from nltk.tokenize import sent_tokenize
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration

# Use a writable local NLTK data path if NLTK_DATA is not set
_NLTK_DATA = os.environ.get("NLTK_DATA", os.path.expanduser("~/nltk_data"))
if _NLTK_DATA not in nltk.data.path:
    nltk.data.path.insert(0, _NLTK_DATA)


class DipperParaphraser(object):
    def __init__(
        self,
        model="kalpeshk2011/dipper-paraphraser-xxl",
        gpu_mem="4GiB",
        cpu_mem="4GiB",
        offload_folder="C:/Users/maile/Downloads/nlp1-student-tutorial3-2026/hf_offload",
        verbose=True,
    ):
        time1 = time.time()
        os.makedirs(offload_folder, exist_ok=True)

        self.tokenizer = T5Tokenizer.from_pretrained("google/t5-v1_1-xxl")

        max_memory = {}
        if torch.cuda.is_available():
            max_memory[0] = gpu_mem
        max_memory["cpu"] = cpu_mem

        self.model = T5ForConditionalGeneration.from_pretrained(
            model,
            device_map="auto",
            dtype=torch.float16,
            max_memory=max_memory,
            low_cpu_mem_usage=True,
            offload_state_dict=True,
            offload_folder=offload_folder,
        )
        self.model.eval()

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if verbose:
            print(f"{model} model loaded in {time.time() - time1:.2f}s")

    def paraphrase(self, input_text, lex_diversity, order_diversity, prefix="", sent_interval=3, **kwargs):
        assert lex_diversity in [0, 20, 40, 60, 80, 100], "Lexical diversity must be one of 0, 20, 40, 60, 80, 100."
        assert order_diversity in [0, 20, 40, 60, 80, 100], "Order diversity must be one of 0, 20, 40, 60, 80, 100."

        lex_code = int(100 - lex_diversity)
        order_code = int(100 - order_diversity)

        input_text = " ".join(input_text.split())
        sentences = sent_tokenize(input_text)
        prefix = " ".join(prefix.replace("\n", " ").split())
        output_text = ""

        # Place inputs on the first model device (compatible with device_map="auto")
        input_device = next(self.model.parameters()).device

        for sent_idx in range(0, len(sentences), sent_interval):
            curr_sent_window = " ".join(sentences[sent_idx:sent_idx + sent_interval])
            final_input_text = f"lexical = {lex_code}, order = {order_code}"
            if prefix:
                final_input_text += f" {prefix}"
            final_input_text += f" <sent> {curr_sent_window} </sent>"

            encoded = self.tokenizer([final_input_text], return_tensors="pt")
            encoded = {k: v.to(input_device) for k, v in encoded.items()}

            with torch.inference_mode():
                outputs = self.model.generate(**encoded, **kwargs)

            decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            prefix += " " + decoded[0]
            output_text += " " + decoded[0]

            del encoded, outputs

        return output_text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--paraphrase_model", type=str, default="DipperParaphraser")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--input_path", type=str, default="part3/data/cross_validation_sets.pkl")
    parser.add_argument("--output_path", type=str, default="part3/data/paraphrases")
    parser.add_argument("--lex_diversity", type=int, default=40)
    parser.add_argument("--order_diversity", type=int, default=20)
    parser.add_argument("--top_p", type=float, default=0.75)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--do_sample", type=bool, default=True)
    parser.add_argument("--num_samples_per_class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu_mem", type=str, default="4GiB")
    parser.add_argument("--cpu_mem", type=str, default="4GiB")
    parser.add_argument(
        "--offload_folder",
        type=str,
        default="C:/Users/maile/Downloads/nlp1-student-tutorial3-2026/hf_offload",
    )
    args = parser.parse_args()

    output_path = os.path.join(args.output_path, args.paraphrase_model, str(args.fold))
    os.makedirs(output_path, exist_ok=True)

    if args.paraphrase_model == "DipperParaphraser":
        dp = DipperParaphraser(
            gpu_mem=args.gpu_mem,
            cpu_mem=args.cpu_mem,
            offload_folder=args.offload_folder,
        )
    else:
        raise ValueError(f"Paraphrase model {args.paraphrase_model} not supported")

    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)

    set_validation = sets[0][args.fold]["validation"]
    paraphrases = []
    gen_text = []

    unique_labels = set(label for _, label in set_validation)
    random.seed(args.seed)

    for label in unique_labels:
        idx_class = [idx for idx, (_, l) in enumerate(set_validation) if l == label]
        idx_class_sampled = random.sample(idx_class, min(args.num_samples_per_class, len(idx_class)))

        for idx in idx_class_sampled:
            sentence, label = set_validation[idx]
            paraphrased_text = dp.paraphrase(
                sentence,
                lex_diversity=args.lex_diversity,
                order_diversity=args.order_diversity,
                do_sample=args.do_sample,
                top_p=args.top_p,
                top_k=args.top_k,
                max_length=args.max_length,
            )
            paraphrases.append({
                "sentence": sentence,
                "paraphrased_sentence": paraphrased_text,
                "label": label,
                "original_order_idx": idx,
            })
            gen_text.append((paraphrased_text, label))

            if len(paraphrases) % 25 == 0:
                with open(f"{output_path}/paraphrases.json", "w") as f:
                    json.dump(paraphrases, f)
                with open(f"{output_path}/paraphrases_for_generation.pkl", "wb") as f:
                    pickle.dump(gen_text, f)

    with open(f"{output_path}/paraphrases.json", "w") as f:
        json.dump(paraphrases, f)
    with open(f"{output_path}/paraphrases_for_generation.pkl", "wb") as f:
        pickle.dump(gen_text, f)

    metadata = {
        "paraphrase_model": args.paraphrase_model,
        "fold": args.fold,
        "lex_diversity": args.lex_diversity,
        "order_diversity": args.order_diversity,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_length": args.max_length,
        "do_sample": args.do_sample,
        "num_samples_per_class": args.num_samples_per_class,
        "gpu_mem": args.gpu_mem,
        "cpu_mem": args.cpu_mem,
    }
    with open(f"{output_path}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)