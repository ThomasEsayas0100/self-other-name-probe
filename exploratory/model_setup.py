"""Pinned Hugging Face checkpoint revisions used for the reruns."""

QWEN_CHAT = ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218")
QWEN_BASE = ("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4")


def qwen_tokenizer():
    from transformers import AutoTokenizer

    repo, revision = QWEN_CHAT
    return AutoTokenizer.from_pretrained(repo, revision=revision)


def require_gpu():
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This runner requires a CUDA GPU with bfloat16 support.")


def load_qwen(checkpoint):
    import torch
    from transformers import AutoModelForCausalLM

    require_gpu()
    repo, revision = checkpoint
    return AutoModelForCausalLM.from_pretrained(
        repo, revision=revision, dtype=torch.bfloat16
    ).to("cuda").eval()
