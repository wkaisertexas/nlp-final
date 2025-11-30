from flask import Flask, jsonify, request
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from dataclasses import dataclass, field, asdict
import torch.nn.functional as F

app = Flask(__name__)


@dataclass(kw_only=True)
class TokenSerialization:
    """Represents a single token"""

    token_id: int
    token_str: str
    entropy: float
    system_prompt_entropy: float | None


@dataclass(kw_only=True)
class ChatInput:
    system_prompt: str
    prompt: str
    model: str


@dataclass(kw_only=True)
class ChatResponse:
    cross_entropy: float
    system_prompt_cross_entropy: float
    entropies: list[TokenSerialization] = field(default_factory=list)
    """Render-able token entropies"""


SUPPORTED_MODELS = [
    "microsoft/phi-2",
    "Qwen/Qwen2.5-7B-Instruct",
]

models: dict[str, "Model"] = {}
"""Mapping between model name and model"""


@dataclass(kw_only=True)
class Model:
    name: str
    model: AutoModelForCausalLM
    tokenizer: AutoTokenizer

    def from_name(name: str) -> "Model":
        """Loads a model from a name"""
        prev_model = models.get(name)
        if prev_model is not None:
            return prev_model

        model = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype="auto", trust_remote_code=True
        )
        tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)

        ret_model = Model(
            name=name,
            model=model,
            tokenizer=tokenizer,
        )

        models[name] = ret_model

        return ret_model


@app.route("/models", methods=["GET"])
def get_models() -> dict:
    return jsonify({"models": SUPPORTED_MODELS})


def make_chat_response(chat_input: ChatInput) -> ChatResponse:
    # get the model
    model_wrapper = Model.from_name(chat_input.model)

    tokenizer = model_wrapper.tokenizer
    model = model_wrapper.model

    def get_token_losses(input_ids):
        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        # Shift logits and labels so we predict the *next* token
        logits = outputs.logits[:, :-1, :]
        labels = input_ids[:, 1:]

        # Calculate Cross Entropy per token
        loss_per_token = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            reduction="none",
        )
        return loss_per_token, labels.flatten()

    prompt_ids = tokenizer.encode(chat_input.prompt, return_tensors="pt")
    base_losses, base_tokens = get_token_losses(prompt_ids)

    # 2. Calculate System Entropy (System Prompt + Prompt)
    sys_losses = None
    if chat_input.system_prompt:
        sys_ids = tokenizer.encode(chat_input.system_prompt, return_tensors="pt")
        combined_ids = torch.cat([sys_ids, prompt_ids], dim=1)
        full_losses, _ = get_token_losses(combined_ids)

        # We only care about the losses corresponding to the prompt tokens.
        # Since prompt_ids generates `len(prompt_ids) - 1` predictions in the base pass,
        # we take the last N items from the combined pass to align them.
        num_prompt_tokens = base_losses.size(0)
        sys_losses = full_losses[-num_prompt_tokens:]

    entropies: list[TokenSerialization] = []

    seq_len = base_losses.size(0)
    for i in range(seq_len):
        token_id = int(base_tokens[i].item())
        token_str = tokenizer.decode(token_id)

        ent_val = float(base_losses[i].item())
        sys_ent_val = float(sys_losses[i].item()) if sys_losses is not None else ent_val

        entropies.append(
            TokenSerialization(
                token_id=token_id,
                token_str=token_str,
                entropy=ent_val,
                system_prompt_entropy=sys_ent_val,
            )
        )

    return ChatResponse(
        cross_entropy=float(base_losses.mean().item()),
        system_prompt_cross_entropy=float(sys_losses.mean().item())
        if sys_losses is not None
        else 0.0,
        entropies=entropies,
    )


@app.route("/chat", methods=["POST"])
def chat_interface_wrapper() -> dict:
    data = request.get_json(force=True, silent=True)
    if data is None:
        return jsonify({"error": "Invalid or missing JSON body"}), 400

    # model validation
    model_name = data.get("model")

    if model_name not in SUPPORTED_MODELS:
        return jsonify(
            {
                "error": f"Unsupported model '{model_name}'.",
                "supported_models": SUPPORTED_MODELS,
            }
        ), 400

    prompt = data.get("prompt")
    if prompt is None:
        return jsonify({"error": "Field 'prompt' is required"}), 400

    system_prompt = data.get("system_prompt", "")

    chat_input = ChatInput(
        system_prompt=system_prompt,
        prompt=prompt,
        model=model_name,
    )

    chat_response = make_chat_response(chat_input)

    return jsonify(asdict(chat_response))


if __name__ == "__main__":
    app.run(debug=True)
