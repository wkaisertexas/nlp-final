from flask import Flask, jsonify, request
from flask_cors import CORS
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from dataclasses import dataclass, field, asdict
import torch.nn.functional as F

app = Flask(__name__)
CORS(app)


@dataclass(kw_only=True)
class TokenSerialization:
    """Represents a single token"""

    token_id: int
    token_str: str
    entropies: list[float]
    """Array of entropies: [base_entropy, system_prompt_1_entropy, system_prompt_2_entropy, ...]"""


@dataclass(kw_only=True)
class ChatInput:
    system_prompts: list[str]
    prompt: str
    model: str


@dataclass(kw_only=True)
class ChatResponse:
    cross_entropies: list[float]
    """Array of cross entropies: [base_cross_entropy, system_prompt_1_cross_entropy, ...]"""
    entropies: list[TokenSerialization] = field(default_factory=list)
    """Render-able token entropies"""
    prefix: str = ""
    """The very first token (which does not receive entropy analysis) as a string."""


SUPPORTED_MODELS = [
    "microsoft/phi-2",
    # "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-4B"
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

        if torch.cuda.is_available():
            model = model.to("cuda")

        ret_model = Model(
            name=name,
            model=model,
            tokenizer=tokenizer,
        )

        models[name] = ret_model

        return ret_model


@app.route("/models", methods=["GET"])
def get_models() -> dict:
    return jsonify({"models": SUPPORTED_MODELS}) # type: ignore


def make_chat_response(chat_input: ChatInput) -> ChatResponse:
    # get the model
    model_wrapper = Model.from_name(chat_input.model)

    tokenizer = model_wrapper.tokenizer
    model = model_wrapper.model
    device = model.device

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

    prompt_ids = tokenizer.encode(chat_input.prompt, return_tensors="pt").to(device)
    # The first token is not included in the per-token cross-entropy because of label shifting
    # (we predict the next token). Capture that first token's string to return as `prefix`.
    prefix_token = ""
    if prompt_ids.size(1) > 0:
        first_token_id = int(prompt_ids[0, 0].item())
        prefix_token = tokenizer.decode(first_token_id)
    base_losses, base_tokens = get_token_losses(prompt_ids)
    num_prompt_tokens = base_losses.size(0)

    # Store all losses variants: [base, system_prompt_1, system_prompt_2, ...]
    all_losses: list[torch.Tensor] = [base_losses]
    cross_entropies: list[float] = [float(base_losses.mean().item())]

    # Calculate losses for each system prompt
    for system_prompt in chat_input.system_prompts:
        sys_ids = tokenizer.encode(system_prompt, return_tensors="pt").to(device)
        combined_ids = torch.cat([sys_ids, prompt_ids], dim=1)
        full_losses, _ = get_token_losses(combined_ids)

        # Extract the losses corresponding to the prompt tokens
        sys_losses = full_losses[-num_prompt_tokens:]
        all_losses.append(sys_losses)
        cross_entropies.append(float(sys_losses.mean().item()))

    # Build token serializations
    entropies: list[TokenSerialization] = []
    for i in range(num_prompt_tokens):
        token_id = int(base_tokens[i].item())
        token_str = tokenizer.decode(token_id)

        # Collect entropy values for this token across all variants
        token_entropies = [float(losses[i].item()) for losses in all_losses]

        entropies.append(
            TokenSerialization(
                token_id=token_id,
                token_str=token_str,
                entropies=token_entropies,
            )
        )

    return ChatResponse(
        cross_entropies=cross_entropies,
        entropies=entropies,
        prefix=prefix_token,
    )

@app.route("/chat", methods=["POST"])
def chat_interface_wrapper() -> dict:
    data = request.get_json(force=True, silent=True)
    if data is None:
        return jsonify({"error": "Invalid or missing JSON body"}), 400 # type: ignore

    # model validation
    model_name = data.get("model")

    if model_name not in SUPPORTED_MODELS:
        return jsonify(
            {
                "error": f"Unsupported model '{model_name}'.",
                "supported_models": SUPPORTED_MODELS,
            }
        ), 400 # type: ignore

    prompt = data.get("prompt")
    if prompt is None:
        return jsonify({"error": "Field 'prompt' is required"}), 400 # type: ignore
    
    # Handle system_prompts as either a single string or an array
    system_prompts_input = data.get("system_prompts", [])
    if isinstance(system_prompts_input, str):
        system_prompts = [system_prompts_input] if system_prompts_input else []
    elif isinstance(system_prompts_input, list):
        system_prompts = system_prompts_input
    else:
        return jsonify({"error": "Field 'system_prompts' must be a string or array"}), 400 # type: ignore

    chat_input = ChatInput(
        system_prompts=system_prompts,
        prompt=prompt,
        model=model_name,
    )

    chat_response = make_chat_response(chat_input)

    return jsonify(asdict(chat_response)) # type: ignore
if __name__ == "__main__":
    app.run(debug=True)
