import pytest
from api.server import app


import multiprocessing


@pytest.fixture(scope="session", autouse=True)
def set_multiprocessing_start_method():
    """Forces multiprocessing to use 'spawn' to avoid CUDA initialization errors."""
    try:
        multiprocessing.set_start_method("spawn")
    except RuntimeError:
        # Context has already been set
        pass


@pytest.fixture
def client():
    """Configures the app for testing and provides a test client."""
    app.config.update(
        {
            "TESTING": True,
        }
    )

    with app.test_client() as client:
        yield client


def test_server_launches_and_lists_models(client):
    """Test that the server starts and the /models endpoint works."""
    response = client.get("/models")

    assert response.status_code == 200
    data = response.get_json()

    assert "models" in data
    assert isinstance(data["models"], list)
    assert "microsoft/phi-2" in data["models"]


def test_chat_entropy_calculation(client):
    """
    Test the /chat endpoint.
    This effectively tests:
    1. Model loading (Model.from_name)
    2. Tokenization
    3. Forward pass (entropy calculation)
    4. Response formatting
    """

    # Basic payload
    payload = {
        "model": "microsoft/phi-2",  # Using phi-2 as it's smaller than Qwen-7B
        "prompt": "The quick brown fox jumps over the lazy dog.",
        "system_prompt": "You are a helpful assistant.",
    }

    # Send POST request
    # NOTE: This call will take time on the first run as it downloads/loads the model
    response = client.post("/chat", json=payload)

    # Check for successful response
    assert response.status_code == 200, f"Request failed: {response.text}"

    data = response.get_json()

    # Validate structure
    assert "cross_entropy" in data
    assert "system_prompt_cross_entropy" in data
    assert "entropies" in data

    # Validate logic
    entropies = data["entropies"]
    assert len(entropies) > 0

    # Check the first token structure
    first_token = entropies[0]
    assert "token_id" in first_token
    assert "token_str" in first_token
    assert "entropy" in first_token
    assert "system_prompt_entropy" in first_token

    # Basic sanity check on types
    assert isinstance(data["cross_entropy"], float)
    assert isinstance(first_token["entropy"], float)

    print(f"\nTest Successful. Received {len(entropies)} tokens.")
    print(f"Overall Cross Entropy: {data['cross_entropy']}")
