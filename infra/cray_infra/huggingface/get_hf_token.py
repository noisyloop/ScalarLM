from cray_infra.util.get_config import get_config

import os
import logging

logger = logging.getLogger(__name__)


def get_hf_token() -> str:
    """Resolve the Hugging Face Hub token.

    Order: ``HF_TOKEN`` env -> ``hf_token`` config (``SCALARLM_HF_TOKEN``)
    -> Fernet-decrypted ``hf_encrypted_token`` using ``encryption_key``
    (both must be supplied by the operator) -> ``""`` (anonymous access,
    which works for every public model).

    The repository no longer ships a default encrypted token or key: a key
    stored next to its ciphertext in source protects nothing.
    """
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]

    config = get_config()

    if config["hf_token"]:
        return config["hf_token"]

    encrypted_token = config.get("hf_encrypted_token")
    key = config.get("encryption_key")
    if encrypted_token and key:
        from cryptography.fernet import Fernet, InvalidToken

        if isinstance(encrypted_token, str):
            encrypted_token = encrypted_token.encode()
        if isinstance(key, str):
            key = key.encode()
        try:
            return Fernet(key).decrypt(encrypted_token).decode()
        except (InvalidToken, ValueError) as e:
            logger.error(
                "Could not decrypt hf_encrypted_token with the configured "
                "encryption_key (%s); continuing without a Hugging Face token.",
                type(e).__name__,
            )

    return ""


def export_hf_token() -> None:
    """Export the resolved token for huggingface_hub, if there is one.

    An empty value is never exported, so anonymous access is not confused
    with an (invalid) empty credential.
    """
    token = get_hf_token()
    if token:
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
