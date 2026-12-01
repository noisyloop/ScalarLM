"""Helper to produce an operator-owned encrypted HF token.

Usage (never commit the key or the output to the repository):

    python -m cray_infra.huggingface.encrypt

Then provide both values to the deployment through secrets, e.g.
SCALARLM_ENCRYPTION_KEY and SCALARLM_HF_ENCRYPTED_TOKEN, or simply set
HF_TOKEN from a Kubernetes/Docker secret, which is simpler and equally safe.
"""

import getpass

from cryptography.fernet import Fernet


def main():
    key = Fernet.generate_key()
    plaintext = getpass.getpass("Hugging Face token: ")
    encrypted = Fernet(key).encrypt(plaintext.encode())
    assert Fernet(key).decrypt(encrypted).decode() == plaintext
    print(f"encryption_key:     {key.decode()}")
    print(f"hf_encrypted_token: {encrypted.decode()}")


if __name__ == "__main__":
    main()
