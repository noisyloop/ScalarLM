"""
Unit tests for cray_infra.huggingface.get_hf_token.

Contract under test: docs/configuration.md §3 — four-way HF token
resolution (HF_TOKEN env → config.hf_token plaintext → Fernet-decrypted
fallback).
"""

import os

import pytest

from cray_infra.huggingface.get_hf_token import get_hf_token


def _empty_yaml_path(tmp_path, monkeypatch):
    path = tmp_path / "does-not-exist.yaml"
    monkeypatch.setenv("SCALARLM_CONFIG_PATH", str(path))
    return path


def test_hf_token_env_wins_over_config_plaintext(tmp_path, monkeypatch):
    _empty_yaml_path(tmp_path, monkeypatch)
    monkeypatch.setenv("HF_TOKEN", "from-env")
    monkeypatch.setenv("SCALARLM_HF_TOKEN", "from-config")

    assert get_hf_token() == "from-env"


def test_hf_token_env_wins_over_encrypted_fallback(tmp_path, monkeypatch):
    _empty_yaml_path(tmp_path, monkeypatch)
    monkeypatch.setenv("HF_TOKEN", "from-env")
    # No SCALARLM_HF_TOKEN → plaintext is empty → encrypted fallback would
    # normally kick in; HF_TOKEN short-circuits it.

    assert get_hf_token() == "from-env"


def test_hf_token_config_plaintext_beats_encrypted(tmp_path, monkeypatch):
    _empty_yaml_path(tmp_path, monkeypatch)
    monkeypatch.setenv("SCALARLM_HF_TOKEN", "plaintext-token")

    assert get_hf_token() == "plaintext-token"


def test_hf_token_defaults_to_anonymous(tmp_path, monkeypatch):
    # No HF_TOKEN, no plaintext, and no operator-supplied ciphertext/key:
    # resolve to "" (anonymous Hub access). No credential ships in source.
    _empty_yaml_path(tmp_path, monkeypatch)

    assert get_hf_token() == ""


def test_hf_token_no_default_credential_in_config():
    from cray_infra.util.default_config import Config

    cfg = Config()
    assert cfg.hf_token == ""
    assert cfg.hf_encrypted_token == ""
    assert cfg.encryption_key == ""


def test_hf_token_operator_encrypted_token_decrypts(tmp_path, monkeypatch):
    from cryptography.fernet import Fernet

    _empty_yaml_path(tmp_path, monkeypatch)
    key = Fernet.generate_key()
    monkeypatch.setenv("SCALARLM_ENCRYPTION_KEY", key.decode())
    monkeypatch.setenv(
        "SCALARLM_HF_ENCRYPTED_TOKEN",
        Fernet(key).encrypt(b"operator-token").decode(),
    )

    assert get_hf_token() == "operator-token"


def test_hf_token_bad_key_falls_back_to_anonymous(tmp_path, monkeypatch):
    from cryptography.fernet import Fernet

    _empty_yaml_path(tmp_path, monkeypatch)
    monkeypatch.setenv("SCALARLM_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv(
        "SCALARLM_HF_ENCRYPTED_TOKEN",
        Fernet(Fernet.generate_key()).encrypt(b"x").decode(),
    )

    assert get_hf_token() == ""


def test_export_hf_token_skips_empty(tmp_path, monkeypatch):
    from cray_infra.huggingface.get_hf_token import export_hf_token

    _empty_yaml_path(tmp_path, monkeypatch)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    export_hf_token()

    assert "HUGGING_FACE_HUB_TOKEN" not in os.environ
