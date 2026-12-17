"""Password hashing when the bcrypt wheel is missing, and malformed hashes."""
import pytest

import auth_utils
from auth_utils import get_password_hash, verify_password


@pytest.fixture
def no_bcrypt(monkeypatch):
    monkeypatch.setattr(auth_utils, "bcrypt", None)


def test_scrypt_fallback_round_trip(no_bcrypt):
    hashed = get_password_hash("correct horse battery staple")
    parts = hashed.split("$")
    assert hashed.startswith("$scrypt$")
    assert len(parts) == 4
    assert len(bytes.fromhex(parts[2])) == 16  # salt
    assert len(bytes.fromhex(parts[3])) == 32  # derived key
    assert verify_password("correct horse battery staple", hashed) is True
    assert verify_password("correct horse battery stapler", hashed) is False


def test_scrypt_fallback_salts_every_hash(no_bcrypt):
    first, second = get_password_hash("same"), get_password_hash("same")
    assert first != second
    assert verify_password("same", first) and verify_password("same", second)


def test_scrypt_hash_verifies_even_after_bcrypt_is_installed(no_bcrypt, monkeypatch):
    hashed = get_password_hash("portable")
    monkeypatch.undo()
    assert auth_utils.bcrypt is not None
    assert verify_password("portable", hashed) is True


def test_scrypt_fallback_applies_the_same_72_byte_limit(no_bcrypt):
    long_password = "x" * 72
    hashed = get_password_hash(long_password + "ignored-tail")
    assert verify_password(long_password, hashed) is True
    assert verify_password("x" * 71, hashed) is False


@pytest.mark.parametrize(
    "malformed",
    [
        "$scrypt$",
        "$scrypt$abcd",
        "$scrypt$zz$00",
        "$scrypt$00$not-hex",
        "$scrypt$00$11$extra",
    ],
)
def test_malformed_scrypt_hashes_are_rejected_not_raised(malformed):
    assert verify_password("anything", malformed) is False


def test_unknown_hash_formats_are_rejected():
    assert verify_password("anything", "plaintext-password") is False
    assert verify_password("anything", "$2b$12$tooshort") is False


def test_nul_bytes_and_empty_inputs_never_verify(no_bcrypt):
    hashed = get_password_hash("abc")
    assert verify_password("abc\x00", hashed) is False
    assert verify_password("", hashed) is False
    assert verify_password("abc", "") is False
