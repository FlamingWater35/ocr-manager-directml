"""Where the provider credential lives: Windows Credential Manager, or an env.

The key is never written to the project, the agent's JSON, a log line or a
draft. `Connection.credential_id` names an entry; the entry itself lives
outside every document the app can export.

Three stores implement the same three calls (`get`, `set`, `delete`):

- `EnvSecrets`: `OCR_MANAGER_AGENT_KEY_<ID>` then `OCR_MANAGER_AGENT_API_KEY`.
  This is what tests and a managed/CI install use. An env value always wins,
  so a developer can point at a throwaway key without touching the machine.
- `WindowsSecrets`: ctypes calls into `advapi32` (CredReadW/CredWriteW/
  CredDeleteW). No pywin32 dependency; the project targets Windows only.
- `MemorySecrets`: for tests, and never reachable from the app.

A missing key is `None`, not an exception: "not configured yet" is a normal
state that the setup screen explains, and it must not look like a crash.
"""
from __future__ import annotations

import ctypes
import logging
import os
import re
from ctypes import wintypes
from typing import Protocol

logger = logging.getLogger(__name__)

TARGET_PREFIX = "ocr-manager-agent/"
ENV_ANY = "OCR_MANAGER_AGENT_API_KEY"
ENV_PREFIX = "OCR_MANAGER_AGENT_KEY_"
ERROR_NOT_FOUND = 1168
CRED_TYPE_GENERIC = 1
CRED_PERSIST_LOCAL_MACHINE = 2


class SecretError(RuntimeError):
    pass


def target_name(credential_id: str) -> str:
    return TARGET_PREFIX + (credential_id or "default")


def _env_name(credential_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9]+", "_", credential_id or "default").upper()
    return ENV_PREFIX + safe


class SecretStore(Protocol):
    def get(self, credential_id: str) -> str | None: ...
    def set(self, credential_id: str, secret: str) -> None: ...
    def delete(self, credential_id: str) -> None: ...


class EnvSecrets:
    """Environment-only store. Read-only on purpose: the app never writes an
    environment variable behind the user's back."""

    def get(self, credential_id: str) -> str | None:
        for name in (_env_name(credential_id), ENV_ANY):
            value = os.environ.get(name, "").strip()
            if value:
                return value
        return None

    def set(self, credential_id: str, secret: str) -> None:
        raise SecretError(f"set {_env_name(credential_id)} in the environment instead")

    def delete(self, credential_id: str) -> None:
        raise SecretError("environment credentials are removed by the environment")


class MemorySecrets:
    def __init__(self, values: dict[str, str] | None = None):
        self.values = dict(values or {})

    def get(self, credential_id: str) -> str | None:
        return self.values.get(credential_id)

    def set(self, credential_id: str, secret: str) -> None:
        self.values[credential_id] = secret

    def delete(self, credential_id: str) -> None:
        self.values.pop(credential_id, None)


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


class _CREDENTIALW(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", _FILETIME),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_byte)),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


class WindowsSecrets:
    """Windows Credential Manager, through advapi32 directly."""

    def __init__(self, username: str = "ocr-manager"):
        if os.name != "nt":
            raise SecretError("Windows Credential Manager is only available on Windows")
        self._advapi = ctypes.WinDLL("advapi32", use_last_error=True)
        self._username = username
        advapi = self._advapi
        advapi.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                     ctypes.POINTER(ctypes.POINTER(_CREDENTIALW))]
        advapi.CredReadW.restype = wintypes.BOOL
        advapi.CredWriteW.argtypes = [ctypes.POINTER(_CREDENTIALW), wintypes.DWORD]
        advapi.CredWriteW.restype = wintypes.BOOL
        advapi.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
        advapi.CredDeleteW.restype = wintypes.BOOL
        advapi.CredFree.argtypes = [ctypes.c_void_p]
        advapi.CredFree.restype = None

    def get(self, credential_id: str) -> str | None:
        pointer = ctypes.POINTER(_CREDENTIALW)()
        ok = self._advapi.CredReadW(target_name(credential_id), CRED_TYPE_GENERIC, 0, ctypes.byref(pointer))
        if not ok:
            error = ctypes.get_last_error()
            if error == ERROR_NOT_FOUND:
                return None
            raise SecretError(f"Credential Manager read failed ({error})")
        try:
            credential = pointer.contents
            size = int(credential.CredentialBlobSize)
            if size <= 0:
                return None
            raw = ctypes.string_at(credential.CredentialBlob, size)
            return raw.decode("utf-16-le", "replace")
        finally:
            self._advapi.CredFree(pointer)

    def set(self, credential_id: str, secret: str) -> None:
        encoded = secret.encode("utf-16-le")
        buffer = ctypes.create_string_buffer(encoded, len(encoded))
        credential = _CREDENTIALW()
        credential.Type = CRED_TYPE_GENERIC
        credential.TargetName = target_name(credential_id)
        credential.Comment = "OCR Manager Subtitle Agent"
        credential.CredentialBlobSize = len(encoded)
        credential.CredentialBlob = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_byte))
        credential.Persist = CRED_PERSIST_LOCAL_MACHINE
        credential.UserName = self._username
        if not self._advapi.CredWriteW(ctypes.byref(credential), 0):
            raise SecretError(f"Credential Manager write failed ({ctypes.get_last_error()})")

    def delete(self, credential_id: str) -> None:
        if not self._advapi.CredDeleteW(target_name(credential_id), CRED_TYPE_GENERIC, 0):
            error = ctypes.get_last_error()
            if error != ERROR_NOT_FOUND:
                raise SecretError(f"Credential Manager delete failed ({error})")


def default_store() -> SecretStore:
    """Credentials: env first (it is also the only store on non-Windows), then
    Credential Manager. A machine where both fail still opens the setup screen;
    the failure is reported there, not raised at import."""
    try:
        return WindowsSecrets()
    except Exception:                                   # noqa: BLE001 - e.g. non-Windows, restricted
        return EnvSecrets()


def get_key(credential_id: str, store: SecretStore | None = None) -> str | None:
    env = EnvSecrets().get(credential_id)
    if env:
        return env
    try:
        return (store or default_store()).get(credential_id)
    except SecretError as exc:
        logger.warning("could not read the provider credential: %s", exc)
        return None


def key_source(credential_id: str, store: SecretStore | None = None) -> str:
    """Where a key would come from, for the setup screen: "environment",
    "credential store" or "missing"."""
    if EnvSecrets().get(credential_id):
        return "environment"
    try:
        if (store or default_store()).get(credential_id):
            return "credential store"
    except SecretError:
        pass
    return "missing"


def save_key(credential_id: str, secret: str, store: SecretStore | None = None) -> None:
    store = store or default_store()
    if isinstance(store, EnvSecrets):
        raise SecretError(f"this build reads the key from {_env_name(credential_id)} or {ENV_ANY}")
    if secret.strip():
        store.set(credential_id, secret)
    else:
        # An empty box means "forget this key", not "store an empty secret".
        store.delete(credential_id)