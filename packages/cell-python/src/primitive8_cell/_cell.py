from __future__ import annotations

import hashlib
import os
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable, Literal, NamedTuple

from ._engine import CellError, WasmTokenizer

Special = Literal["allow", "text", "deny"]
_SPECIAL = {"allow": 0, "text": 1, "deny": 2}
_GGUF_HEADER_MAX = 32 * 1024 * 1024


class _Vocabulary(NamedTuple):
    file: str
    url: str
    sha256: str


# The same pinned files as the npm package (packages/cell/src/vocabularies.js); a test compares the two lists.
VOCABULARIES = {
    "gpt2": _Vocabulary(
        "gpt2.tokenizer.json",
        "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json",
        "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    ),
    "qwen2.5": _Vocabulary(
        "qwen2.5.tokenizer.json",
        "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer.json",
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    ),
    "cl100k": _Vocabulary(
        "cl100k_base.tiktoken",
        "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    ),
    "o200k": _Vocabulary(
        "o200k_base.tiktoken",
        "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
        "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    ),
}
ALIASES = {"gpt-4o": "o200k", "gpt-4": "cl100k", "gpt-3.5": "cl100k"}


def _hf_url(source: str) -> str:
    match = re.fullmatch(r"hf:([\w.-]+)/([\w.-]+)(?:@([\w.-]+))?(?:/(.+))?", source)
    if not match:
        raise CellError(f'Cell: "{source}" should look like hf:owner/repo or hf:owner/repo/file')
    owner, repo, revision, file = match.groups()
    return f"https://huggingface.co/{owner}/{repo}/resolve/{revision or 'main'}/{urllib.parse.quote(file or 'tokenizer.json')}"


class _KeepTokenHome(urllib.request.HTTPRedirectHandler):
    """Hugging Face redirects downloads to another host, which must not receive the token."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


def _download(url: str, token: str | None, limit: int | None = None) -> bytes:
    headers = {"User-Agent": "primitive8-cell"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if limit:
        headers["Range"] = f"bytes=0-{limit - 1}"
    try:
        with urllib.request.build_opener(_KeepTokenHome).open(urllib.request.Request(url, headers=headers), timeout=60) as response:
            return response.read(limit) if limit else response.read()
    except urllib.error.HTTPError as error:
        hint = " It is private or gated: pass token=... if you have access." if error.code in (401, 403) else ""
        raise CellError(f"Cell: could not download {url}: HTTP {error.code}.{hint}") from error
    except urllib.error.URLError as error:
        raise CellError(f"Cell: could not download {url}: {error.reason}") from error


def _named(name: str) -> tuple[bytes, str]:
    vocabulary = VOCABULARIES[ALIASES.get(name, name)]
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "primitive8-cell"
    cached = root / f"{vocabulary.sha256[:16]}-{vocabulary.file}"
    try:
        data = cached.read_bytes()
        if hashlib.sha256(data).hexdigest() == vocabulary.sha256:
            return data, vocabulary.file
    except OSError:
        pass
    data = _download(vocabulary.url, None)
    if hashlib.sha256(data).hexdigest() != vocabulary.sha256:
        raise CellError(f"Cell: the download of {name} does not match its checksum")
    try:  # a cache that cannot be written is not an error
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as part:
            part.write(data)
        os.replace(part.name, cached)
    except OSError:
        pass
    return data, vocabulary.file


class Cell:
    """A loaded tokenizer. Make one with :meth:`Cell.load`. Safe to use from several threads."""

    def __init__(self, data: bytes, name: str = "", *, special: Special | None = None, add_special: bool = True) -> None:
        text_start = data[:64].lstrip()[:1]
        gguf = data[:4] == b"GGUF"
        if not gguf and text_start != b"{" and not name.endswith((".json", ".tiktoken")):
            raise CellError('Cell: pass name= with the file name of this vocabulary, for example name="cl100k_base.tiktoken"')
        self.name = name or ("model.gguf" if gguf else "vocabulary.tokenizer.json")
        self._special = special or ("allow" if gguf or text_start == b"{" or name.endswith(".json") else "deny")
        self._add_special = add_special
        self._engine = WasmTokenizer(data, self.name)

    @classmethod
    def load(
        cls,
        source: str | os.PathLike[str] | bytes,
        *,
        name: str | None = None,
        token: str | None = None,
        special: Special | None = None,
        add_special: bool = True,
    ) -> Cell:
        """Loads a vocabulary.

        ``source`` is a name (``"gpt-4o"``, ``"gpt-4"``, ``"qwen2.5"``, ``"gpt2"``), a Hugging Face model (``"hf:owner/repo"``,
        or ``"hf:owner/repo/model.gguf"``), a URL, a file path, or the bytes of a ``tokenizer.json``, ``.tiktoken`` or GGUF file.
        Only the header of a GGUF file is read. ``token`` is a Hugging Face token for private or gated models.
        """
        options = {"special": special, "add_special": add_special}
        if isinstance(source, (bytes, bytearray, memoryview)):
            return cls(bytes(source), name or "", **options)
        target = os.fspath(source)
        if isinstance(source, str) and ALIASES.get(target, target) in VOCABULARIES:
            data, file = _named(target)
            return cls(data, name or file, **options)
        if target.startswith("hf:"):
            target = _hf_url(target)
        if re.match(r"https?://", target):
            file = urllib.parse.unquote(urllib.parse.urlsplit(target).path.rsplit("/", 1)[-1])
            data = _download(target, token, _GGUF_HEADER_MAX if file.endswith(".gguf") else None)
            return cls(data, name or file, **options)
        path = Path(target)
        if not path.is_file():
            names = ", ".join([*VOCABULARIES, *ALIASES])
            raise CellError(f'Cell: "{target}" is not a file or a known vocabulary. Names that work: {names}. Or pass "hf:owner/repo" or a URL.')
        with path.open("rb") as file_handle:
            data = file_handle.read(_GGUF_HEADER_MAX if path.suffix == ".gguf" else -1)
        return cls(data, name or path.name, **options)

    def encode(self, text: str, *, special: Special | None = None, add_special: bool | None = None) -> list[int]:
        """Token ids of ``text``. ``special`` decides what text such as ``<|endoftext|>`` becomes: the token, plain text, or an error."""
        mode = special or self._special
        if mode not in _SPECIAL:
            raise CellError('Cell: special must be "allow", "text" or "deny"')
        prefix = self._add_special if add_special is None else add_special
        return self._engine.encode(text.encode("utf-8"), _SPECIAL[mode] | (int(prefix) << 8))

    def count(self, text: str, *, special: Special | None = None, add_special: bool | None = None) -> int:
        """Number of tokens in ``text``."""
        return len(self.encode(text, special=special, add_special=add_special))

    def decode(self, ids: Iterable[int]) -> str:
        """Text of the token ids."""
        return self.decode_bytes(ids).decode("utf-8", "replace")

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        """Bytes of the token ids, which may end in the middle of a character."""
        return self._engine.decode(list(ids))

    def __repr__(self) -> str:
        return f"Cell({self.name!r})"
