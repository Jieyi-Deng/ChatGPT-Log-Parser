from __future__ import annotations
import ast
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib.parse import urlparse
import pandas as pd


# registrable domain
COMMON_PUBLIC_SUFFIXES = {
    # UK
    "co.uk", "org.uk", "ac.uk", "gov.uk", "net.uk", "me.uk",
    # AU
    "com.au", "net.au", "org.au", "edu.au", "gov.au", "id.au",
    # NZ
    "co.nz", "org.nz", "net.nz", "govt.nz", "ac.nz",
    # JP
    "co.jp", "or.jp", "ne.jp", "ac.jp", "go.jp",
    # BR
    "com.br", "net.br", "org.br", "gov.br",
    # CN / TW / HK
    "com.cn", "net.cn", "org.cn", "gov.cn", "edu.cn",
    "com.tw", "net.tw", "org.tw", "edu.tw", "gov.tw",
    "com.hk", "net.hk", "org.hk", "edu.hk", "gov.hk",
    # KR
    "co.kr", "or.kr", "ne.kr", "re.kr", "go.kr",
    # ZA
    "co.za", "org.za", "gov.za", "ac.za",
    # IN
    "co.in", "firm.in", "net.in", "org.in", "gen.in", "ind.in",
}


def to_yyyy_mm_dd(ts: Any) -> Optional[str]:
    if ts is None:
        return None
    try:
        ts_f = float(ts)
    except Exception:
        return None
    return datetime.fromtimestamp(ts_f, tz=timezone.utc).date().isoformat()


def flatten_parts(parts: Any) -> list[str]:
    out: list[str] = []
    if isinstance(parts, str):
        return [parts]
    if not isinstance(parts, list):
        return out
    for p in parts:
        if isinstance(p, str):
            out.append(p)
        elif isinstance(p, dict):
            if isinstance(p.get("text"), str):
                out.append(p["text"])
            elif isinstance(p.get("content"), str):
                out.append(p["content"])
    return out


def registrable_domain(hostname: str | None) -> str | None:
    if not hostname:
        return None
    h = hostname.lower().strip(".")
    if h.startswith("www."):
        h = h[4:]

    parts = h.split(".")
    if len(parts) <= 2:
        return h

    suf3 = ".".join(parts[-3:])
    if suf3 in COMMON_PUBLIC_SUFFIXES:
        return ".".join(parts[-4:]) if len(parts) >= 4 else h

    suf2 = ".".join(parts[-2:])
    if suf2 in COMMON_PUBLIC_SUFFIXES:
        return ".".join(parts[-3:])

    return ".".join(parts[-2:])


def domain_from_url(url: str) -> str | None:
    try:
        host = urlparse(url).hostname
        return registrable_domain(host)
    except Exception:
        return None


def collect_list_str_values(obj: Any, key: str) -> list[str]:
    out: list[str] = []

    def rec(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if k == key and isinstance(v, list):
                    out.extend([i for i in v if isinstance(i, str)])
                rec(v)
        elif isinstance(x, list):
            for it in x:
                rec(it)

    rec(obj)
    return out


def iter_conversations(root: Any) -> Iterable[dict]:
    """
    - root::list[conversation]
    - root::dict
    - root::conversation dict
    """
    if isinstance(root, list):
        for x in root:
            if isinstance(x, dict):
                yield x
        return

    if isinstance(root, dict):
        for k in ("conversations", "items", "data"):
            v = root.get(k)
            if isinstance(v, list):
                for x in v:
                    if isinstance(x, dict):
                        yield x
                return

        if "mapping" in root and isinstance(root.get("mapping"), (dict, type(None))):
            yield root
            return

    raise ValueError("Unsupported structure. Expect list[conversation] or dict container.")


def try_parse_json_like(s: str) -> Any:
    s_strip = s.strip()
    if not s_strip:
        raise ValueError("Empty")
    try:
        return json.loads(s_strip)
    except Exception:
        return ast.literal_eval(s_strip)


def extract_balanced(text: str, start: int, open_ch: str, close_ch: str) -> Optional[str]:
    depth = 0
    in_str = False
    esc = False

    for i in range(start, len(text)):
        ch = text[i]

        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            continue

        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def extract_conversation_json_objects_from_html(html_text: str) -> list[dict]:
    """
    Core goal: Extract JSON objects or arrays from the HTML that may contain mapping/title/create_time.
    Returns a list of raw conversation dicts (no field normalization/cleanup applied).
    """
    candidates: list[Any] = []

    # 1) Extract <script> contents
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html_text, flags=re.DOTALL | re.IGNORECASE)

    # 2) Within each script, try:
    #    - Direct JSON (the entire block is {..} or [..])
    #    - JSON embedded in variable assignments that contains "mapping"
    for sc in scripts:
        sc_strip = sc.strip()

        # 2.1 Parse the whole block directly
        if (sc_strip.startswith("{") and sc_strip.endswith("}")) or (sc_strip.startswith("[") and sc_strip.endswith("]")):
            try:
                candidates.append(try_parse_json_like(sc_strip))
                continue
            except Exception:
                pass

        # 2.2 Locate "mapping" and search backwards for the nearest { or [
        if '"mapping"' in sc or "'mapping'" in sc:
            # Prefer JSON-style "mapping"
            for needle in ['"mapping"', "'mapping'"]:
                pos = sc.find(needle)
                if pos == -1:
                    continue

                # Try extracting the nearest object {..}
                obj_start = sc.rfind("{", 0, pos)
                if obj_start != -1:
                    blob = extract_balanced(sc, obj_start, "{", "}")
                    if blob:
                        try:
                            candidates.append(try_parse_json_like(blob))
                        except Exception:
                            pass

                # Try extracting the nearest array [..]
                arr_start = sc.rfind("[", 0, pos)
                if arr_start != -1:
                    blob = extract_balanced(sc, arr_start, "[", "]")
                    if blob:
                        try:
                            candidates.append(try_parse_json_like(blob))
                        except Exception:
                            pass

    # 3) From candidates, collect items that can be iterated as conversations
    convos: list[dict] = []
    for cand in candidates:
        try:
            for c in iter_conversations(cand):
                if isinstance(c, dict) and ("mapping" in c or "title" in c):
                    convos.append(c)
        except Exception:
            continue

    # 4) Deduplicate (roughly) using title + create_time + mapping keys
    seen = set()
    uniq: list[dict] = []
    for c in convos:
        key = (
            c.get("title"),
            c.get("create_time"),
            tuple(sorted((c.get("mapping") or {}).keys())) if isinstance(c.get("mapping"), dict) else None,
        )
        if key not in seen:
            seen.add(key)
            uniq.append(c)

    return uniq


def parse_conversation(convo: dict) -> dict:
    """
    Output format follows the requested schema:
    - create_time: YYYY-MM-DD
    - user_contents: list of content strings only (no per-message create_time)
    - source_file is omitted

    Also extracts:
    title/create_time/safe_urls/blocked_urls/default_model_slug

    From mapping: user content, language, model_slug, default_model_slug.

    Merges mapping-level safe_urls with top-level safe_urls and stores registrable domains as safe_domains.
    """
    title = convo.get("title")
    create_time = to_yyyy_mm_dd(convo.get("create_time"))
    top_default_model_slug = convo.get("default_model_slug")

    top_safe_urls = convo.get("safe_urls") or []
    top_blocked_urls = convo.get("blocked_urls") or []

    mapping = convo.get("mapping") or {}

    mapping_safe_urls = collect_list_str_values(mapping, "safe_urls")

    safe_domains: set[str] = set()
    for u in list(top_safe_urls) + list(mapping_safe_urls):
        if isinstance(u, str):
            d = domain_from_url(u)
            if d:
                safe_domains.add(d)

    blocked_domains: set[str] = set()
    for u in top_blocked_urls:
        if isinstance(u, str):
            d = domain_from_url(u)
            if d:
                blocked_domains.add(d)

    user_contents: list[str] = []
    languages: set[str] = set()
    model_slugs: set[str] = set()
    mapping_default_model_slugs: set[str] = set()

    if isinstance(mapping, dict):
        for node in mapping.values():
            if not isinstance(node, dict):
                continue
            msg = node.get("message")
            if not isinstance(msg, dict):
                continue

            author = msg.get("author") or {}
            role = author.get("role")

            content = msg.get("content") or {}
            ctype = content.get("content_type")
            parts = flatten_parts(content.get("parts"))
            text = "\n".join(parts).strip()

            if role == "user" and text:
                user_contents.append(text)

            meta = msg.get("metadata") or {}
            lang = content.get("language") or meta.get("language")
            if isinstance(lang, str) and lang.strip():
                languages.add(lang.strip())
            elif ctype == "code":
                languages.add("unknown")

            ms = meta.get("model_slug")
            dms = meta.get("default_model_slug")
            if isinstance(ms, str) and ms:
                model_slugs.add(ms)
            if isinstance(dms, str) and dms:
                mapping_default_model_slugs.add(dms)

    return {
        "title": title,
        "create_time": create_time,  # YYYY-MM-DD
        "default_model_slug": top_default_model_slug,
        "safe_domains": sorted(safe_domains),
        "blocked_domains": sorted(blocked_domains),
        "languages": sorted(languages),
        "model_slugs": sorted(model_slugs),
        "mapping_default_model_slugs": sorted(mapping_default_model_slugs),
        "user_contents": user_contents,
    }


def parse_html_export_to_outputs(html_path: str | Path) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    html_text = Path(html_path).read_text(encoding="utf-8", errors="replace")

    raw_convos = extract_conversation_json_objects_from_html(html_text)

    # If no conversation JSON is found in the HTML, fall back to text-only extraction (mapping-level fields unavailable)
    if not raw_convos:
        # The fallback path avoids third-party dependencies and performs a very lightweight text extraction
        # Note: This only provides plain text for NLP. Fields like safe_urls/model_slug will be empty
        text_only = re.sub(r"<[^>]+>", " ", html_text)
        text_only = re.sub(r"\s+", " ", text_only).strip()
        parsed = [{
            "title": None,
            "create_time": None,
            "default_model_slug": None,
            "safe_domains": [],
            "blocked_domains": [],
            "languages": [],
            "model_slugs": [],
            "mapping_default_model_slugs": [],
            "user_contents": [text_only] if text_only else [],
        }]
    else:
        parsed = [parse_conversation(c) for c in raw_convos]

    convo_df = pd.DataFrame(parsed)

    rows = []
    for i, row in enumerate(parsed):
        for j, content in enumerate(row.get("user_contents", []) or []):
            rows.append({
                "conv_index": i,
                "msg_index": j,
                "title": row.get("title"),
                "create_time": row.get("create_time"),
                "content": content,
            })
    user_df = pd.DataFrame(rows)

    return parsed, convo_df, user_df


if __name__ == "__main__":
    # Your Html File Path
    html_path = "Your Html File Path"
    parsed_list, convo_df, user_df = parse_html_export_to_outputs(html_path)
    convo_df.to_parquet("conversations.parquet", index=False)
