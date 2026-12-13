import re
from typing import Dict, Any, Optional

def detect_language(text: str) -> str:
    if not text or not text.strip():
        return "unknown"
    try:
        from langdetect import detect
        return detect(text[:5000])
    except Exception:
        if re.search(r"[\u0600-\u06FF]", text):
            return "fa"
        if re.search(r"[\u4e00-\u9fff]", text):
            return "zh"
        if re.search(r"[\u3040-\u30ff]", text):
            return "ja"
        if re.search(r"[\u0400-\u04FF]", text):
            return "ru"
        return "en"

class TranslationService:
    """
    English-first translation adapter.
    Original text is always retained. Failed translation is explicitly marked;
    untranslated text is never silently treated as English.
    """
    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def to_english(self, text: str, source_language: Optional[str] = None) -> Dict[str, Any]:
        original = text or ""
        language = source_language or detect_language(original)
        if language in ("en", "unknown") or not self.enabled:
            return {
                "original_text": original,
                "english_text": original if language in ("en", "unknown") else None,
                "original_language": language,
                "translation_status": "not_needed" if language in ("en", "unknown") else "disabled"
            }
        try:
            from deep_translator import GoogleTranslator
            translated = GoogleTranslator(source="auto", target="en").translate(original)
            if not translated:
                raise ValueError("Translator returned empty text.")
            return {
                "original_text": original,
                "english_text": translated,
                "original_language": language,
                "translation_status": "translated"
            }
        except Exception as exc:
            return {
                "original_text": original,
                "english_text": None,
                "original_language": language,
                "translation_status": "failed",
                "translation_error": str(exc)[:300]
            }
