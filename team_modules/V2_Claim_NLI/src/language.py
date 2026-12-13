from functools import lru_cache
from lingua import Language, LanguageDetectorBuilder

@lru_cache(maxsize=1)
def _detector():
    return LanguageDetectorBuilder.from_all_languages().build()

def detect_language(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return "unknown"
    try:
        lang = _detector().detect_language_of(text)
        return lang.iso_code_639_1.name.lower() if lang else "unknown"
    except Exception:
        return "unknown"

NLLB_CODES = {
    "en": "eng_Latn", "fa": "pes_Arab", "ar": "arb_Arab",
    "de": "deu_Latn", "fr": "fra_Latn", "es": "spa_Latn",
    "it": "ita_Latn", "pt": "por_Latn", "ru": "rus_Cyrl",
    "zh": "zho_Hans", "ja": "jpn_Jpan", "ko": "kor_Hang",
    "tr": "tur_Latn", "hi": "hin_Deva", "ur": "urd_Arab",
    "nl": "nld_Latn", "pl": "pol_Latn", "uk": "ukr_Cyrl",
    "sv": "swe_Latn", "fi": "fin_Latn", "el": "ell_Grek",
    "he": "heb_Hebr", "id": "ind_Latn", "vi": "vie_Latn",
    "th": "tha_Thai", "bn": "ben_Beng", "ta": "tam_Taml",
    "sw": "swh_Latn", "ro": "ron_Latn", "cs": "ces_Latn",
    "hu": "hun_Latn", "da": "dan_Latn", "no": "nob_Latn"
}

class EnglishTranslator:
    def __init__(self, model_name: str, device: str):
        self.model_name = model_name
        self.device = device
        self.tokenizer = None
        self.model = None

    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name, torch_dtype=dtype
        ).to(self.device)
        self.model.eval()

    def translate(self, text: str, source_language: str) -> str:
        if not text or source_language == "en":
            return text
        src_code = NLLB_CODES.get(source_language)
        if not src_code:
            raise ValueError(
                f"Language '{source_language}' detected but no NLLB mapping is configured. "
                "Do not silently treat this text as English."
            )
        self._load()
        import torch
        self.tokenizer.src_lang = src_code
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        ).to(self.device)
        target_id = self.tokenizer.convert_tokens_to_ids("eng_Latn")
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, forced_bos_token_id=target_id,
                max_new_tokens=512, num_beams=4
            )
        return self.tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()

    def unload(self):
        if self.model is not None:
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            import gc, torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
