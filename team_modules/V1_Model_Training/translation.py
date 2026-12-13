import torch
from lingua import Language, LanguageDetectorBuilder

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

class EnglishTranslationAdapter:
    def __init__(self, model_name="facebook/nllb-200-distilled-600M"):
        self.detector = LanguageDetectorBuilder.from_all_languages().build()
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def detect(self, text):
        detected = self.detector.detect_language_of(text)
        return detected.iso_code_639_1.name.lower() if detected else "unknown"

    def load(self):
        if self.model is None:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name, torch_dtype=dtype
            ).to(self.device).eval()

    def to_english(self, text):
        language = self.detect(text)
        if language == "en":
            return {"original": text, "english": text, "language": language}
        source_code = NLLB_CODES.get(language)
        if source_code is None:
            raise ValueError(f"No configured NLLB language code for detected language: {language}")
        self.load()
        self.tokenizer.src_lang = source_code
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        ).to(self.device)
        target_id = self.tokenizer.convert_tokens_to_ids("eng_Latn")
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, forced_bos_token_id=target_id,
                max_new_tokens=512, num_beams=4
            )
        translated = self.tokenizer.batch_decode(
            generated, skip_special_tokens=True
        )[0]
        return {"original": text, "english": translated, "language": language}
