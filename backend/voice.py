"""British English + international Edge TTS (online) and browser voice fallback."""
from __future__ import annotations
import asyncio

MESSAGES={
'en':{'REFUTED':'Oh, my dear. I found a contradiction in the evidence.','SUPPORTED':'Splendid. The checked claims appear supported by sources.','SUSPICIOUS':'Hmm, there may be something wrong with that claim.','PLAUSIBLE':'Plausible, but do inspect the sources.','MIXED_OR_UNVERIFIED':'The jury is still out; further checking is needed.'},
'fa':{'REFUTED':'عزیزم، یک تناقض در مدارک پیدا کردم.','SUPPORTED':'عالیه! ادعاهای بررسی‌شده با مدارک سازگارند.','SUSPICIOUS':'به نظرم یک جای این ادعا مشکوکه.','PLAUSIBLE':'این پاسخ محتمل است، اما منابع را هم بررسی کن.','MIXED_OR_UNVERIFIED':'هنوز نمی‌توانم نظر قطعی بدهم.'},
'es':{'REFUTED':'He encontrado una contradicción en las fuentes.','SUPPORTED':'Las fuentes respaldan las afirmaciones comprobadas.','SUSPICIOUS':'Esta afirmación parece sospechosa.','PLAUSIBLE':'Es plausible, pero comprueba las fuentes.','MIXED_OR_UNVERIFIED':'La evidencia aún es insuficiente.'},
'fr':{'REFUTED':'J’ai trouvé une contradiction dans les sources.','SUPPORTED':'Les sources confirment les affirmations examinées.','SUSPICIOUS':'Cette affirmation me semble suspecte.','PLAUSIBLE':'C’est plausible, mais vérifiez les sources.','MIXED_OR_UNVERIFIED':'Les preuves sont encore insuffisantes.'}}

def spoken_report(report,lang='en'):
    lang=lang if lang in MESSAGES else 'en'
    status={'HALLUCINATED':'REFUTED','GROUNDED':'SUPPORTED','REVIEW_REQUIRED':'MIXED_OR_UNVERIFIED'}.get(report.get('grounded_or_hallucinated'),report.get('decision',{}).get('status','MIXED_OR_UNVERIFIED'))
    n=len(report.get('claims',[]))
    prefix={'en':f'Lady Verity reporting. I examined {n} claims. ',
            'fa':f'گزارش لیدی وریتی. تعداد {n} ادعا را بررسی کردم. ',
            'es':f'Lady Verity informa. He examinado {n} afirmaciones. ',
            'fr':f'Lady Verity au rapport. J’ai examiné {n} affirmations. '}[lang]
    return prefix + MESSAGES[lang].get(status,MESSAGES[lang]['MIXED_OR_UNVERIFIED'])

def generate_mp3(text,lang='en'):
    """Return audio in memory only. Edge TTS is online; caller must opt in."""
    try:import edge_tts
    except ImportError:return None,'edge-tts missing'
    voice={'en':'en-GB-SoniaNeural','fa':'fa-IR-DilaraNeural','es':'es-ES-ElviraNeural','fr':'fr-FR-DeniseNeural'}.get(lang,'en-GB-SoniaNeural')
    try:
        async def run():
            audio=bytearray()
            async for chunk in edge_tts.Communicate(text=text[:1800],voice=voice,rate='-16%',pitch='-5Hz').stream():
                if chunk.get('type')=='audio':audio.extend(chunk['data'])
                if len(audio)>10_000_000:raise ValueError('audio too large')
            return bytes(audio)
        return asyncio.run(run()),None
    except Exception as exc:return None,type(exc).__name__
