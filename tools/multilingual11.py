"""Fresh authored end-to-end diagnostics. These translations are related examples."""
import csv,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from backend.v10.engine import analyze,get_nli
from backend.challenge10 import ChallengeInput,RetrievedDocument
rows=[
 ('en','The library closes on Sundays.','The library closes on Sundays.','The library opens on Sundays.','The library has three elevators.'),
 ('fa','کتابخانه روز یکشنبه بسته است.','کتابخانه روز یکشنبه بسته است.','کتابخانه روز یکشنبه باز است.','کتابخانه سه آسانسور دارد.'),
 ('fa-en','The library closes on Sundays.','کتابخانه روز یکشنبه بسته است.','کتابخانه روز یکشنبه باز است.','کتابخانه سه آسانسور دارد.'),
 ('de','Die Bibliothek ist sonntags geschlossen.','Die Bibliothek ist sonntags geschlossen.','Die Bibliothek ist sonntags geöffnet.','Die Bibliothek hat drei Aufzüge.'),
 ('fr','La bibliothèque ferme le dimanche.','La bibliothèque ferme le dimanche.','La bibliothèque ouvre le dimanche.','La bibliothèque possède trois ascenseurs.'),
 ('es','La biblioteca cierra los domingos.','La biblioteca cierra los domingos.','La biblioteca abre los domingos.','La biblioteca tiene tres ascensores.'),
 ('ko','도서관은 일요일에 문을 닫는다.','도서관은 일요일에 문을 닫는다.','도서관은 일요일에 문을 연다.','도서관에는 엘리베이터가 세 대 있다.'),
 ('ru','Библиотека закрыта по воскресеньям.','Библиотека закрыта по воскресеньям.','Библиотека открыта по воскресеньям.','В библиотеке три лифта.')]
assert get_nli()[0]
with (root/'reports/V11/language.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['pair','source','answer','expected','actual','seconds'])
 for lang,doc,*answers in rows:
  for a,expected in zip(answers,['GROUNDED','HALLUCINATED','REVIEW_REQUIRED']):
   start=time.perf_counter();r=analyze(ChallengeInput(language=lang.split('-')[0],ai_answer=a,retrieved_documents=[RetrievedDocument(id='D1',text=doc,language=lang.split('-')[-1])]),provider='off');w.writerow([lang,doc,a,expected,r['grounded_or_hallucinated'],time.perf_counter()-start])
