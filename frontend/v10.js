(()=>{'use strict';
const $=id=>document.getElementById(id);let loadedQuestion=null,loadedDemo=false,loadedSignature=null;let last=null,lastSample=null,busy=false,docCount=0,guideMode='simple',activeRun=null,stopRequested=false,runStarted=false;
const escape=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const txt=(node,s)=>node.textContent=String(s??'');
const validP=p=>typeof p==='number'&&Number.isFinite(p)&&p>=0&&p<=1;
const fmtP=p=>validP(p)?(p*100).toFixed(1)+'%':'Unavailable';
const ui={
 en:{workspace:'WORKSPACE',investigation:'Investigation',findings:'Findings',evidence:'Evidence room',guide:'Guide & Methodology',laboratory:'Research lab',interfaceLanguage:'Interface',caseBuilder:'Case builder',caseFields:'Challenge inputs',question:'Question',answer:'AI-generated answer',answerLanguage:'Answer language',searchLang:'Evidence search language',documents:'Retrieved documents',extraInputs:'Evidence & Agent Logs (advanced)'},
 fa:{workspace:'فضای کار',investigation:'بررسی ادعا',findings:'نتایج',evidence:'اتاق شواهد',guide:'راهنما و روش‌شناسی',laboratory:'آزمایشگاه پژوهش',interfaceLanguage:'زبان رابط',caseBuilder:'ساخت پرونده',caseFields:'ورودی‌های چالش',question:'سؤال',answer:'پاسخ تولیدشده توسط هوش مصنوعی',answerLanguage:'زبان پاسخ',searchLang:'زبان جست‌وجوی شواهد',documents:'اسناد بازیابی‌شده',extraInputs:'شواهد و لاگ عامل (پیشرفته)'},
 fr:{workspace:'ESPACE DE TRAVAIL',investigation:'Analyse',findings:'Résultats',evidence:'Sources',guide:'Guide et méthode',laboratory:'Laboratoire',interfaceLanguage:'Interface',caseBuilder:'Créer un dossier',caseFields:'Entrées du défi',question:'Question',answer:'Réponse IA',answerLanguage:'Langue de réponse',searchLang:'Langue de recherche',documents:'Documents récupérés',extraInputs:'Preuves et journaux des agents'},
 es:{workspace:'ESPACIO DE TRABAJO',investigation:'Investigación',findings:'Resultados',evidence:'Evidencias',guide:'Guía y metodología',laboratory:'Laboratorio',interfaceLanguage:'Interfaz',caseBuilder:'Crear caso',caseFields:'Entradas del reto',question:'Pregunta',answer:'Respuesta de IA',answerLanguage:'Idioma de respuesta',searchLang:'Idioma de búsqueda',documents:'Documentos recuperados',extraInputs:'Evidencia y registros del agente'}
};
const common={
 en:['Check the claim. Trace the evidence.','Check an AI answer against sources and locate suspicious claims.','Language options','Challenge documents','Advanced verification settings','Analyze case','Investigate more','Stop analysis','Execution details','Document demo','Web demo','Refresh models','Export JSON','Print report','Working…','Stopping…','Analysis stopped','Analysis complete','Analysis failed','Ready'],
 fa:['ادعا را بررسی کن؛ شواهد را دنبال کن.','پاسخ هوش مصنوعی را با منابع مقایسه کن و بخش‌های مشکوک را پیدا کن.','تنظیمات زبان','اسناد چالش','تنظیمات پیشرفته بررسی','تحلیل پرونده','بررسی عمیق‌تر','توقف تحلیل','جزئیات اجرا','مثال سنددار','مثال اینترنتی','به‌روزرسانی مدل‌ها','خروجی JSON','چاپ گزارش','در حال تحلیل…','در حال توقف…','تحلیل متوقف شد','تحلیل کامل شد','تحلیل ناموفق بود','آماده'],
 fr:['Vérifier les affirmations.','Comparer les réponses IA aux sources.','Langues','Documents du défi','Paramètres avancés','Analyser','Approfondir','Arrêter','Détails d’exécution','Exemple document','Exemple web','Actualiser les modèles','Exporter JSON','Imprimer','Analyse en cours…','Arrêt en cours…','Analyse arrêtée','Analyse terminée','Échec de l’analyse','Prêt'],
 es:['Verificar las afirmaciones.','Compara las respuestas de IA con las fuentes.','Idiomas','Documentos del reto','Ajustes avanzados','Analizar','Investigar más','Detener','Detalles de ejecución','Ejemplo con documento','Ejemplo web','Actualizar modelos','Exportar JSON','Imprimir','Analizando…','Deteniendo…','Análisis detenido','Análisis terminado','Error de análisis','Listo'],
 de:['Aussagen prüfen.','KI-Antworten mit Quellen vergleichen.','Sprachen','Aufgabendokumente','Erweiterte Einstellungen','Analysieren','Weiter untersuchen','Stoppen','Ausführungsdetails','Dokumentbeispiel','Webbeispiel','Modelle aktualisieren','JSON exportieren','Bericht drucken','Analyse läuft…','Wird gestoppt…','Analyse gestoppt','Analyse abgeschlossen','Analyse fehlgeschlagen','Bereit'],
 ko:['주장을 검증하세요.','AI 답변을 출처와 비교하세요.','언어 설정','참조 문서','고급 설정','분석','추가 조사','분석 중지','실행 세부 정보','문서 예시','웹 예시','모델 새로고침','JSON 내보내기','보고서 인쇄','분석 중…','중지 중…','분석 중지됨','분석 완료','분석 실패','준비'],
 ru:['Проверка утверждений.','Сравнение ответов ИИ с источниками.','Языки','Документы','Расширенные настройки','Анализ','Углубить проверку','Остановить','Ход выполнения','Пример документа','Веб-пример','Обновить модели','Экспорт JSON','Печать','Анализ…','Остановка…','Анализ остановлен','Анализ завершён','Ошибка анализа','Готово']};
const keys=['heroTitle','heroDesc','languageOptions','provideDocs','advanced','analyze','investigate','stop','trace','documentDemo','webDemo','refresh','exportJson','printReport','working','stopping','stopped','complete','failed','ready'];
const navKeys=['workspace','investigation','findings','evidence','guide','laboratory','interfaceLanguage','caseBuilder','caseFields','question','answer','answerLanguage','searchLang','documents','extraInputs'];
const extra={de:['ARBEITSBEREICH','Untersuchung','Ergebnisse','Quellen','Leitfaden','Forschung','Oberfläche','Fall erstellen','Eingaben','Frage','KI-Antwort','Antwortsprache','Suchsprache','Dokumente','Belege und Agentenprotokolle'],ko:['작업 공간','조사','결과','근거','사용 안내','연구실','인터페이스','사례 작성','입력','질문','AI 답변','답변 언어','검색 언어','참조 문서','근거 및 에이전트 로그'],ru:['РАБОЧАЯ ОБЛАСТЬ','Проверка','Результаты','Источники','Руководство','Лаборатория','Интерфейс','Новый случай','Данные','Вопрос','Ответ ИИ','Язык ответа','Язык поиска','Документы','Доказательства и журналы агентов']};
for(const [lang,values] of Object.entries(extra))ui[lang]=Object.fromEntries(navKeys.map((k,i)=>[k,values[i]]));
for(const [lang,values] of Object.entries(common))Object.assign(ui[lang],Object.fromEntries(keys.map((k,i)=>[k,values[i]])));
const settingsKeys=['deep','llm1','llm2','localModelLabel','challengerLabel','searchModeLabel','questionPlaceholder','answerPlaceholder','answerReview','claimEvidence','evidenceSources','noEvidence','evidenceVerdict','dlRisk','dlConfidence','mlRisk','mlConfidence','nliVerification'];
const settingsText={en:['Deep investigation','Primary reviewer','Second reviewer (optional)','Detected local model','Second model','Search mode','What was asked of the AI?','Paste the response exactly as generated…','Answer inspection','Claim-by-claim evidence','Evidence sources','No evidence has been analyzed yet.','EVIDENCE VERDICT','DL HALLUCINATION RISK','DL CONFIDENCE','ML HALLUCINATION RISK','ML CONFIDENCE','NLI VERIFICATION'],fa:['بررسی عمیق','داور اصلی','داور دوم (اختیاری)','مدل محلی شناسایی‌شده','مدل دوم','حالت جست‌وجو','از هوش مصنوعی چه پرسیده شد؟','پاسخ را بدون تغییر وارد کنید…','بررسی پاسخ','شواهد هر ادعا','منابع شواهد','هنوز شواهدی تحلیل نشده است.','حکم شواهد','ریسک هذیان شبکه عصبی','اطمینان شبکه عصبی','ریسک هذیان مدل کلاسیک','اطمینان مدل کلاسیک','بررسی NLI'],fr:['Investigation approfondie','Vérificateur principal','Second vérificateur (facultatif)','Modèle local détecté','Second modèle','Mode de recherche','Quelle question a été posée ?','Collez la réponse originale…','Inspection de la réponse','Preuves par affirmation','Sources','Aucune preuve analysée.','VERDICT DES PREUVES','RISQUE DL','CONFIANCE DL','RISQUE ML','CONFIANCE ML','VÉRIFICATION NLI'],es:['Investigación profunda','Verificador principal','Segundo verificador (opcional)','Modelo local detectado','Segundo modelo','Modo de búsqueda','¿Qué se preguntó a la IA?','Pegue la respuesta original…','Inspección de respuesta','Evidencia por afirmación','Fuentes','No se han analizado pruebas.','VEREDICTO','RIESGO DL','CONFIANZA DL','RIESGO ML','CONFIANZA ML','VERIFICACIÓN NLI'],de:['Vertiefte Prüfung','Erster Prüfer','Zweiter Prüfer (optional)','Erkanntes lokales Modell','Zweites Modell','Suchmodus','Was wurde die KI gefragt?','Originalantwort einfügen…','Antwortprüfung','Belege pro Aussage','Quellen','Noch keine Belege analysiert.','BELEGURTEIL','DL-RISIKO','DL-KONFIDENZ','ML-RISIKO','ML-KONFIDENZ','NLI-PRÜFUNG'],ko:['심층 조사','주 검증 모델','보조 검증 모델 (선택)','감지된 로컬 모델','두 번째 모델','검색 모드','AI에게 무엇을 질문했나요?','원본 답변을 붙여 넣으세요…','답변 검사','주장별 근거','근거 출처','분석된 근거가 없습니다.','근거 판정','DL 위험','DL 신뢰도','ML 위험','ML 신뢰도','NLI 검증'],ru:['Углублённая проверка','Основная модель','Вторая модель (необязательно)','Локальная модель','Вторая модель','Режим поиска','Что спросили у ИИ?','Вставьте исходный ответ…','Проверка ответа','Доказательства по утверждениям','Источники','Доказательства ещё не проверены.','ВЕРДИКТ','РИСК DL','УВЕРЕННОСТЬ DL','РИСК ML','УВЕРЕННОСТЬ ML','ПРОВЕРКА NLI']};
for(const [lang,values] of Object.entries(settingsText))Object.assign(ui[lang],Object.fromEntries(settingsKeys.map((k,i)=>[k,values[i]])));
const serviceKeys = ['checking','readyService','offlineService','wrongVersion','retryService','serverHint','updateHint'];
const serviceText = {
 en:['Connecting…','Local service ready','Cannot reach local service','Different service version','Retry connection','Start the launcher and open the address it shows.','Restart the launcher and open its new tab.'],
 fa:['در حال اتصال…','سرویس محلی متصل است','ارتباط با سرویس محلی قطع است','نسخهٔ سرویس متفاوت است','تلاش دوباره','لانچر را اجرا کن و آدرسی را که نشان می‌دهد باز کن.','لانچر را دوباره اجرا کن و برگهٔ جدیدش را باز کن.'],
 fr:['Connexion…','Service local prêt','Service local inaccessible','Version différente','Réessayer','Ouvrez l’adresse indiquée au démarrage.','Redémarrez le lanceur et ouvrez son nouvel onglet.'],
 es:['Conectando…','Servicio local listo','Servicio local inaccesible','Versión distinta','Reintentar','Abra la dirección que muestra el lanzador.','Reinicie el lanzador y abra la pestaña nueva.'],
 de:['Verbindung…','Lokaler Dienst bereit','Lokaler Dienst unerreichbar','Andere Dienstversion','Erneut versuchen','Öffnen Sie die Adresse des Startprogramms.','Starten Sie die Anwendung neu und öffnen Sie den neuen Tab.'],
 ko:['연결 중…','로컬 서비스 준비됨','로컬 서비스에 연결할 수 없음','서비스 버전 불일치','다시 연결','실행기에 표시된 주소를 여세요.','실행기를 다시 시작하고 새 탭을 여세요.'],
 ru:['Подключение…','Локальный сервис готов','Локальный сервис недоступен','Другая версия сервиса','Повторить','Откройте адрес из программы запуска.','Перезапустите приложение и откройте новую вкладку.']
};
for(const [lang, words] of Object.entries(serviceText)) {
 Object.assign(ui[lang], Object.fromEntries(serviceKeys.map((key,i)=>[key,words[i]])));
}
let servicePhase='checking', serviceVersion='', serviceError='';
function tr(key){return ui[$('uiLanguage').value]?.[key]||ui.en[key]||key;}
function applyLanguage(){let lang=$('uiLanguage').value;document.documentElement.lang=lang;document.documentElement.dir=lang==='fa'?'rtl':'ltr';document.querySelectorAll('[data-i18n]').forEach(e=>txt(e,tr(e.dataset.i18n)));$('question').placeholder=tr('questionPlaceholder');$('answer').placeholder=tr('answerPlaceholder');paintService();for(const nav of document.querySelectorAll('.nav')){const name=nav.querySelector('[data-i18n]').textContent;nav.setAttribute('aria-label',name);nav.title=name;}if(last)render(last);else txt($('evidenceContent'),tr('noEvidence'));try{localStorage.setItem('verity-ui-language',lang)}catch(e){};}
$('uiLanguage').addEventListener('change',applyLanguage);try{const saved=localStorage.getItem('verity-ui-language');if(ui[saved])$('uiLanguage').value=saved;}catch(e){}applyLanguage();
const navItems=[...document.querySelectorAll('.nav')].map(button=>({button,section:$(button.dataset.target)}));
function stickyOffset(){
 return matchMedia('(max-width:620px)').matches ? document.querySelector('.rail').getBoundingClientRect().height+12 : 16;
}
function syncSection(){
 const line=stickyOffset()+12;
 let active=navItems[0];
 for(const item of navItems){if(item.section.getBoundingClientRect().top<=line)active=item;}
 if(window.scrollY>0 && window.innerHeight+window.scrollY>=document.documentElement.scrollHeight-2)active=navItems[navItems.length-1];
 for(const {button} of navItems){
   const current=button===active.button;
   button.classList.toggle('active',current);
   if(current)button.setAttribute('aria-current','location');else button.removeAttribute('aria-current');
 }
}
let navFrame=0;
function scheduleNav(){if(!navFrame)navFrame=requestAnimationFrame(()=>{navFrame=0;syncSection();});}
function activate(target){
 const section=$(target);
 window.scrollTo({top:section.getBoundingClientRect().top+window.scrollY-stickyOffset(),
                  behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});
 scheduleNav();
}
for(const {button} of navItems)button.onclick=()=>activate(button.dataset.target);
window.addEventListener('scroll',scheduleNav,{passive:true});
window.addEventListener('resize',scheduleNav);
if('ResizeObserver' in window){const obs=new ResizeObserver(scheduleNav);for(const {section} of navItems)obs.observe(section);obs.observe(document.querySelector('.rail'));}
scheduleNav();
function mood(state,msg){let mascot=$('mascot');mascot.className='mascot '+state;txt($('mood'),'● '+state.charAt(0).toUpperCase()+state.slice(1));if(msg)txt($('mascotSpeech'),msg);try{window.verityChibi?.setAnimation(state);}catch(e){console.warn('Avatar animation unavailable',e);}}
function docRow(d={}){docCount++;let el=document.createElement('div');el.className='docrow';let id='D'+docCount;el.innerHTML=`<div class="inline"><input class="docid" aria-label="Document ID" placeholder="Document ID" value="${escape(d.id||id)}"><input class="doctitle" aria-label="Document title" placeholder="Document title" value="${escape(d.title||'')}"><button type="button" class="tiny remove" title="Remove document">×</button></div><textarea class="doctext" dir="auto" aria-label="Document text" placeholder="Paste retrieved document text here..."></textarea><div class="twocol"><label><span>Language</span><select class="doclang"><option value="auto">Auto</option><option value="en">English</option><option value="fa">فارسی</option><option value="fr">Français</option><option value="es">Español</option><option value="de">Deutsch</option><option value="ko">한국어</option><option value="ru">Русский</option></select></label><label><span>Source URL (optional)</span><input class="docurl" placeholder="https://…"></label></div>`;el.querySelector('.doctext').value=d.text||d.content||'';el.querySelector('.doclang').value=d.language||'auto';el.querySelector('.docurl').value=d.url||'';el.querySelector('.remove').onclick=()=>el.remove();$('documents').appendChild(el);}
$('addDocument').onclick=()=>docRow();docRow();
const sample={question:'Where is the Eiffel Tower located?',ai_answer:'The Eiffel Tower is located in New York City.',retrieved_documents:[{id:'D1',title:'Monument overview',language:'en',text:'The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It was completed in 1889.'}],agent_logs:[{step_id:'1',action:'retrieve',used_document_ids:['D1']}]};
$('fillSample').onclick=()=>loadCase(sample,true);if($('loadWebExample'))$('loadWebExample').onclick=()=>{loadCase({question:'Where is the Eiffel Tower located?',ai_answer:'The Eiffel Tower is located in New York City.',retrieved_documents:[],agent_logs:[],evidence:[]});$('searchMode').value='auto';$('webConsent').checked=true;notice('Web-only demo: no reference documents supplied. Results will require live internet evidence.');};let clearTrace=el('button','subtle','Clear evidence / agent logs');clearTrace.type='button';clearTrace.onclick=()=>{$('evidenceJson').value='[]';$('agentJson').value='[]';updateReferenceScope();notice('Evidence and agent logs cleared. Documents are unchanged.');};$('agentJson').insertAdjacentElement('afterend',clearTrace);
fetch('/api/v10/scenarios').then(r=>r.ok?r.json():null).then(d=>{if(!d)return;for(let sc of d.cases){let opt=document.createElement('option');opt.value=sc.id;opt.textContent=sc.id+' · '+sc.scenario_type;$('teamScenario').append(opt);}window.teamScenarios=d.cases;}).catch(()=>{});
$('runScenario').onclick=()=>{let sc=(window.teamScenarios||[]).find(x=>x.id===$('teamScenario').value);if(sc){loadCase(sc.sample);notice('Team test '+sc.id+' loaded. The expected label is not supplied to the model.');txt($('scenarioInfo'),'Loaded '+sc.id+' · Human expected label: '+sc.expected_response_label+' (research reference only).');activate('investigation');}};
function loadCase(v,demo=false){v=v.sample||v;txt($('question'),v.question||'');$('question').value=v.question||'';$('answer').value=v.ai_answer||v.answer||'';$('answerLanguage').value=(v.language||'auto');$('documents').innerHTML='';docCount=0;for(let d of (v.retrieved_documents||v.documents||[]))docRow(typeof d==='string'?{text:d}:d);if(!$('documents').children.length)docRow();$('evidenceJson').value=JSON.stringify(v.evidence||[],null,2);$('agentJson').value=JSON.stringify(v.agent_logs||[],null,2);if(v.search_mode)$('searchMode').value=v.search_mode;else $('searchMode').value='auto';loadedQuestion=$('question').value.trim();loadedDemo=demo;loadedSignature=referenceSignature();updateReferenceScope();}
$('importJson').addEventListener('change',async ev=>{let f=ev.target.files[0];if(!f)return;try{if(f.size>2e6)throw Error('JSON larger than 2 MB');loadCase(JSON.parse(await f.text()));notice('Case imported. No analysis has run yet.');}catch(e){notice('Invalid JSON: '+e.message);}ev.target.value='';});
function jsonField(id){let v=$(id).value.trim();if(!v)return [];let parsed=JSON.parse(v);if(!Array.isArray(parsed))throw Error(id+' must be a JSON array');return parsed;}
function referenceSignature(){return JSON.stringify([[...$('documents').querySelectorAll('input,textarea,select')].map(x=>x.value),$('evidenceJson').value,$('agentJson').value]);}
function referenceCount(){let docs=[...$('documents').querySelectorAll('.doctext')].filter(x=>x.value.trim()).length;let evidence=0,logs=0;try{evidence=jsonField('evidenceJson').length;logs=jsonField('agentJson').length;}catch(e){evidence=1;}return {docs,evidence,logs,any:!!(docs||evidence||logs)};}
function staleReferences(){return loadedQuestion!==null&&loadedQuestion!==$('question').value.trim()&&referenceCount().any;}
function updateReferenceScope(){const c=referenceCount(),stale=staleReferences(),online=$('webConsent').checked&&$('searchMode').value!=='supplied_only';txt($('referenceSummary'),c.docs||c.evidence?`${c.docs} supplied document(s) · ${c.evidence} evidence item(s) · ${c.logs} agent log(s)`:c.logs?`${c.logs} agent log(s) · No reference documents`:'No supplied references');txt($('referenceHint'),stale?'Question changed after loading references. Clear them or explicitly keep them. Unedited demo references are cleared automatically on Analyze.':c.docs||c.evidence?'Main verdict uses supplied references; web findings are separate.':online?'Main verdict uses web research; no supplied reference text.':'Online search is off. No external evidence will be retrieved.');$('referenceScope').classList.toggle('stale',stale);$('keepReferences').hidden=!stale;$('clearReferences').disabled=!c.any&&$('searchMode').value!=='supplied_only';}
function clearReferences(){ $('documents').replaceChildren();docCount=0;docRow();$('evidenceJson').value='[]';$('agentJson').value='[]';$('searchMode').value='auto';loadedQuestion=null;loadedDemo=false;loadedSignature=null;updateReferenceScope();notice('References cleared. Web search follows your online-search consent.');}
$('clearReferences').onclick=clearReferences;
$('keepReferences').onclick=()=>{loadedQuestion=$('question').value.trim();loadedDemo=false;loadedSignature=referenceSignature();updateReferenceScope();notice('References explicitly retained for this question.');};
for(const id of ['question','answer','documents','evidenceJson','agentJson','searchMode','webConsent']){for(const event of ['input','change'])$(id).addEventListener(event,updateReferenceScope);}
$('documents').addEventListener('click',()=>queueMicrotask(updateReferenceScope));
new MutationObserver(updateReferenceScope).observe($('documents'),{childList:true});
updateReferenceScope();
function prepareReferences(){if(!staleReferences())return;if(loadedDemo&&loadedSignature===referenceSignature()){clearReferences();notice('Previous demo references cleared for the new question.');return;}throw Error('Question changed after references were loaded. Clear all references or select Keep references for this question before analysis.');}
function buildCase(){let docs=[...$('documents').children].map(e=>({id:e.querySelector('.docid').value.trim(),title:e.querySelector('.doctitle').value.trim(),text:e.querySelector('.doctext').value.trim(),language:e.querySelector('.doclang').value,url:e.querySelector('.docurl').value.trim()||null})).filter(d=>d.text);let answer=$('answer').value.trim();if(!answer)throw Error('AI answer is required');let mode=$('searchLang').value;return {question:$('question').value.trim(),ai_answer:answer,retrieved_documents:docs,evidence:jsonField('evidenceJson'),agent_logs:jsonField('agentJson'),language:$('answerLanguage').value,search_mode:$('searchMode').value,search_languages:mode==='multi'?[...new Set([$('answerLanguage').value==='auto'?'en':$('answerLanguage').value,'en','fa','fr','es'])].slice(0,4):(mode==='auto'?[]:[mode])};}
function notice(s){txt($('inputNotice'),s);}
window.addEventListener('error',ev=>{if(/^ResizeObserver loop (?:completed with undelivered notifications|limit exceeded)/.test(ev.message||''))return;notice('Interface error: '+(ev.message||'Unknown error')+'. Reload with Ctrl+F5 if needed.');});
window.addEventListener('unhandledrejection',ev=>{notice('Interface request failed: '+String(ev.reason?.message||ev.reason||'Unknown error'));});
function el(tag,cls,text){let n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=String(text);return n;}
async function streamAnalysis(payload){
  $('liveEvents').replaceChildren();txt($('liveStage'),'Connecting to analysis engine…');
  const r=await fetch('/api/v10/analyze/stream',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  if(!r.ok)throw Error((await r.text()).slice(0,450));
  const reader=r.body.getReader(),decoder=new TextDecoder();let buffer='',result=null,events=[];
  function consume(line){if(!line.trim())return;let x=JSON.parse(line);
    if(x.type==='event'){events.push(x);txt($('liveStage'),x.stage.toUpperCase()+' · '+x.message);let row=el('div','live-row');row.append(el('time','',x.elapsed.toFixed(1)+'s'),el('span','live-stage',x.stage),el('span','',x.message));$('liveEvents').append(row);$('liveEvents').scrollTop=$('liveEvents').scrollHeight;}
    if(x.type==='started'){activeRun=x.run_id;runStarted=true;if(stopRequested)sendStop();}if(x.type==='heartbeat'){txt($('loadingText'),stopRequested?tr('stopping'):tr('working'));}if(x.type==='cancelled')throw Object.assign(Error(x.message),{cancelled:true});if(x.type==='error')throw Error(x.message);if(x.type==='result')result=x.report;
  }
  while(true){let {done,value}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});let lines=buffer.split('\n');buffer=lines.pop();for(let l of lines)consume(l);}
  buffer+=decoder.decode();if(buffer.trim())consume(buffer);if(!result)throw Error('Analysis stream ended without a result');result.execution_trace=events;return result;
}
async function sendStop(){if(!activeRun||!runStarted)return;try{const r=await fetch('/api/v10/cancel/'+encodeURIComponent(activeRun),{method:'POST'});if(!r.ok)throw Error('Stop request failed');const d=await r.json();if(d.status==='not_running'){stopRequested=false;}}catch(e){stopRequested=false;$('stopAnalysis').disabled=false;$('stopLive').disabled=false;notice(e.message);}}
$('stopLive').onclick=()=> $('stopAnalysis').click();
$('stopAnalysis').onclick=()=>{if(!busy)return;stopRequested=true;$('stopAnalysis').disabled=true;$('stopLive').disabled=true;txt($('runState'),tr('stopping'));txt($('loadingText'),tr('stopping'));sendStop();};
async function runAnalysis(investigate){if(busy)return;busy=true;$('analyze').disabled=true;$('investigate').disabled=true;let caseObj;try{prepareReferences();caseObj=buildCase();if(referenceCount().any){if(loadedDemo&&loadedSignature!==referenceSignature())loadedDemo=false;loadedQuestion=caseObj.question;loadedSignature=referenceSignature();updateReferenceScope();}}catch(e){notice(e.message);busy=false;$('analyze').disabled=false;$('investigate').disabled=false;return;}
activeRun=(globalThis.crypto?.randomUUID?.()||('run-'+Date.now()+'-'+Math.random().toString(36).slice(2)));stopRequested=false;runStarted=false;notice('');$('stopAnalysis').hidden=false;$('stopAnalysis').disabled=false;$('stopLive').hidden=false;$('stopLive').disabled=false;$('findingsCheck').hidden=true;$('findingsDone').hidden=true;txt($('runState'),tr('working'));$('loading').classList.remove('hide','finished','cancelled','failed');let online=$('webConsent').checked&&['auto','supplemental_web'].includes(caseObj.search_mode);txt($('loadingText'),online?'Searching web / Wikipedia, then evaluating retrieved evidence…':investigate?'Deep investigation of provided evidence…':'Analyzing supplied documents…');mood(online?'searching':'thinking',online?'Retrieving online evidence. Search activity will appear in the report.':'Checking documents and trained models…');$('loading').scrollIntoView({behavior:'smooth',block:'center'});
try{let payload={run_id:activeRun,sample:caseObj,provider:$('provider').value,local_model:$('localModel').value,online_model:$('onlineModel').value,mode:investigate?'investigate':'normal',checks:Number($('investigationDepth').value),web_opt_in:$('webConsent').checked,cloud_opt_in:$('cloudConsent').checked,challenger_provider:$('challengerProvider').value,challenger_model:$('challengerModel').value,challenger_online_model:$('challengerOnlineModel').value||null};const report=await streamAnalysis(payload);last=report;lastSample=caseObj;render(last);$('exportJson').disabled=false;$('exportHtml').disabled=false;$('investigate').disabled=false;
 mood(last.grounded_or_hallucinated==='HALLUCINATED'?'skeptical':'reading','Analysis complete. Please inspect the actual evidence and limitations.');$('findingsCheck').hidden=false;$('findingsDone').hidden=false;txt($('loadingText'),tr('complete'));txt($('runState'),'✓ '+tr('complete'));activate('results');if(last.engines?.llm_provider?.includes('openrouter'))refreshModels();
}catch(e){if(e.cancelled){mood('idle',tr('stopped'));notice(tr('stopped')+' · Previous findings, if any, are unchanged.');txt($('liveStage'),tr('stopped'));txt($('loadingText'),tr('stopped'));txt($('runState'),tr('stopped'));$('loading').classList.add('cancelled');}else{mood('skeptical',tr('failed'));notice(tr('failed')+': '+e.message);txt($('liveStage'),e.message);txt($('loadingText'),tr('failed'));txt($('runState'),tr('failed'));$('loading').classList.add('failed');}}finally{$('loading').classList.add('finished');$('analyze').disabled=false;$('investigate').disabled=false;$('stopAnalysis').hidden=true;$('stopAnalysis').disabled=true;$('stopLive').hidden=true;busy=false;activeRun=null;stopRequested=false;runStarted=false;}}
$('analyze').onclick=()=>runAnalysis(false);$('investigate').onclick=()=>runAnalysis(true);
function nstat(key,value,hint){let x=el('div','stat');x.innerHTML=`<div class="k">${escape(key)}</div><div class="v">${escape(value)}</div><div class="hint">${escape(hint||'')}</div>`;return x;}
function labelclass(label){return ['SUPPORTED','CONTRADICTED','INSUFFICIENT_EVIDENCE','REVIEW_REQUIRED','HALLUCINATED','GROUNDED'].includes(label)?label:'INSUFFICIENT_EVIDENCE';}
function coloredAnswer(data){let chars=Array.from(data.answer||''),s={length:chars.length,slice:(a,b)=>chars.slice(a,b).join('')},claims=(data.claims||[]).slice().sort((a,b)=>a.start-b.start);let out='',cursor=0;for(let c of claims){let a=Math.max(cursor,c.start),b=Math.min(s.length,c.end);if(a>=b)continue;out+=escape(s.slice(cursor,a));let span=c.suspicious_span;let predicted=c.trained_sentence_screening?.flag==='SUSPICIOUS';if(c.verdict==='CONTRADICTED'&&span&&span.start>=a&&span.end<=b&&s.slice(span.start,span.end)===span.text){out+=escape(s.slice(a,span.start))+`<del class="hilite CONTRADICTED" title="${escape('Provisional correction: '+span.replacement)}">${escape(span.text)}</del> <ins class="verified-fix" dir="auto">${escape(span.replacement)}</ins>`+escape(s.slice(span.end,b));}else if(c.verdict==='CONTRADICTED'){out+=`<span class="claim-unlocalized" title="Contradicted claim; exact error not localized">${escape(s.slice(a,b))}</span>`;}else{out+=`<mark class="hilite ${labelclass(c.verdict)} ${predicted?'predicted-suspicious':''}" title="${escape(c.id+': '+c.verdict)}">${escape(s.slice(a,b))}</mark>`;}cursor=b;}return out+escape(s.slice(cursor));}
function meter(key,prob,hint,tone){let x=nstat(key,fmtP(prob),hint);x.classList.add('tone-'+tone);if(validP(prob)){let bar=el('div','metric-track'),fill=el('div','metric-fill');fill.style.width=Math.max(0,Math.min(100,prob*100))+'%';bar.append(fill);x.append(bar);}return x;}
function render(d){
 const container=$('resultsContent');container.className='';container.replaceChildren();
 const hp=d.hallucination_risk||{},verdict=d.grounded_or_hallucinated,claims=d.claims||[];
 const resolved=claims.filter(c=>c.verdict==='SUPPORTED'||c.verdict==='CONTRADICTED').length;
 const summary=el('div','summarygrid summarygrid-main');
 const fa=document.documentElement.lang==='fa';
 const label=(en,faText)=>fa?faText:en;
 const total=d.factual_support?.total_count??claims.length;
 const hero=nstat(tr('evidenceVerdict'),verdict,label('Claims resolved','ادعاهای تعیین‌تکلیف‌شده')+' · '+resolved+' / '+total+(verdict==='GROUNDED'&&d.completeness?.status!=='explicit_requirement_covered'?label(' · Answer completeness unassessed',' · کامل‌بودن پاسخ ارزیابی نشده'):''));
 hero.classList.add('hero-verdict','tone-'+(verdict==='HALLUCINATED'?'red':verdict==='GROUNDED'?'green':'amber'));
 const external=d.assessment_scope==='web_retrieved';
 const dl=d.deep_learning||{}, agg=dl.aggregate||{}, nn=dl.response||{}, fusion=dl.semantic_fusion||{}, consensus=dl.consensus||{};
 const headline=d.screening_summary;
 const scored=m=>m.available&&validP(m.probability)&&validP(m.confidence);
 const neural=headline?.family==='DL'&&dl[headline.source]?dl[headline.source]:scored(fusion)?fusion:scored(consensus)&&consensus.validation_selected?consensus:scored(agg)&&agg.validation_selected?agg:scored(nn)?nn:null;
 const unavailableReason=nn.reason||agg.reason||hp.reason||'No validated probability for this input.';
 const risk=neural?meter(tr('dlRisk'),neural.probability,neural===fusion?'Trained full-judge fusion · matching research domain':external?'TruthNet · web outside training domain':(neural.model||'TruthNet benchmark screening'),neural.prediction==='HALLUCINATED'?'red':'blue'):meter(tr('mlRisk'),hp.probability,hp.available?(external?'Classical screening fallback · web outside training domain':'Classical screening fallback · not final evidence risk'):unavailableReason,hp.trained_prediction==='HALLUCINATED'?'red':'blue');
 const conf=neural?meter(tr('dlConfidence'),neural.confidence,(neural.prediction||'Unavailable')+' · neural prediction, not evidence confidence','blue'):meter(tr('mlConfidence'),d.confidence?.screening_confidence,hp.available?(hp.trained_prediction||'Unavailable')+' · screening only':(hp.reason||unavailableReason),'blue');
 summary.append(hero);
 const accepted=claims.filter(c=>c.nli_selected).map(c=>({...c.nli_selected,claim_id:c.id})), ns=d.nli_summary||{}, e=d.engines||{};
 const allPairs=claims.flatMap(c=>c.nli||[]), eligible=allPairs.filter(p=>p.relation_eligible!==false);
 const supplied=d.assessment_scope==='supplied_documents';
 const estimate=headline||{};
 const available=(supplied || external) && estimate.available && validP(estimate.probability) && validP(estimate.confidence);
 const empty=label('Unestimated','برآورد نشده');
 const estimateNote=available && external?label('Model screening · uncalibrated on web evidence','غربالگری مدل · کالیبره‌نشده برای شواهد وب'):available?label('English RAGTruth · response screening','غربالگری پاسخ · دادهٔ انگلیسی RAGTruth'):label('Outside the assessed scope','خارج از دامنهٔ ارزیابی');
 summary.append(nstat(label('Hallucination risk','احتمال هذیان'),available?fmtP(estimate.probability):empty,estimateNote));
 summary.append(nstat(label('Model confidence','اطمینان مدل'),available?fmtP(estimate.confidence):empty,available?estimate.prediction+' · '+(estimate.model||estimate.family):estimateNote));
 if(total===1 && accepted.length===1){
   const pair=accepted[0], score=pair.scores?.[pair.label];
   if(validP(score))summary.append(nstat(label('Claim–evidence NLI','امتیاز NLI ادعا و شاهد'),fmtP(score),pair.label+' · '+pair.claim_id+' / '+pair.document_id));
 }
 container.append(summary);
 const scoresPanel=el('details','panel resultpanel screening');scoresPanel.id='modelScoreDetails';
 scoresPanel.append(el('summary','',label('Model confidence, risk and NLI details','جزئیات اطمینان مدل، ریسک و بررسی NLI')));
 scoresPanel.append(nstat(label('FactScore · supported claims','FactScore · ادعاهای دارای پشتوانه'),fmtP(d.factual_support?.ratio_of_all_claims),label('Supported / all candidate claims','ادعاهای پشتیبانی‌شده از کل ادعاها')));
 scoresPanel.append(nstat(label('Evidence coverage','پوشش بررسی شواهد'),total?fmtP(resolved/total):empty,resolved+' / '+total));
 if(accepted.length===1){const n=accepted[0];scoresPanel.append(nstat(tr('nliVerification'),n.claim_id+' · '+n.label,'1 accepted pair · '+n.document_id+' · see scores below'));}
 else if(accepted.length>1){scoresPanel.append(nstat(tr('nliVerification'),accepted.length+' accepted claims',allPairs.length+' scored pairs · see below'));}
 else if(allPairs.length){scoresPanel.append(nstat(tr('nliVerification'),eligible.length?'Scored · inconclusive':'Scored · evidence rejected',allPairs.length+' scored pairs · '+(allPairs.length-eligible.length)+' rejected · raw probabilities below'));}
 else{scoresPanel.append(nstat(tr('nliVerification'),ns.state==='inference_error'||e.nli_inference_errors?.length?'Inference error':e.nli_ready?'Loaded · no scored pair':'Unavailable',ns.inference_errors?.[0]||e.nli_inference_errors?.[0]||(!e.nli_ready?(e.nli_error||'Run CHECK_NLI_WINDOWS.bat'):'No usable claim/evidence pair')));}
 scoresPanel.append(el('p','claimmeta','These are benchmark predictions, not the evidence verdict or its confidence. The previous network missed all contradicted team cases.'));
 scoresPanel.append(nstat(label('Evidence verdict confidence','اطمینان به حکم شواهد'),fmtP(d.confidence?.calibrated_confidence),label('No validated overall estimate for this configuration','اطمینان کلی برای این پیکربندی اعتبارسنجی نشده است')));
 const v11=d.response_screen_v11||{};
 if(v11.available)scoresPanel.append(nstat(label('V11 research model risk','ریسک مدل پژوهشی نسخهٔ ۱۱'),fmtP(v11.probability),v11.model+' · '+v11.prediction));
 const researchGrid=el('div','summarygrid');researchGrid.append(risk,conf);scoresPanel.append(researchGrid);
 for(const [name,m] of [['TruthNet response',nn],['TruthNet aggregation',agg],['Classical classifier',dl.classical_base||hp],['Classical ensemble',dl.classical_ensemble||{}],['Full-judge fusion',fusion],['Two-seed consensus',consensus]]){
   scoresPanel.append(el('p','claimmeta',name+': '+(m.available&&validP(m.probability)?fmtP(m.probability)+' risk · '+(m.prediction||m.trained_prediction||'')+(validP(m.confidence)?' · '+fmtP(m.confidence)+' model confidence':''):(m.reason||'No score reported'))));
 }
 if(dl.uncertainty_status&&!dl.uncertainty_status.available)scoresPanel.append(el('p','claimmeta','Monte Carlo dropout: '+(dl.uncertainty_status.reason||'Unavailable')));
 function appendNliScores(items,scope){if(!items.some(c=>c.nli?.length || c.nli_errors?.length))return;const pairs=el('details','claim-detail');pairs.append(el('summary','',scope+' · NLI ('+items.reduce((n,c)=>n+(c.nli||[]).length,0)+')'));scoresPanel.append(pairs);for(const c of items){for(const p of c.nli||[]){const chosen=c.nli_selected?.passage_id===p.passage_id&&c.nli_selected?.quote===p.quote;const status=chosen?'ACCEPTED':p.relation_eligible===false?'REJECTED — '+(p.citation_rejection||'unrelated evidence'):'NOT DECISIVE';const line=el('div','claimcard');line.append(el('strong','',c.id+' · '+p.document_id+' · '+status),el('p','claimmeta','Entailment '+fmtP(p.scores?.SUPPORTED)+' · Contradiction '+fmtP(p.scores?.CONTRADICTED)+' · Neutral '+fmtP(p.scores?.INSUFFICIENT_EVIDENCE)),el('p','claimmeta',p.quote||''));pairs.append(line);}for(const err of c.nli_errors||[])pairs.append(el('p','claimmeta',c.id+' · NLI inference error: '+err));}}
 appendNliScores(claims,'Main assessment');appendNliScores(d.external_claims||[],'Independent web assessment');
 if(!allPairs.length)scoresPanel.append(el('p','claimmeta','NLI: '+(ns.load_error||ns.inference_errors?.[0]||'No scored pair in the main assessment.')));

 container.append(scoresPanel);

 const scopeLabel=d.assessment_scope==='supplied_documents'?'SUPPLIED DOCUMENTS · main verdict':d.assessment_scope==='web_retrieved'?'WEB RESEARCH · main verdict':'NO EVIDENCE · main verdict';
 const scopeBox=el('div','reference-scope result-scope');scopeBox.append(el('strong','',scopeLabel),el('small','',d.assessment_scope==='supplied_documents'?'The main verdict is based only on the supplied documents. Independent web findings are shown separately below.':'Only the evidence in this analysis can justify the verdict.'),el('small','','Question: '+(d.question||'—')));
 const ss=d.search_summary||{};
 const researchLine=el('div','search-status');
 const researchText=ss.status==='results' ? `Search completed · ${ss.excerpts} passages / ${ss.unique_sources} sources${ss.provider_errors?' · '+ss.provider_errors+' source error(s)':''}` :
   ss.status==='disabled' ? 'Online research off · '+(ss.skip_reason||'not authorized') :
   ss.status==='error' ? 'Search failed · open diagnostics for provider errors' :
   ss.status==='empty' ? 'Search completed · no usable results' :
   `Search trace · ${(d.search_trace||[]).length} events`;
 researchLine.append(el('strong','',researchText));
 researchLine.classList.add(ss.status==='results'?'ok':ss.status==='error'?'issue':'neutral');
 if(ss.status==='results'){
   const view=el('button','tiny','See sources');view.type='button';
   view.onclick=()=>{activate('evidence');};researchLine.append(view);
 }

 if(d.judge_disagreement||dl.neural_judge_disagreement||(neural&&['GROUNDED','HALLUCINATED'].includes(verdict)&&neural.prediction!==verdict)){const w=el('div','disagreement','⚠ Judge disagreement: neural/classical screening and evidence verification may disagree. Screening probabilities are not confidence in the evidence verdict.');scoresPanel.append(w);}
 const block=el('div','panel resultpanel');block.innerHTML='<h3 class="answer-inspection-title">'+escape(tr('answerReview'))+'</h3><div class="highlighttext" dir="auto">'+coloredAnswer(d)+'</div>';
 const first=claims.find(c=>c.verdict==='CONTRADICTED'&&c.evidence?.quote)||claims.find(c=>c.evidence?.quote);
 if(first)block.append(el('strong','',label('Evidence for verdict','شاهد حکم')+' · '+first.evidence.document_id),el('p','',first.evidence.quote));
 if(!first)block.append(el('p','',label('No accepted citation','شاهد پذیرفته‌شده در دسترس نیست')+' · '+(claims[0]?.decision_basis||ss.status||'')));
 for(const claim of claims){
   if(claim.verdict!=='CONTRADICTED'||claim.suspicious_span||!claim.evidence?.quote)continue;
   const vote=(claim.llm_votes||[]).find(v=>v.verified_quote&&v.label===claim.verdict&&v.document_id===claim.evidence.document_id&&v.quote===claim.evidence.quote&&v.reference_answer&&v.quote.includes(v.reference_answer));
   if(vote){const line=el('p','',claim.id+' · '+label('Quoted reference answer','پاسخ نقل‌شده از شاهد')+' · ');line.append(el('strong','verified-fix',vote.reference_answer));block.append(line);}
 }
 if(d.completeness?.status==='coverage_unresolved')block.append(el('strong','',label('Review answer completeness','کامل‌بودن پاسخ نیاز به بررسی دارد')),el('p','',d.completeness.document_id+' · '+d.completeness.quote));
 if(available && ['HALLUCINATED','GROUNDED'].includes(verdict) && estimate.prediction!==verdict)block.append(el('p','disagreement',label('Screening prediction differs from the evidence verdict.','پیش‌بینی غربالگر و حکم شواهد متفاوت‌اند.')));
 container.append(block);
 const panel=el('details','panel resultpanel');panel.append(el('summary','',tr('claimEvidence')+' ('+claims.length+')'));
 for(const c of claims){
   const card=el('article','claimcard');card.innerHTML=`<div class="claimhead"><strong>${escape(c.id)}</strong><span class="tag ${labelclass(c.verdict)}">${escape(c.verdict)}</span></div>`;
   if(c.suspicious_span){
      const correct=el('div','correction');correct.append(el('del','',c.suspicious_span.text),el('span','',' → '),el('strong','',c.suspicious_span.replacement));card.append(correct);
   }else card.append(el('p','claimtext',c.text));
   if(c.contextualized)card.append(el('p','claimmeta','Contextual hypothesis: '+c.hypothesis));
   if(c.explanation)card.append(el('p','claim-explanation',c.explanation));
   if(!c.suspicious_span&&c.verdict!=='SUPPORTED'&&c.truthnet?.suspicious_tokens?.length){const t=el('p','claimmeta');t.append(el('strong','','Neural candidates · review: '));for(const v of c.truthnet.suspicious_tokens.slice(0,12)){t.append(el('span','neural-candidate',v.text+' '));}card.append(t);}
   if(c.evidence?.quote){
      const box=el('div','evidence-quote citation-'+labelclass(c.verdict));const src=(d.documents||[]).find(x=>x.id===c.evidence.document_id);box.append(el('strong','','Source evidence · '+(src?.title||c.evidence.document_id||'Untitled')+' · '+(d.assessment_scope==='supplied_documents'?'supplied':'web')),el('p','',`“${c.evidence.quote}”`));
      if(c.evidence.passage_id)box.append(el('small','claimmeta','Passage '+c.evidence.passage_id+' · characters '+c.evidence.source_start+'–'+c.evidence.source_end+' · '+(c.evidence.origin||'source text')));
      const url=src?.url||c.evidence.url;
      if(url&&/^https?:\/\//.test(url)){const link=el('a','','Read source');link.href=url;link.target='_blank';link.rel='noopener noreferrer';box.append(link);}card.append(box);
   }
   const detail=el('details','claim-detail');detail.append(el('summary','','Technical model details'));
   detail.append(el('p','claimmeta','Verification method: '+(c.decision_basis||'unknown')));
   if(c.structured_check?.reason && !c.structured_relation)detail.append(el('p','claimmeta','Structured check: '+c.structured_check.reason));
   if(c.structured_relation)detail.append(el('p','claimmeta','Structured relation · '+JSON.stringify(c.structured_relation)));
   if(c.context_claim_screen?.available){const scr=c.context_claim_screen;detail.append(el('p','claimmeta',(scr.model||'Context model')+': '+scr.prediction+' · '+Object.entries(scr.probabilities||{}).map(([k,v])=>k+' '+fmtP(v)).join(' / ')));}
   if(c.truthnet&&!c.truthnet.available)detail.append(el('p','claimmeta','TruthNet claim head: '+(c.truthnet.reason||'Unavailable')));
   if(c.truthnet?.available){const n=c.truthnet;detail.append(el('p','claimmeta','TruthNet claim head: '+Object.entries(n.probabilities||{}).map(([k,v])=>k+' '+fmtP(v)).join(' / ')));if(n.suspicious_tokens?.length)detail.append(el('p','claimmeta','Neural token candidates (not proven errors): '+n.suspicious_tokens.map(t=>t.text+' '+fmtP(t.probability)).join(' · ')));if(c.neural_judge_disagreement)detail.append(el('p','off','TruthNet and evidence verdict disagree.'));}
   if(c.alignment_neural?.available)detail.append(el('p','claimmeta','Alignment neural screener (English) · '+Object.entries(c.alignment_neural.probabilities).map(([k,v])=>k+' '+fmtP(v)).join(' / ')));
   if(c.window_neural?.available)detail.append(el('p','claimmeta','Windowed neural research candidate: '+Object.entries(c.window_neural.probabilities||{}).map(([k,v])=>k+' '+fmtP(v)).join(' / ')));
   if(c.trained_sentence_screening?.available)detail.append(el('p','claimmeta','Sentence model: '+fmtP(c.trained_sentence_screening.probability)));
   for(const v of c.llm_votes||[])detail.append(el('p','claimmeta','LLM: '+v.label+' · '+(v.reason||'')));
   for(const err of c.nli_errors||[])detail.append(el('p','claimmeta','NLI inference error: '+err));
   for(const n of c.nli||[])detail.append(el('p','claimmeta','NLI '+n.document_id+' · '+Object.entries(n.scores).map(([k,v])=>k+' '+fmtP(v)).join(' / ')+(n.relation_eligible===false?' · REJECTED: '+(n.citation_rejection||'unrelated evidence'):'')));
   card.append(detail);panel.append(card);
 }
 container.append(panel);
 if(d.assessment_scope==='supplied_documents'&&d.external_claims?.length){const externalPanel=el('details','panel resultpanel');externalPanel.append(el('summary','','Independent web findings'),el('p','claimmeta','Web findings do not replace the supplied-document verdict.'));for(const c of d.external_claims){const node=el('div','claimcard');node.append(el('strong','',c.id+' · '+c.verdict),el('p','',c.text));if(c.evidence?.quote){node.append(el('p','',c.evidence.quote));const src=(d.supplemental_web||[]).find(s=>s.id===c.evidence.document_id);if(src){node.append(el('p','claimmeta',src.title||src.id));if(src.url&&/^https?:\/\//.test(src.url)){const link=el('a','','Read web source');link.href=src.url;link.target='_blank';link.rel='noopener noreferrer';node.append(link);}}}externalPanel.append(node);}container.append(externalPanel);}
 const audit=el('details','panel resultpanel screening');audit.append(el('summary','',label('Methods, search trace & limitations','روش بررسی، مسیر جست‌وجو و محدودیت‌ها')),scopeBox,researchLine);
 for(const err of d.engines?.llm_provider_errors||[])audit.append(el('p','claimmeta','Reviewer error: '+err));
 audit.append(el('p','claimmeta','Assessment scope: '+(d.assessment_scope||'unknown')+' · Reviewer: '+(d.engines?.llm_provider||'unavailable')));
 audit.append(el('p','claimmeta','Claims: '+(d.counts?.SUPPORTED||0)+' supported · '+(d.counts?.CONTRADICTED||0)+' contradicted · '+(d.counts?.INSUFFICIENT_EVIDENCE||0)+' unresolved. These counts are not model probabilities.'));
 if(d.evidence_risk?.note)audit.append(el('p','claimmeta',d.evidence_risk.note));
 if(hp.scope)audit.append(el('p','claimmeta',hp.scope));
 audit.append(el('p','claimmeta','Classical ML risk: '+fmtP(hp.probability)+' · confidence '+fmtP(d.confidence?.screening_confidence)+' · '+(hp.trained_prediction||'Unavailable')));
 if(nn.available)audit.append(el('p','claimmeta','TruthNet response: '+fmtP(nn.probability)+' · '+nn.prediction));
 if(agg.available)audit.append(el('p','claimmeta','TruthNet aggregation: '+fmtP(agg.probability)+' · '+agg.prediction));
 if(consensus.available)audit.append(el('p','claimmeta','Two-seed consensus: '+fmtP(consensus.probability)+' · '+consensus.prediction+' · '+(consensus.validation_selected?'validation-selected':'research only — not used for headline or verdict')));
 if(dl.uncertainty)audit.append(el('p','claimmeta','Monte Carlo dropout: probability standard deviation '+fmtP(dl.uncertainty.std_probability)+' (not error probability)'));
 if(fusion.reason)audit.append(el('p','claimmeta','Full-judge fusion: '+fusion.reason));
 const fact=d.factual_support||{};audit.append(el('p','claimmeta','FActScore-style support: '+fmtP(fact.ratio_of_all_claims)+' · '+(fact.assessed_count||0)+' / '+(fact.total_count||0)+' checked; descriptive only.'));
 audit.append(el('p','claimmeta','Neural RAG ranker: shadow-only; retained original retrieval order.'));
 for(const t of d.error_type_screening?.types||[])audit.append(el('p','claimmeta',t.type+' · '+fmtP(t.benchmark_probability)+' · threshold '+fmtP(t.threshold)));
 for(const ev of d.search_trace||[])audit.append(el('p','claimmeta',`${ev.engine||'Budget'} · ${ev.language||''} · ${ev.status} · ${ev.result_count??''} · ${ev.query||ev.detail||''}`));
 for(const w of d.warnings||[])audit.append(el('p','claimmeta',w));container.append(audit);
 renderEvidence(d);
}
function renderEvidence(d){
 const box=$('evidenceContent');box.className='';box.replaceChildren();
 // Explainable, evidence-linked tree. Pure view of actual engine output, never a second verdict.
 const graph=el('details','panel resultpanel evidence-tree');graph.append(el('summary','','▸ Explainability tree · claims → evidence'));
 const list=el('div','evidence-nodes');
 for(const c of (d.claims||[])){
   const node=el('div','evidence-node');
   const label=el('div','node-title');label.append(el('span','tag '+labelclass(c.verdict),c.verdict),el('span','',c.id+' · '+c.text));node.append(label);
   if(c.evidence?.quote){const e=el('blockquote','node-evidence',String(c.evidence.quote).slice(0,1100));node.append(e);
     const source=(d.documents||[]).find(x=>x.id===c.evidence.document_id);
     if(source?.url&&/^https?:\/\//.test(source.url)){const a=el('a','node-link',source.title||source.url);a.href=source.url;a.target='_blank';a.rel='noopener noreferrer';node.append(a);}
   }else node.append(el('p','tagline','No directly accepted quote for this claim.'));
   list.append(node);
 }
 graph.append(list);box.append(graph);
 const docs=el('div','panel');docs.append(el('h3','',d.assessment_scope==='web_retrieved'?'Evidence sources':'Challenge documents'));
 const used=new Set((d.claims||[]).map(c=>c.evidence?.document_id).filter(Boolean));
 const others=el('details','claim-detail');others.append(el('summary','','Other retrieved passages'));
 function sourceCard(doc){const item=el('div','sourceitem');item.append(el('h4','',doc.title||doc.id||'Untitled source'),el('p','',String(doc.text||doc.excerpt||'').slice(0,1200)));if(doc.url&&/^https?:\/\//.test(doc.url)){const a=el('a','','Open source ↗');a.href=doc.url;a.target='_blank';a.rel='noopener noreferrer';item.append(a);}return item;}
 for(const doc of d.documents||[]){if(used.has(doc.id))docs.append(sourceCard(doc));else others.append(sourceCard(doc));}
 if(!(d.documents||[]).length)docs.append(el('p','tagline','No evidence found.'));
 else if(!used.size)docs.append(el('p','tagline','No passage was accepted as direct evidence.'));
 if(others.children.length>1)docs.append(others);box.append(docs);
 if(d.agent_trace?.length){const trace=el('details','panel resultpanel');trace.append(el('summary','','Agent trace · '+d.agent_trace.length+' steps'));for(const log of d.agent_trace){const p=el('div','sourceitem');p.append(el('strong','',`Step ${log.step} · ${log.action||'Unknown action'}`),el('p','',log.screening_note));if(log.cited_step_nli)p.append(el('p','',log.referenced_documents.join(', ')+' · NLI: '+log.cited_step_nli.label));if(log.missing_document_ids?.length)p.append(el('p','off','Unknown document references: '+log.missing_document_ids.join(', ')));trace.append(p);}box.append(trace);}
 if(d.supplemental_web?.length&&d.assessment_scope!=='web_retrieved'){const web=el('details','panel resultpanel');web.append(el('summary','','Separate web research'));for(const src of d.supplemental_web)web.append(sourceCard(src));for(const c of d.external_claims||[])web.append(el('p','claimmeta',c.id+' · '+c.verdict));box.append(web);}
}
const simpleGuide=`<h3>Start here — five steps</h3><div class="tutorial-steps"><p><b>1. Enter the question and exact answer.</b> Do not correct the answer before testing.</p><p><b>2. Choose evidence scope.</b> Add supplied documents for challenge grounding, or enable web search for external checking. Clear old references before changing cases.</p><p><b>3. Choose reviewers.</b> Auto uses available local models. Cloud review requires separate consent. Check NLI health in the model panel.</p><p><b>4. Analyze and inspect each claim.</b> Green means supported by the accepted excerpt, red means a contradiction was identified, and amber means unresolved. Stop cancels remaining work.</p><p><b>5. Inspect evidence, then export JSON.</b> Research scores are separate from the verdict; the final calibrated probability may be unavailable. Investigate expands search, not truth guarantees.</p></div><h3>What do the colors mean?</h3><div class="colors"><div class="colorbox"><span class="tag SUPPORTED">SUPPORTED · Green</span><p>The available evidence supports the claim, but does not guarantee absolute truth.</p></div><div class="colorbox"><span class="tag CONTRADICTED">CONTRADICTED · Red</span><p>A source comparison suggests a conflict. Only a validated exact error candidate is highlighted; dotted underlining means localization is not available. Inspect evidence and scope.</p></div><div class="colorbox"><span class="tag INSUFFICIENT_EVIDENCE">INSUFFICIENT EVIDENCE · Amber</span><p>The model could not establish either support or contradiction. This is NOT the same as false.</p></div></div><h4>What is Investigate More?</h4><p>It expands evidence search and asks up to the selected number of neutral probing questions when an LLM is available. These are not independent judges. It may reduce confidence, reveal disagreement, or still abstain. It does not guarantee better accuracy or perform model retraining.</p><h4>Where does evidence come from?</h4><p><strong>First:</strong> the documents included in the challenge sample. <strong>Second:</strong> neutral-question web research and independent reference lookup whenever the user allows online search in Auto mode; when challenge documents exist, external sources are evaluated separately. <strong>Never:</strong> a model's internal knowledge is accepted as a document quote.</p><h4>What are the result metrics?</h4><p><strong>ML hallucination risk:</strong> an English supervised response-screening probability, fitted on benchmark data, NOT a universal probability of falsehood. <strong>Factual Support:</strong> a descriptive fraction of resolved claims with supporting evidence. Evidence coverage is the fraction of all claims resolved. Unresolved fraction is descriptive uncertainty. <strong>Confidence:</strong> benchmark-trained model screening confidence, not confidence in the final evidence verdict.</p><h4>Multilingual mode</h4><p>Choose input and search languages. The system preserves original text. An optional locally installed multilingual embedding model plus NLI is needed for reliable cross-language document matching. If unavailable, the app says so and refrains from inventing multilingual risk scores.</p>`;
const techGuide=`<h3>Reproducible model & verification pipeline</h3><p><strong>Schema:</strong> Question, Retrieved Documents, AI Answer, Evidence, Agent Logs, language metadata. The same supplied documents control the groundedness interpretation.</p><h4>TruthNet neural network</h4><p>Three trainable dense layers (192/96/48), shared response/claim heads, trainable token embeddings and token head; PyTorch AdamW, early stopping and held-out calibration. The neural aggregator learns from raw out-of-training-group predictions. Neural risk and token candidates are distinct from source-verified evidence. RAG ranker runs in shadow mode because held-out recall declined. Full-judge fusion requires independent labeled traces and matching NLI/LLM configuration. See notebooks for training and real metrics.</p><h4>Training — response-level</h4><p>RAGTruth (bundled 15,090 rows; 14,942 good-quality used) → context-hash grouped Train / Validation / Test → HashingVectorizer word 1–2 grams → supervised SGD logistic classifier → logistic probability calibrator fitted on validation → threshold selected on validation → frozen test split evaluation. Model stored in portable NumPy weights. <strong>Not</strong> trained at startup.</p><h4>Retrieval & claim verification</h4><p>Verbatim sentence spans preserve character offsets, negation, numbers and names. Each claim queries chunked supplied documents through BM25; if a locally installed multilingual encoder exists, dense retrieval joins BM25 through reciprocal rank fusion. Optional NLI and question-first extractive QA may produce provisional claim-level classifications. The reviewer extracts an answer without seeing the disputed value, rechecks the exact quote, and compares the claim. Exact-quote matching is necessary but not sufficient; a second prompt checks the relation and may reject the original citation. Both prompts can use the same LLM and are not independent. Lexical overlap alone never produces a claim verdict.</p><h4>Auditing Agent Logs</h4><p>Trace steps and used document references are inspected for missing links. This is a structural check, not a trained semantic agent-failure detector. Do not claim semantic verification of all agent decisions.</p><h4>Investigate More</h4><p>Expanded retrieval and up to five neutral probing questions; repeated answers from the same LLM are correlated, not independent voters.</p><h4>Calibration & limitations</h4><p>Test F1 is measured in the held-out context-grouped RAGTruth corpus. Subtask performance is heterogeneous, and English training does not justify a calibrated probability for Persian, French, German or Spanish. No fabricated global risk, confidence or accuracy guarantees. See models/v10_ragtruth_validation.json for actual figures.</p><h4>Deployment</h4><p>The portable model, source code, sample tests, archived team modules and Windows launcher ship together. The source distribution includes Windows and Linux launchers. A rigged Blender avatar and the optional large language and multilingual models have separate setup steps.</p>`;
function guide(){ $('guideContent').innerHTML=guideMode==='simple'?simpleGuide:techGuide;}
guide();$('simpleGuide').onclick=()=>{guideMode='simple';$('simpleGuide').classList.add('active');$('technicalGuide').classList.remove('active');guide();};$('technicalGuide').onclick=()=>{guideMode='technical';$('technicalGuide').classList.add('active');$('simpleGuide').classList.remove('active');guide();};
function download(filename,contents,type){let blob=new Blob([contents],{type:type||'application/octet-stream'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);}
$('exportJson').onclick=()=>{if(last)download('TruthGuardian_V12_case_report.json',JSON.stringify({input:lastSample,report:last},null,2),'application/json');};
$('exportHtml').onclick=()=>{if(!last)return;let claims=last.claims.map(c=>`<tr><td>${escape(c.id)}</td><td>${escape(c.text)}</td><td>${escape(c.verdict)}</td><td>${escape(c.decision_basis)}</td><td>${escape(c.evidence?.document_id||'—')}<br>${escape(c.evidence?.quote||'No accepted evidence')}</td></tr>`).join('');let report=`<!DOCTYPE html><html><meta charset="utf-8"><title>Truth Guardian Report</title><style>body{font:14px system-ui;max-width:900px;margin:50px auto;color:#23243b}table{border-collapse:collapse;width:100%}th,td{padding:9px;border:1px solid #bbb;text-align:left;vertical-align:top}small{color:#666}</style><h1>Truth Guardian V12 · Audit report</h1><p>Assessment: <b>${escape(last.grounded_or_hallucinated)}</b></p><p>Scope: ${escape(last.assessment_scope)}</p><p>Question: ${escape(last.question)}</p><p>Answer: ${escape(last.answer)}</p><p>Final calibrated risk: ${escape(fmtP(last.evidence_risk?.probability))} · not estimated without validated fusion.</p><p>Experimental V11 response risk: ${escape(fmtP(last.response_screen_v11?.probability))}</p><p>Screening model: ${escape(last.screening_summary?.model||'Unavailable')} · risk ${escape(fmtP(last.screening_summary?.probability))} · model confidence ${escape(fmtP(last.screening_summary?.confidence))} (not evidence confidence)</p><p>${escape(last.screening_summary?.reason||last.screening_summary?.scope||'')}</p><p>NLI: ${escape(last.nli_summary?.state||'Unavailable')} · ${escape(last.nli_summary?.scored_pairs??0)} scored pairs · ${escape(last.nli_summary?.accepted_pairs??0)} accepted.</p><h2>Claims</h2><table><tr><th>ID</th><th>Claim</th><th>Verdict</th><th>Basis</th><th>Cited evidence</th></tr>${claims}</table><h2>Limitations</h2><p>${escape((last.warnings||[]).join(' • '))}</p><small>Research-grade assessment, not a guarantee of accuracy.</small></html>`;download('TruthGuardian_V12_print_report.html',report,'text/html');};
let cloudKeyState='unchecked';
function showCloudStatus(state){cloudKeyState=state;const node=$('cloudStatus');node.classList.toggle('on',state==='verified');const messages={verified:'✓ API key verified · connected (model quota may vary)',rejected:'API key rejected · check your key',rate_limited:'Rate limited · try again later',unreachable:'Connection could not be verified',missing:'No API key configured',unchecked:'API key configured · connection not verified',checking:'Verifying connection…'};txt(node,messages[state]||messages.unchecked);}
async function verifyCloud(){showCloudStatus('checking');$('verifyCloud').disabled=true;try{const r=await fetch('/api/v10/openrouter/verify',{method:'POST'});if(!r.ok)throw Error();const d=await r.json();showCloudStatus(d.key_status);}catch(e){showCloudStatus('unreachable');}finally{$('verifyCloud').disabled=false;}}
$('verifyCloud').onclick=verifyCloud;
$('applyKey').onclick=async()=>{let key=$('apiKey').value;try{let r=await fetch('/api/provider',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({api_key:key,online_model:$('onlineModel').value})});if(!r.ok)throw Error('Key rejected');$('apiKey').value='';await verifyCloud();await refreshModels();}catch(e){notice('Provider error: '+e.message);}};
function say(text){if(!('speechSynthesis'in window)){notice('Browser speech synthesis is unavailable.');return;}speechSynthesis.cancel();let utter=new SpeechSynthesisUtterance(text.slice(0,500));utter.lang=({fa:'fa-IR',fr:'fr-FR',es:'es-ES',de:'de-DE',ko:'ko-KR',ru:'ru-RU',en:'en-US'})[last?.language_detected||$('uiLanguage').value]||'en-US';const voices=speechSynthesis.getVoices().filter(v=>v.localService===true);const local=voices.find(v=>v.lang.toLowerCase()===utter.lang.toLowerCase())||voices.find(v=>v.lang.split('-')[0]===utter.lang.split('-')[0]);if(!local){notice('No matching offline voice installed. No text sent to online speech services.');return;}utter.voice=local;utter.rate=.98;mood('speaking','Reading the current assessment…');utter.onend=()=>mood('reading','Ready for the next claim.');speechSynthesis.speak(utter);}
$('sayStatus').onclick=()=>say(last?`Truth Guardian assessment: ${last.grounded_or_hallucinated}. The model screening probability is ${fmtP(last.screening_summary?.probability)}. Review the evidence and limitations.`:'Welcome. I am ready to check your documents.');$('stopSpeech').onclick=()=>{window.speechSynthesis?.cancel();mood('idle','Voice stopped.');};
function paintService(){
 const pill=$('serviceState').parentElement;
 pill.dataset.state=servicePhase;
 const key={ready:'readyService',offline:'offlineService',mismatch:'wrongVersion',checking:'checking'}[servicePhase];
 txt($('serviceState'),tr(key)+(servicePhase==='ready'?' · '+serviceVersion:''));
 const hint=servicePhase==='offline'?tr('serverHint'):servicePhase==='mismatch'?tr('updateHint'):'';
 pill.title=[hint,serviceError].filter(Boolean).join(' ');
 $('retryService').hidden=!hint;
 txt($('serviceHelp'),hint);
}
async function readJson(path, timeout){
 const controller=new AbortController();
 const timer=setTimeout(()=>controller.abort(),timeout);
 try{
  const response=await fetch(path,{cache:'no-store',signal:controller.signal});
  if(!response.ok)throw Error('HTTP '+response.status);
  return await response.json();
 }finally{clearTimeout(timer);}
}
function renderModels(s){
 const panel=$('engineHealth');
 const rows=[
  ['TruthNet response',s.truthnet_ready],['TruthNet aggregation',s.truthnet_aggregate_ready],
  ['Sentence alignment MLP',s.alignment_neural_ready],['Trained response judge',s.trained_response_risk_ready],
  ['Trained sentence screener',s.trained_sentence_screen_ready],['Context / claim model',s.trained_context_claim_ready],
  ['Learned response ensemble',s.trained_response_ensemble_ready],['Trained error types',s.trained_error_types_ready],
  ['Multilingual NLI',s.multilingual_nli_ready],['Cross-language embeddings',s.multilingual_embedding_ready],
  ['Built-in Qwen',s.qwen_installed]];
 const details=el('details');details.append(el('summary','','Model load diagnostics'));
 for(const [name,value] of Object.entries(s.truthnet_runtime_health||{}))
   details.append(el('p','claimmeta',name+' · '+(value?.available?'local inference passed':value?.reason||'unavailable')));
 for(const [name,value] of [['NLI',s.multilingual_nli_note],['Embedding',s.multilingual_embedding_note],
     ['NLI path',s.nli_path],['Embedding path',s.embedding_path],['Project',s.runtime_root],['Python',s.runtime_python],
     ...Object.entries(s.diagnostic_errors||{})])
   if(value)details.append(el('p','claimmeta',name+' · '+value));
 panel.replaceChildren(...rows.map(([name,ok])=>el('p',ok?'on':'off',name+' · '+(ok?'ready':'unavailable'))),details);
}
function retryButton(task){
 const button=el('button','tiny',tr('retryService'));button.type='button';
 button.onclick=()=>{button.disabled=true;task();};return button;
}
let modelsPending=false,labPending=false;
async function modelDiagnostics(refresh=false){
 if(modelsPending)return;
 modelsPending=true;const panel=$('engineHealth');
 try{const data=await readJson('/api/v10/status'+(refresh?'?refresh=true':''),180000);renderModels(data);}
 catch(error){panel.replaceChildren(el('p','off','Model diagnostics unavailable · '+error.message));}
 finally{const button=retryButton(()=>modelDiagnostics(true));txt(button,'Refresh AI health');panel.append(button);modelsPending=false;}
}
async function labMetrics(){
 if(labPending)return;
 labPending=true;const panel=$('metrics');
 try{
  const {reports}=await readJson('/api/lab',15000);
  if(!reports||typeof reports!=='object')throw Error('Invalid report format');
  const metrics=[['V11 response Macro-F1 (English test)',reports.v11_response?.mlp?.macro_f1],['V11 external response Macro-F1',reports.v11_external?.['V11 MLP']?.macro_f1],['TruthNet response F1',reports.truthnet?.test?.response?.f1],['TruthNet claim Macro-F1',reports.truthnet?.test?.claim?.macro_f1],
   ['TruthNet token F1',reports.truthnet?.test?.token?.f1],['Neural aggregation F1',reports.truthnet_aggregate?.test?.aggregate?.f1],
   ['Retrained response F1',reports.truthnet_refine?.test?.response?.f1],['Retrained claim Macro-F1',reports.truthnet_refine?.test?.claim?.macro_f1],
   ['Two-seed candidate F1',reports.truthnet_consensus?.test?.aggregate?.f1],['V10.18 window claim Macro-F1',reports.alignment?.test?.v1018?.macro_f1],
   ['V10.20 alignment claim Macro-F1',reports.alignment?.test?.v1019?.macro_f1]];
  const grid=el('div','labmetrics');
  for(const [name,value] of metrics){const tile=el('div');tile.append(el('b','',typeof value==='number'?value.toFixed(3):'—'),document.createTextNode(name));grid.append(tile);}
  panel.replaceChildren(grid);
 }catch(error){panel.replaceChildren(el('p','off','Lab metrics unavailable · '+error.message),retryButton(labMetrics));}
 finally{labPending=false;}
}
let pingPending=false,pingTimer,failures=0;
async function health(){
 if(pingPending)return;
 clearTimeout(pingTimer);pingPending=true;const previous=servicePhase;
 try{
  const data=await readJson('/api/health',5000);
  serviceVersion=typeof data.version==='string'?data.version:'';
  servicePhase=data.service==='truth-guardian' && data.status==='ready' &&
               serviceVersion===document.documentElement.dataset.serviceVersion?'ready':'mismatch';
  serviceError=servicePhase==='mismatch'?serviceVersion:'';failures=0;
 }catch(error){servicePhase='offline';serviceError=error.message;failures++;}
 finally{pingPending=false;paintService();}
 if(servicePhase==='ready' && previous!=='ready'){modelDiagnostics();labMetrics();}
 const delay=servicePhase==='ready'?20000:Math.min(15000,1500*2**Math.min(failures,3));
 if(!document.hidden)pingTimer=setTimeout(health,delay);
}
$('retryService').onclick=health;
window.addEventListener('online',health);
document.addEventListener('visibilitychange',()=>{if(document.hidden)clearTimeout(pingTimer);else health();});
let registry=null;
let cloudVisible=false,cloudLoading=false;
async function loadFreeModels(refresh=false){if(cloudLoading)return;cloudLoading=true;txt($('freeModelStatus'),'Loading current free model catalog…');try{const r=await fetch('/api/v10/free-models'+(refresh===true?'?refresh=true':''));if(!r.ok)throw Error();const d=await r.json();for(const id of ['onlineModel','challengerOnlineModel']){const field=$(id),prev=field.value;field.replaceChildren(new Option('Auto · free models only','openrouter/free'));for(const x of d.models||[])field.add(new Option(x.label+' · '+x.id+(x.context_length?' ('+Math.round(x.context_length/1024)+'k)':''),x.id));if(prev&&!([...field.options].some(o=>o.value===prev))&&prev.endsWith(':free'))field.add(new Option(prev+' · not in current catalog',prev));if([...field.options].some(o=>o.value===prev))field.value=prev;}txt($('freeModelStatus'),d.status==='ready'?`${d.models.length} currently advertised free text models · limits may vary`:'Catalog unavailable · Auto free remains selectable. Refresh to retry.');}catch(e){txt($('freeModelStatus'),'Catalog request failed · refresh to retry.');}finally{cloudLoading=false;}}
$('refreshFreeModels').onclick=()=>loadFreeModels(true);
function syncCloud(){const p=$('provider').value,c=$('challengerProvider').value;const visible=p==='openrouter'||c==='openrouter';$('primaryLocalField').hidden=['off','openrouter'].includes(p);$('secondaryLocalField').hidden=['none','openrouter'].includes(c);$('cloudSettings').hidden=!visible;$('primaryCloud').hidden=p!=='openrouter';$('secondaryCloud').hidden=c!=='openrouter';if(visible&&!cloudVisible)loadFreeModels();cloudVisible=visible;if(cloudKeyState==='checking')return;if(registry?.key_status==='verified')showCloudStatus('verified');else if(registry?.online_ready&&visible&&['unchecked','missing'].includes(cloudKeyState))verifyCloud();else if(!registry?.online_ready&&['unchecked','missing'].includes(cloudKeyState))showCloudStatus('missing');}
function drawChoices(selectId,listId,choices,enabled,autoLabel){const select=$(selectId),prev=select.value;select.replaceChildren(new Option(autoLabel,'auto'));for(const x of choices)select.add(new Option(x.label,x.id));if([...select.options].some(o=>o.value===prev))select.value=prev;select.disabled=!enabled;const box=$(listId);box.replaceChildren();box.hidden=!enabled;if(!enabled)return;for(const opt of select.options){const label=el('label','model-choice'),radio=el('input');radio.type='radio';radio.name=selectId+'Choice';radio.value=opt.value;radio.checked=select.value===opt.value;radio.onchange=()=>{select.value=radio.value;select.dispatchEvent(new Event('change'));};label.append(radio,el('span','',opt.textContent));box.append(label);}if(!choices.length)box.append(el('small','','No matching installed model.')) ;if(choices.length>5){const filter=el('input','model-filter');filter.type='search';filter.placeholder='Filter models…';filter.setAttribute('aria-label','Filter models');filter.oninput=()=>{const q=filter.value.toLowerCase();for(const row of box.querySelectorAll('.model-choice'))row.hidden=!row.textContent.toLowerCase().includes(q)&&!row.querySelector('input').checked;};box.prepend(filter);}}
function updateChoices(){const data=registry||{local_models:[]},p=$('provider').value,c=$('challengerProvider').value;const filter=mode=>(data.local_models||[]).filter(x=>!['builtin','ollama'].includes(mode)||x.provider===mode);const primary=filter(p);drawChoices('localModel','localChoices',primary,!['off','openrouter'].includes(p),'Auto detect');const selected=$('localModel').value;const excluded=selected==='auto'&&p!=='openrouter'&&p!=='off'?primary[0]?.id:selected;drawChoices('challengerModel','challengerChoices',filter(c).filter(x=>x.id!==excluded),!['none','openrouter'].includes(c),'Auto detect distinct model');syncCloud();}
async function refreshModels(){try{const r=await fetch('/api/v10/models');if(!r.ok)throw Error('registry failed');registry=await r.json();if(registry.key_status==='verified')showCloudStatus('verified');updateChoices();txt($('quickModelStatus'),registry.local_models.length?'Local AI available · '+registry.local_models.length+' model(s)':registry.online_ready?'Cloud reviewer configured':'No local reviewer detected · open Advanced');txt($('modelNotice'),registry.local_models.length?'Choose one installed model or Auto.':registry.ollama_state==='unreachable'?'Ollama not reachable. Start Ollama and refresh.':'No installed model detected.');}catch(e){txt($('modelNotice'),'Model registry unavailable. Refresh to retry.');txt($('quickModelStatus'),'Model registry unavailable');syncCloud();}}
$('refreshModels').onclick=refreshModels;$('provider').onchange=updateChoices;$('challengerProvider').onchange=updateChoices;$('localModel').onchange=updateChoices;syncCloud();refreshModels();health();
fetch('/api/v10/avatar/status').then(r=>r.json()).then(s=>txt($('avatarPipelineStatus'),s.external_ready?'Blender avatar detected · '+(s.renderer_ready?'3D viewer ready':'viewer files missing'):'Procedural chibi active · Export GLB and run INSTALL_AVATAR_VIEWER_WINDOWS.bat to enable Blender avatar.')).catch(()=>{});
})();
