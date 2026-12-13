import os, json, subprocess, threading, uuid, tempfile
from pathlib import Path
from functools import lru_cache
import numpy as np
import httpx, edge_tts
from vosk import Model, SpkModel, KaldiRecognizer, SetLogLevel
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

ROOT = Path(__file__).parent
MODEL_ROOT = Path(r"V:\models")
MODELS = {'fa':'vosk-model-small-fa-0.42','en':'vosk-model-small-en-us-0.15','de':'vosk-model-small-de-0.15'}
VOICES = {'fa':'fa-IR-DilaraNeural','en':'en-US-JennyNeural','de':'de-DE-KatjaNeural'}
OLLAMA = os.getenv('OLLAMA_URL','http://127.0.0.1:11434')
LLM = os.getenv('OLLAMA_MODEL','qwen2.5:3b')
THRESHOLD = float(os.getenv('SPEAKER_THRESHOLD','0.70'))
SetLogLevel(-1)
app = FastAPI(title='SHIVA AI')
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173','http://127.0.0.1:5173'],allow_methods=['*'],allow_headers=['*'])
profiles = {}  # session -> speaker -> normalized vector; RAM only
lock = threading.Lock()

@lru_cache(maxsize=3)

def speech_model(lang):
    if lang not in MODELS:
        raise HTTPException(400, "Unsupported language")

    p = MODEL_ROOT / MODELS[lang]

    if not p.is_dir():
        raise HTTPException(
            503,
            f"Missing Vosk model: {p}"
        )

    return Model(str(p))


@lru_cache(maxsize=1)
def speaker_model():
    p = ROOT/'models'/'vosk-model-spk-0.4'
    if not p.is_dir(): raise HTTPException(503,'Missing Vosk speaker model')
    return SpkModel(str(p))

def transcribe(data, lang, consent=False):
    try:
        p = subprocess.run(['ffmpeg','-nostdin','-v','error','-i','pipe:0','-t','60','-ac','1','-ar','16000','-f','s16le','pipe:1'],input=data,capture_output=True,timeout=30)
    except FileNotFoundError: raise HTTPException(503,'FFmpeg not installed or not on PATH')
    except subprocess.TimeoutExpired: raise HTTPException(400,'Audio conversion timed out')
    if p.returncode or not p.stdout: raise HTTPException(400,'Invalid or empty audio')
    rec = KaldiRecognizer(speech_model(lang),16000)
    if consent: rec.SetSpkModel(speaker_model())
    results=[]
    for i in range(0,len(p.stdout),8000):
        if rec.AcceptWaveform(p.stdout[i:i+8000]): results.append(json.loads(rec.Result()))
    results.append(json.loads(rec.FinalResult()))
    text=' '.join(r.get('text','') for r in results).strip()
    vectors=[(np.asarray(r['spk'],dtype=np.float32),r.get('spk_frames',0)) for r in results if r.get('spk') and r.get('spk_frames',0)>=50]
    vec=None
    if vectors:
        v=np.average([x[0] for x in vectors],axis=0,weights=[x[1] for x in vectors]); n=np.linalg.norm(v)
        if n>0: vec=v/n
    return text,vec

def identify(session,vec):
    if vec is None: return 'unknown',None
    with lock:
        group=profiles.setdefault(session,{})
        best=max(group,key=lambda k:float(group[k]@vec),default=None)
        score=float(group[best]@vec) if best else None
        if best and score>=THRESHOLD:
            avg=0.8*group[best]+0.2*vec; group[best]=avg/np.linalg.norm(avg)
            return best,round(score,3)
        label=f'Speaker {len(group)+1}'; group[label]=vec
        return label,None

class Stage(BaseModel):
    title:str
    description:str
    duration:str
class Reply(BaseModel):
    answer:str
    emotion:str
    roadmap:list[Stage]=Field(default_factory=list,max_length=12)
class Chat(BaseModel):
    text:str=Field(min_length=1,max_length=8000)
    lang:str='fa'
    roadmap:bool=False
    history:list[dict[str,str]]=Field(default_factory=list,max_length=12)
class Speech(BaseModel):
    text:str=Field(min_length=1,max_length=5000)
    lang:str='fa'

@app.get('/health')
def health(): return {'status':'ok','models':{k:(ROOT/'models'/v).is_dir() for k,v in MODELS.items()}}

@app.post('/transcribe')
def voice(file:UploadFile=File(...),lang:str=Form('fa'),session:str=Form(...),consent:bool=Form(False)):
    if lang not in MODELS: raise HTTPException(400,'Unsupported language')
    data=file.file.read(12*1024*1024+1)
    if len(data)>12*1024*1024: raise HTTPException(413,'Audio exceeds 12 MB')
    text,vec=transcribe(data,lang,consent)
    if not text: raise HTTPException(422,'No recognizable speech; try again')
    speaker,score=identify(session,vec) if consent else ('unknown',None)
    return {'text':text,'speaker':speaker,'similarity':score}

@app.delete('/session/{session}')
def clear(session:str):
    with lock: profiles.pop(session,None)
    return {'cleared':True}

@app.post('/chat',response_model=Reply)
async def chat(req:Chat):
    if req.lang not in MODELS: raise HTTPException(400,'Unsupported language')
    language={'fa':'Persian','en':'English','de':'German'}[req.lang]
    system=f'''You are Shiva (شیوا), a helpful assistant. Respond in {language}. Return JSON matching the schema. Emotion is only a tentative estimate from text, not a diagnosis: neutral, happy, sad, angry, anxious, or unknown. If asked for a roadmap or roadmap mode is active, give 3-8 ordered actionable stages with durations and descriptions. Otherwise roadmap is empty. Do not claim to know a person's true emotions. Answer concisely.'''
    history=[{'role':x['role'],'content':x['content'][:8000]} for x in req.history if x.get('role') in ('user','assistant') and 'content' in x]
    messages=[{'role':'system','content':system},*history,{'role':'user','content':('Create a roadmap for: ' if req.roadmap else '')+req.text}]
    try:
        async with httpx.AsyncClient(timeout=180) as client:
            r=await client.post(OLLAMA+'/api/chat',json={'model':LLM,'messages':messages,'stream':False,'format':Reply.model_json_schema(),'options':{'temperature':0.3}}); r.raise_for_status()
        return Reply.model_validate_json(r.json()['message']['content'])
    except (httpx.HTTPError,ValueError,KeyError) as e: raise HTTPException(502,'Ollama unavailable or invalid response. Check model and server.') from e

@app.post('/tts')
async def tts(req:Speech):
    if req.lang not in VOICES: raise HTTPException(400,'Unsupported language')
    try:
        audio=bytearray()
        async for part in edge_tts.Communicate(req.text,VOICES[req.lang]).stream():
            if part['type']=='audio': audio.extend(part['data'])
        if not audio: raise RuntimeError('Empty audio')
        return Response(bytes(audio),media_type='audio/mpeg')
    except Exception as e: raise HTTPException(502,'Online TTS unavailable') from e
