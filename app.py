from __future__ import annotations
import hashlib, io, json, math, mimetypes, os, random, shutil, time, zipfile
from pathlib import Path, PurePosixPath
from typing import Any
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

BASE=Path(__file__).resolve().parent
DATA=BASE/'data'; EXTRACT=DATA/'dataset'; MODELS=BASE/'models'; STATIC=BASE/'static'
MAIN_MODEL=MODELS/'helicopter_model_classifier.keras'
REGION_MODEL=MODELS/'helicopter_region_classifier.keras'
IMAGE_EXTS={'.jpg','.jpeg','.png','.bmp','.webp'}
MAX_ZIP=700*1024*1024; MAX_UNPACKED=2*1024*1024*1024; MAX_ENTRIES=50000
app=FastAPI(title='AIRWATCH',version='1.0.0')
app.mount('/static',StaticFiles(directory=STATIC),name='static')
images:dict[str,dict[str,Any]]={}; labels:list[str]=[]; region_labels:list[str]=[]
tracks:dict[str,dict[str,Any]]={}; results:dict[str,dict[str,Any]]={}
model=None; region_model=None; model_error=None; region_error=None
latencies:list[float]=[]; uncertain=0

def safe_extract(data:bytes):
    if len(data)>MAX_ZIP: raise HTTPException(413,'ZIP exceeds 700 MB.')
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            items=z.infolist()
            if len(items)>MAX_ENTRIES or sum(i.file_size for i in items)>MAX_UNPACKED: raise HTTPException(413,'ZIP extraction limits exceeded.')
            for i in items:
                p=PurePosixPath(i.filename.replace('\\','/'))
                if p.is_absolute() or '..' in p.parts: raise HTTPException(400,'Unsafe path in ZIP.')
                mode=(i.external_attr>>16)&0o170000
                if mode==0o120000: raise HTTPException(400,'ZIP symlinks are not accepted.')
            if EXTRACT.exists(): shutil.rmtree(EXTRACT)
            EXTRACT.mkdir(parents=True,exist_ok=True); z.extractall(EXTRACT)
    except zipfile.BadZipFile as e: raise HTTPException(400,'Invalid ZIP archive.') from e

def find_root(name:str):
    if not EXTRACT.exists(): return None
    for base,dirs,_ in os.walk(EXTRACT):
        dirs[:]=[d for d in dirs if d not in {'__MACOSX','.ipynb_checkpoints'}]
        if Path(base).name.lower()==name: return Path(base)
    if name=='model':
        # Support ZIPs whose top-level folders are directly the image classes.
        for base,dirs,_ in os.walk(EXTRACT):
            dirs[:]=[d for d in dirs if d not in {'__MACOSX','.ipynb_checkpoints','region'}]
            candidate=Path(base); found=[]
            for d in dirs:
                if any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in (candidate/d).rglob('*')): found.append(d)
            if len(found)>=2: return candidate
    return None

def scan_classes(folder):
    names=[]; rows=[]
    if not folder: return names,rows
    for child in sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith('.')):
        found=sorted(p for p in child.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if found:
            names.append(child.name)
            rows.extend((child.name,p) for p in found)
    return names,rows

def rebuild_index():
    global images,labels,region_labels
    images={}; labels=[]; region_labels=[]; tracks.clear(); results.clear()
    labels,rows=scan_classes(find_root('model'))
    region_labels,_=scan_classes(find_root('region'))
    for name,path in rows:
        rel=path.relative_to(EXTRACT).as_posix(); sid='img_'+hashlib.sha1(rel.encode()).hexdigest()[:14]
        images[sid]={'path':path,'label':name,'relative':rel}

def get_tf():
    try: import tensorflow as tf; return tf
    except Exception as e: raise RuntimeError('TensorFlow is unavailable. Install requirements.txt and restart AIRWATCH.') from e

def _remove_null_quantization_config(node):
    """Remove only the no-op quantization_config:null field from saved Keras config."""
    changed = False
    if isinstance(node, dict):
        if node.get("quantization_config", "__missing__") is None:
            node.pop("quantization_config", None)
            changed = True
        for value in node.values():
            changed = _remove_null_quantization_config(value) or changed
    elif isinstance(node, list):
        for value in node:
            changed = _remove_null_quantization_config(value) or changed
    return changed

def load_keras(path):
    if not path.exists():
        return None
    tf = get_tf()

    # First attempt the untouched file.
    try:
        return tf.keras.models.load_model(path, compile=False)
    except Exception as original_error:
        pass

    # The supplied file was saved with Keras 3.13.2 and contains
    # Dense.quantization_config = null, which Keras 3.11.3 rejects.
    # Rewrite only that no-op config entry; leave metadata and weights unchanged.
    import tempfile
    temp_path = None
    try:
        with zipfile.ZipFile(path, "r") as source_zip:
            names = source_zip.namelist()
            if "config.json" not in names or "model.weights.h5" not in names:
                raise RuntimeError("Unsupported .keras archive: expected config.json and model.weights.h5.")
            raw_config = json.loads(source_zip.read("config.json").decode("utf-8"))
            changed = _remove_null_quantization_config(raw_config)
            if not changed:
                raise RuntimeError(
                    "No null quantization_config entry was found to sanitize. "
                    "The original model load failure may require matching the save-time Keras version."
                )
            fixed_config = json.dumps(raw_config, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            fd, temp_name = tempfile.mkstemp(suffix=".keras", prefix="airwatch_compat_")
            os.close(fd)
            temp_path = Path(temp_name)
            with zipfile.ZipFile(temp_path, "w", zipfile.ZIP_DEFLATED) as fixed_zip:
                for member in source_zip.infolist():
                    payload = fixed_config if member.filename == "config.json" else source_zip.read(member.filename)
                    fixed_zip.writestr(member.filename, payload)

        return tf.keras.models.load_model(temp_path, compile=False)
    except Exception as compatibility_error:
        tf_version = getattr(tf, "__version__", "unknown")
        try:
            import keras
            keras_version = getattr(keras, "__version__", "unknown")
        except Exception:
            keras_version = "unknown"
        raise RuntimeError(
            f"Standard Keras load failed: {original_error}. "
            f"Config-sanitized retry failed: {compatibility_error}. "
            f"Runtime versions: TensorFlow={tf_version}, Keras={keras_version}."
        ) from compatibility_error
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass

def classify(loaded,path,class_list):
    if loaded is None: raise RuntimeError('Required Keras model is not loaded.')
    if not class_list: raise RuntimeError('No dataset class names available for this model.')
    shape=loaded.input_shape
    if isinstance(shape,list): shape=shape[0]
    if len(shape)!=4: raise RuntimeError(f'Expected image model input, got {shape}.')
    h=int(shape[1] or 224); w=int(shape[2] or 224)
    with Image.open(path) as im: arr=np.asarray(im.convert('RGB').resize((w,h),Image.Resampling.BILINEAR),dtype=np.float32)
    # Existing training notebook embeds MobileNetV2 preprocess_input in the model.
    # Feed RGB pixels in [0,255] and do not apply preprocessing twice.
    start=time.perf_counter(); output=loaded.predict(np.expand_dims(arr,0),verbose=0); elapsed=(time.perf_counter()-start)*1000
    if isinstance(output,(list,tuple)): output=output[0]
    scores=np.asarray(output,dtype=float).reshape(-1)
    if scores.size==1 and len(class_list)==2: scores=np.array([1-scores[0],scores[0]])
    if scores.size!=len(class_list): raise RuntimeError(f'Model outputs {scores.size} scores but dataset contains {len(class_list)} classes. Check training class order.')
    if np.any(scores<0) or not np.isclose(scores.sum(),1,atol=1e-3):
        ex=np.exp(scores-np.max(scores)); scores=ex/ex.sum()
    ix=int(np.argmax(scores))
    return {'predicted_class':class_list[ix],'score':float(scores[ix]),'class_scores':[{'class_name':class_list[i],'score':float(scores[i])} for i in np.argsort(scores)[::-1]],'inference_ms':round(elapsed,2),'input_size':[w,h]}

@app.on_event('startup')
def startup():
    rebuild_index()
    global model,region_model,model_error,region_error
    for kind,path in [('main',MAIN_MODEL),('region',REGION_MODEL)]:
        try:
            loaded=load_keras(path)
            if kind=='main': model=loaded
            else: region_model=loaded
        except Exception as e:
            if kind=='main': model_error=str(e)
            else: region_error=str(e)

@app.get('/')
def index(): return FileResponse(STATIC/'index.html')
@app.get('/api/health')
def health():
    tf_version = "not imported"
    keras_version = "not imported"
    try:
        import tensorflow as tf
        tf_version = getattr(tf, "__version__", "unknown")
        try:
            import keras
            keras_version = getattr(keras, "__version__", "unknown")
        except Exception:
            keras_version = "unavailable"
    except Exception:
        tf_version = "unavailable"
    return {
        'status':'online',
        'model_loaded':model is not None,
        'region_model_loaded':region_model is not None,
        'model_error':model_error,
        'region_error':region_error,
        'tensorflow_version':tf_version,
        'keras_version':keras_version
    }
@app.post('/api/dataset/upload')
async def dataset_upload(file:UploadFile=File(...)):
    if not file.filename.lower().endswith('.zip'): raise HTTPException(400,'Upload a ZIP dataset.')
    safe_extract(await file.read()); rebuild_index()
    return {'message':'Dataset indexed.','total_images':len(images),'classes':labels,'region_classes':region_labels}
@app.post('/api/models/upload/{kind}')
async def model_upload(kind:str,file:UploadFile=File(...)):
    global model,region_model,model_error,region_error
    if kind not in {'model','region'}: raise HTTPException(400,'Use model or region.')
    if not file.filename.lower().endswith('.keras'): raise HTTPException(400,'Upload a .keras file.')
    path=MAIN_MODEL if kind=='model' else REGION_MODEL
    content=await file.read()
    if len(content)>2*1024*1024*1024: raise HTTPException(413,'Model file too large.')
    path.write_bytes(content)
    try:
        loaded=load_keras(path)
        if kind=='model': model=loaded; model_error=None
        else: region_model=loaded; region_error=None
        return {'message':f'{kind} model loaded successfully.'}
    except Exception as e:
        if kind=='model': model=None; model_error=str(e)
        else: region_model=None; region_error=str(e)
        raise HTTPException(400,f'Model load failed: {e}')
@app.get('/api/dataset/info')
def dataset_info():
    counts={}
    for item in images.values(): counts[item['label']]=counts.get(item['label'],0)+1
    return {'ready':bool(images),'total_images':len(images),'classes':labels,'class_counts':counts,'region_classes':region_labels,'samples':[{'sample_id':sid,'image_url':f'/api/dataset/image/{sid}'} for sid in list(images)[:500] ]}
@app.get('/api/dataset/image/{sample_id}')
def image_file(sample_id:str):
    item=images.get(sample_id)
    if not item: raise HTTPException(404,'Image not found.')
    return FileResponse(item['path'],media_type=mimetypes.guess_type(item['path'].name)[0] or 'image/jpeg')
@app.post('/api/scenario')
def scenario(count:int=12):
    if not images: raise HTTPException(409,'Upload dataset ZIP first.')
    if count<1 or count>30: raise HTTPException(400,'Track count must be 1–30.')
    tracks.clear(); results.clear()
    ids=random.sample(list(images),min(count,len(images)))
    for i,sid in enumerate(ids,1):
        a=random.uniform(0,2*math.pi); r=random.uniform(.48,.9); tid=f'TRK-{i:03d}'
        tracks[tid]={'track_id':tid,'sample_id':sid,'x':math.cos(a)*r,'y':math.sin(a)*r,'vx':random.uniform(-.06,.06),'vy':random.uniform(-.06,.06),'status':'PENDING'}
    return {'tracks':[{k:v for k,v in t.items() if k not in {'vx','vy'}} for t in tracks.values()],'track_count':len(tracks)}
@app.post('/api/predict/{track_id}')
def predict(track_id:str):
    global uncertain
    if track_id not in tracks: raise HTTPException(404,'Track not found.')
    if track_id in results: return results[track_id]
    if model is None: raise HTTPException(503,'Upload helicopter_model_classifier.keras first.')
    item=images[tracks[track_id]['sample_id']]
    try:
        pred=classify(model,item['path'],labels); region=None
        if region_model is not None and region_labels:
            try: region=classify(region_model,item['path'],region_labels)
            except Exception as e: region={'error':str(e)}
        status='CLASSIFIED' if pred['score']>=.60 else 'REVIEW REQUIRED'
        if status!='CLASSIFIED': uncertain+=1
        result={'track_id':track_id,'predicted_class':pred['predicted_class'],'score':pred['score'],'class_scores':pred['class_scores'],'inference_ms':pred['inference_ms'],'input_size':pred['input_size'],'status':status,'region_result':region,'timestamp':time.strftime('%H:%M:%S')}
        results[track_id]=result; tracks[track_id]['status']=status; latencies.append(pred['inference_ms']); return result
    except Exception as e: raise HTTPException(500,f'Inference failed: {e}')
@app.get('/api/analytics')
def analytics():
    return {'total_tracks':len(tracks),'processed_tracks':len(results),'pending_tracks':max(0,len(tracks)-len(results)),'uncertain_predictions':uncertain,'average_inference_ms':round(sum(latencies)/len(latencies),2) if latencies else None,'model_loaded':model is not None}
@app.post('/api/simulation/reset')
def reset(): tracks.clear(); results.clear(); return {'message':'Simulation reset.'}
