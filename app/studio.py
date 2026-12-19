"""Local P1 portrait viewer. Inference only. No remote uploads, image logs or training jobs."""
from __future__ import annotations

import subprocess
import sys
import time
import json
import math
import os
from pathlib import Path
import secrets
import threading
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "1")
os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parent / ".p1_keras"))
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
PROJECT = Path("C:/P1") if os.name == "nt" else ROOT.parent
CHECKPOINT = PROJECT / "P1_private_baseline_v1" / "training" / "epoch_005.keras"
MAX_EDGE = 1024
MAX_BYTES = MAX_EDGE * MAX_EDGE * 4

class StudioError(Exception):
    """Only these fixed messages are safe to send to the page."""

def inspect_archive(path):
    if not path.is_file():
        raise StudioError("Cannot find P1_private_baseline_v1\\training\\epoch_005.keras. Check your local model folder. Then reopen Start P1 Studio.cmd.")
    with zipfile.ZipFile(path) as z:
        if z.getinfo("config.json").file_size > 1500000 or "model.weights.h5" not in z.namelist():
            raise StudioError("Unexpected checkpoint format.")
        spec = json.loads(z.read("config.json"))
    layers = spec["config"]["layers"]
    expected = {"InputLayer":1, "Conv2D":4, "MaxPooling2D":4, "Flatten":1, "Dense":4, "Dropout":2}
    names = [item["class_name"] for item in layers]
    if (spec["class_name"] != "Functional" or len(names) != sum(expected.values())
            or not all(item["module"] == "keras.layers" for item in layers)
            or any(names.count(k) != v for k,v in expected.items())):
        raise StudioError("Checkpoint architecture differs from the P1 course model.")
    outputs = {item["config"]["name"]:item["config"].get("activation")
               for item in layers if item["class_name"] == "Dense" and item["config"]["units"] == 1}
    if outputs != {"gender_out":"sigmoid","age_out":"relu"}:
        raise StudioError("The checkpoint has different output layers.")

def verify_layout(model):
    if (tuple(model.input_shape[1:]) != (128,128,1)
            or tuple(model.output_names) != ("gender_out", "age_out")
            or model.count_params() != 5107458):
        raise StudioError("The saved model has unexpected inputs or outputs.")

def load_local(path):
    # Only the user's trusted, fixed course checkpoint is accepted. No web load endpoint.
    inspect_archive(path)
    import tensorflow as tf
    model = tf.keras.models.load_model(str(path), compile=False, safe_mode=True)
    verify_layout(model)
    return model

# A separate dependency folder prevents pip from changing the trained model's
# NumPy, Keras or TensorFlow environment. The local server never installs code.
def detector_package():
    if int(np.__version__.split('.')[0]) >= 2:
        return ("4.14.0.94", "cbed65415b8f6a9541c705afe3e64795840524d0ff3bc58f507826284a1dc64b")
    return ("4.11.0.86", "6c304df9caa7a6a5710b91709dd4786bf20a74d57672b3c31f7033cc638174ca")


def detector_folder():
    return ROOT.parent / ("face-detection-" + detector_package()[0])


def load_locator(folder=None, report=False):
    # A worker can import just one OpenCV build. Probe new installations in
    # a fresh Python process before making them the preferred detector.
    try:
        import importlib.util
        if folder is None:
            folder = detector_folder()
        folder = Path(folder)
        isolated = folder.is_dir() and not folder.is_symlink() and (folder/"cv2/__init__.py").is_file()
        if isolated:
            sys.path.insert(0, str(folder))
        if importlib.util.find_spec("cv2") is None:
            if report: print("missing")
            return None
        import cv2
        if isolated and Path(cv2.__file__).resolve().parent != (folder/"cv2").resolve():
            raise ImportError()
        cv2.setNumThreads(1)
        base = Path(cv2.__file__).resolve().parent / "data"
        supplied = getattr(getattr(cv2, "data", None), "haarcascades", None)
        folders = [base] if not supplied else [Path(supplied), base]
        for directory in folders:
            for name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
                path = directory / name
                if not path.is_file():
                    continue
                try:
                    detector = cv2.CascadeClassifier(str(path))
                    if detector.empty():
                        continue
                    detector.detectMultiScale(np.zeros((128,128), dtype=np.uint8),
                                              scaleFactor=1.12, minNeighbors=5, minSize=(36,36))
                    if report: print("ok")
                    return detector
                except Exception:
                    continue
        if report: print("cascade")
    except (ImportError, OSError):
        if report: print("runtime")
    except Exception:
        if report: print("failed")
    return None


def probe_locator(folder=None):
    args = [sys.executable, "-I", "-B", str(SCRIPT), "--probe-detector"]
    if folder is not None:
        args.append(str(folder))
    try:
        probe = subprocess.run(args, capture_output=True, timeout=20, check=False)
        if probe.returncode == 0:
            status = probe.stdout.strip().splitlines()[-1].decode("ascii")
            if status in ("ok", "missing", "cascade", "runtime", "failed"):
                return status
    except (OSError, subprocess.SubprocessError, IndexError, UnicodeError):
        pass
    return "failed"


def install_detector():
    import tempfile
    folder = detector_folder()
    if folder.resolve() != ROOT.parent.resolve() / folder.name:
        raise ValueError("Invalid target")
    version, checksum = detector_package()
    with tempfile.TemporaryDirectory(prefix="opencv-stage-", dir=ROOT.parent) as work:
        work = Path(work)
        target = work / "package"
        req = work / "detector.txt"
        req.write_text(f"opencv-python-headless=={version} --hash=sha256:{checksum}\n", encoding="ascii")
        result = subprocess.run([sys.executable, "-I", "-m", "pip", "--isolated", "install",
            "--no-input", "--disable-pip-version-check", "--no-deps", "--no-compile", "--no-cache-dir",
            "--only-binary=:all:", "--require-hashes", "--index-url", "https://pypi.org/simple",
            "--target", str(target), "-r", str(req)], timeout=240, check=False)
        if result.returncode:
            return "download"
        if not (target / "cv2/__init__.py").is_file():
            return "failed"
        tested = probe_locator(target)
        if tested != "ok":
            return tested
        # Preserve any older contents in this app-owned path, including a broken copy.
        previous = None
        if folder.exists():
            if not folder.is_dir() or folder.is_symlink():
                raise ValueError("Unexpected target")
            previous = folder.with_name(folder.name + "-backup-" + secrets.token_hex(5))
            folder.rename(previous)
        try:
            target.rename(folder)
        except OSError:
            if previous is not None:
                previous.rename(folder)
            raise
        return probe_locator()


def prepare_detector():
    """Console consent only. A failed or declined repair keeps manual mode available."""
    import sysconfig
    if not CHECKPOINT.is_file():
        return "checkpoint"
    print("\nP1 Studio 6.2.0 is checking face detection, including the P1-only folder.", flush=True)
    reason = probe_locator()
    if reason == "ok":
        print("Face detection ready. No separate pip command is needed.", flush=True)
        return reason
    details = {
        "missing": "OpenCV is missing in this Python environment.",
        "runtime": "OpenCV could not load its native libraries.",
        "cascade": "The frontal face detector files are missing or unusable.",
        "failed": "The OpenCV test did not finish successfully."
    }
    print(details.get(reason, details["failed"]), flush=True)
    if (sysconfig.get_platform() == "win-amd64" and sys.implementation.name == "cpython"
            and not sysconfig.get_config_var("Py_GIL_DISABLED") and sys.stdin and sys.stdin.isatty()):
        print("Automatic visitor counts need OpenCV. The manual portrait tool works without it.")
        print(r"Download about 41 MB from PyPI to C:\P1\P1_App only? Your .venv will stay unchanged.")
        try:
            choice = input("Enable automatic face detection now? Type Y and press Enter, or press Enter to skip: ")
            if choice.strip().lower() in ("y", "yes"):
                reason = install_detector()
                if reason == "ok":
                    print("Face detection verified. Starting P1 Studio.", flush=True)
                    return reason
        except (EOFError, OSError, subprocess.SubprocessError, ValueError):
            reason = "download"
    print("Starting in manual portrait mode. Automatic visit counting is paused.", flush=True)
    return reason


def crop_box(picture, detector, manual):
    w,h = picture.size
    if manual:
        try:
            x,y,s = map(float, manual.split(","))
        except (ValueError,TypeError):
            raise StudioError("Adjust the face guide and try again.") from None
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x,y,s)):
            raise StudioError("Invalid face guide.")
        side = round(s*min(w,h))
        left = round(x*w)
        top = round(y*h)
        if side < 36 or left+side > w+1 or top+side > h+1:
            raise StudioError("Keep the face guide inside the image.")
        return min(left,w-side), min(top,h-side), side
    if detector is None:
        raise StudioError("Use the manual guide to frame one face.")
    # Search a small preview, then crop the original lossless working frame.
    try:
        scale = min(1.,480/max(w,h))
        tw, th = int(round(w*scale)), int(round(h*scale))
        with picture.convert("L") as gray, gray.resize((tw, th), Image.Resampling.BILINEAR) as thumb:
            pixels = np.array(thumb, dtype=np.uint8, order="C")
        rects = detector.detectMultiScale(pixels, scaleFactor=1.13, minNeighbors=5, minSize=(36,36))
        if not len(rects):
            return "empty"
        if len(rects)>1:
            return "multiple"
        x,y,b,c = [int(v) for v in rects[0]]
        side = min(w,h,round(max(b*w/tw,c*h/th)))
        if side<50:
            return "empty"
        return max(0,min(w-side,round(x*w/tw))),max(0,min(h-side,round(y*h/th))),side
    except Exception:
        return "guide"

def model_input(picture, rect):
    x,y,s = rect
    with picture.crop((x,y,x+s,y+s)) as crop, crop.convert("L") as gray:
        with gray.resize((128,128), Image.Resampling.BILINEAR) as tiny:
            batch = np.asarray(tiny,dtype=np.float32).reshape(1,128,128,1) / np.float32(255)
    return batch

def raw_outputs(model, batch):
    outputs = model(batch, training=False)
    if (tuple(model.output_names) != ("gender_out","age_out") or
            not isinstance(outputs,(list,tuple)) or len(outputs) != 2):
        raise StudioError("Model output order changed. Prediction cleared.")
    values = [np.asarray(item) for item in outputs]
    if any(v.shape != (1,1) or v.dtype.kind != "f" or not np.isfinite(v).all() for v in values):
        raise StudioError("Invalid model output. Prediction cleared.")
    score,age = [float(v[0,0]) for v in values]
    if not 0 <= score <= 1 or age < 0:
        raise StudioError("The model returned an invalid value.")
    return score,age

def read_outputs(model,batch):
    score,age=raw_outputs(model,batch)
    return age,int(score >= .5)

def analyze(blob, manual, model, locator, dimensions):
    """A bounded RGBA buffer from the app's canvas, with no disk or PNG round trip."""
    started = time.perf_counter()
    try:
        w,h = (int(i) for i in dimensions.split("x"))
        if min(w,h)<96 or max(w,h)>MAX_EDGE or len(blob)!=w*h*4:
            raise ValueError()
    except (ValueError, AttributeError):
        raise StudioError("F01 · Invalid frame size. Retry this photo.") from None
    arr = np.frombuffer(blob, dtype=np.uint8).reshape(h,w,4)
    if arr[:,:,3].min() != 255:
        raise StudioError("F02 · Transparency detected. Choose an opaque photo.")
    with Image.frombytes("RGBA", (w,h), blob) as frame:
        box = crop_box(frame,locator,manual)
        if isinstance(box,str):
            return {"state":box}
        batch = model_input(frame,box)
    prepared = time.perf_counter()
    try:
        age,category = read_outputs(model,batch)
    except StudioError:
        raise
    except Exception as ex:
        print("M02 inference:",type(ex).__name__,file=sys.stderr,flush=True)
        raise StudioError("M02 · Model inference stopped. Retry or restart Start P1 Studio.cmd.") from None
    finished = time.perf_counter()
    return {"state":"ok","age":age,"label":category,"box":[int(v) for v in box],
            "prepare_ms":round((prepared-started)*1000),"model_ms":round((finished-prepared)*1000)}

# P1 v6 runs only the verified 128x128 grayscale course architecture.
# Weights move from the checkpoint reader to the small CPU worker in RAM.
CONV = [(3,3,i,o) for i,o in [(1,32),(32,64),(64,128),(128,256)]]
KERNELS = CONV + [(9216,256),(256,1)]*2
SHAPES = [shape for k in KERNELS for shape in (k,(k[-1],))]
COUNT = sum(math.prod(t) for t in SHAPES)
assert COUNT == 5107458

def preceding(layer):
    # Checkpoint has one tensor at each edge of the two independent heads.
    history = layer.input._keras_history
    return history.operation if hasattr(history,"operation") else history[0]

def encode(model):
    chain=[layer for layer in model.layers if type(layer).__name__=="Conv2D"]
    if len(chain)!=4:
        raise ValueError("convolution layout")
    for name in ("gender_out","age_out"):
        output=model.get_layer(name)
        dropout=preceding(output)
        hidden=preceding(dropout)
        if (type(dropout).__name__!="Dropout" or type(hidden).__name__!="Dense"
                or type(preceding(hidden)).__name__!="Flatten"):
            raise ValueError("branch layout")
        chain.extend((hidden,output))
    data=[]
    for layer in chain:
        for a in layer.get_weights():
            if a.shape!=SHAPES[len(data)] or not np.isfinite(a).all():
                raise ValueError("parameter check")
            data.append(a.astype("<f4",copy=False).tobytes())
    if len(data)!=len(SHAPES):
        raise ValueError("weight count")
    return b"".join(data)

class CPUModel:
    output_names=("gender_out","age_out")
    input_shape=(None,128,128,1)
    def count_params(self):return COUNT
    def __init__(self,raw):
        if len(raw)!=4*COUNT:
            raise ValueError("weights")
        vals=np.frombuffer(raw,dtype="<f4")
        if not np.isfinite(vals).all():
            raise ValueError("weights")
        self.params=[]
        i=0
        for shape in SHAPES:
            j=i+math.prod(shape)
            self.params.append(vals[i:j].reshape(shape))
            i=j
    def __call__(self,x,training=False):
        if training or x.shape!=(1,128,128,1):
            raise ValueError("inference only")
        a=x[0]
        for k in range(0,8,2):
            kernel,bias=self.params[k:k+2]
            h,w,c=a.shape
            patches=np.lib.stride_tricks.sliding_window_view(a,(3,3),axis=(0,1))
            rows=np.ascontiguousarray(patches.transpose(0,1,3,4,2)).reshape(-1,9*c)
            features=rows @ kernel.reshape(9*c,-1)
            features+=bias
            np.maximum(features,0,out=features)
            oh,ow=(h-2)//2,(w-2)//2
            z=features.reshape(h-2,w-2,-1)[:oh*2,:ow*2]
            a=np.maximum(np.maximum(z[0::2,0::2],z[0::2,1::2]),
                         np.maximum(z[1::2,0::2],z[1::2,1::2]))
        flat=a.reshape(1,-1)
        def head(i):
            w,b,k,d=self.params[i:i+4]
            return np.maximum(flat@w+b,0) @ k + d
        score=head(8)
        age=head(12)
        return [1/(1+np.exp(-np.clip(score,-87,87))),np.maximum(0,age)]

def probe_inputs():
    r,c=np.indices((128,128))
    for arr in [((r+2*c)%256),((r//11+c//13)%2)*205+25,((r-56)**2+(c-52)**2)%256]:
        yield (arr.astype(np.float32)/np.float32(255)).reshape(1,128,128,1)

def checked_weights(trusted):
    raw=encode(trusted)
    cpu=CPUModel(raw)
    verify_layout(cpu)
    worst=np.zeros(2)
    for probe in probe_inputs():
        ref=raw_outputs(trusted,probe)
        actual=raw_outputs(cpu,probe)
        worst=np.maximum(worst,np.abs(np.subtract(ref,actual)))
        def choices(pair):
            score,age=pair
            return score>=0.5,20<=age<=30,age>60
        if choices(ref)!=choices(actual) or worst[0]>0.0001 or worst[1]>0.001:
            raise ValueError("output equivalence")
    return raw,worst.tolist()

def export_checkpoint(out):
    try:
        original=load_local(CHECKPOINT)
        read_outputs(original,next(probe_inputs()))
        try:
            raw,errors=checked_weights(original)
        except Exception as e:
            print("CPU check unavailable. Keeping original Keras inference.",type(e).__name__,file=sys.stderr,flush=True)
            out.write(b'NATIVE\n')
            return
        out.write(json.dumps({"errors":errors}).encode()+b'\n'+raw)
    except StudioError as exc:
        out.write(b"ERROR "+str(exc).encode("utf-8")+b"\n")
    except Exception as exc:
        print("Checkpoint:",type(exc).__name__,file=sys.stderr,flush=True)
        out.write(b"ERROR Cannot load the local Keras checkpoint. Check the Python environment.\n")
    finally:
        out.flush()

def emit(out,d):
    out.write(json.dumps(d,allow_nan=False,separators=(",",":")).encode()+b"\n")
    out.flush()

def visit_faces(frame,locator):
    """Find frontal faces on a preview. All model crops come from the working frame."""
    if locator is None:
        raise StudioError('V01 · OpenCV face detection is unavailable. Check the P1 environment.')
    w,h=frame.size
    scale=min(1.,720/max(w,h))
    tw,th=round(w*scale),round(h*scale)
    with frame.convert('L') as gray, gray.resize((tw,th),Image.Resampling.BILINEAR) as view:
        coords=locator.detectMultiScale(np.array(view,dtype=np.uint8,order='C'),
            scaleFactor=1.12,minNeighbors=5,minSize=(36,36))
    kept=[]
    for x,y,r,b in sorted(coords,key=lambda a:-int(a[2])*int(a[3])):
        side=min(w,h,round(max(int(r)*w/tw,int(b)*h/th)))
        if side<42: continue
        x=max(0,min(w-side,round((int(x)+int(r)/2)*w/tw-side/2)))
        y=max(0,min(h-side,round((int(y)+int(b)/2)*h/th-side/2)))
        def duplicate(box):
            u,v,s=box
            overlap=max(0,min(x+side,u+s)-max(x,u))*max(0,min(y+side,v+s)-max(y,v))
            return overlap > .64*min(s,side)**2
        if not any(duplicate(box) for box in kept):
            kept.append((x,y,side))
    return sorted(kept[:8]),len(kept)>8

def visit_frame(blob,dimensions,model,locator):
    start=time.perf_counter()
    try:
        w,h=map(int,dimensions.split('x'))
        if min(w,h)<96 or max(w,h)>MAX_EDGE or len(blob)!=w*h*4:raise ValueError()
    except (AttributeError,ValueError):
        raise StudioError('V02 · Invalid video frame dimensions.') from None
    if np.frombuffer(blob,dtype=np.uint8)[3::4].min()!=255:
        raise StudioError('V03 · Non-opaque video frame.')
    with Image.frombytes('RGBA',(w,h),blob) as frame:
        boxes,limited=visit_faces(frame,locator)
        batches=[model_input(frame,rect) for rect in boxes]
    located=time.perf_counter()
    people=[]
    for rect,batch in zip(boxes,batches):
        age,label=read_outputs(model,batch)
        if age>150:
            raise StudioError('V04 · Model estimate out of range. Check framing.')
        people.append(dict(box=rect,age=age,label=label))
    return dict(state='visits',people=people,limited=limited,
                prepare_ms=round((located-start)*1000),model_ms=round((time.perf_counter()-located)*1000))

def save_visits(data):
    """Only fixed fields reach the CSV. No arbitrary path, free text, pixels or names."""
    from datetime import datetime, timedelta, timezone
    import csv, io
    source=data.get('source')
    rows=data.get('rows')
    if source not in ('camera','video','sample') or not isinstance(rows,list) or not 1<=len(rows)<=10000:
        raise ValueError()
    zone=data.get('zone')
    start=data.get('start')
    if type(zone) is not int or not -840<=zone<=840:raise ValueError()
    if start is not None and (type(start) is not int or not 0<=start<4102444800000):raise ValueError()
    if source=='camera' and start is None:raise ValueError()
    if source=='sample' and start is not None:raise ValueError()
    tz=timezone(timedelta(minutes=zone))
    body=io.StringIO(newline='')
    out=csv.writer(body)
    out.writerow(['visit_id','age_estimate_years','gender_model_label','senior_over_60','visit_time','elapsed','time_basis','source'])
    seen=set()
    last=-1
    for row in rows:
        if not isinstance(row,list) or len(row)!=4:raise ValueError()
        n,ms,age,label=row
        if (any(type(x) is not int for x in (n,ms,label)) or n in seen or not 1<=n<=10000000
                or label not in (0,1) or not 0<=ms<=604800000 or ms<last
                or type(age) not in (int,float) or not 0<=age<=150):raise ValueError()
        seen.add(n)
        last=ms
        elapsed=f'{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d}.{ms%1000:03d}'
        stamp=(datetime.fromtimestamp((start+ms)/1000,tz).isoformat(timespec='milliseconds')
               if start is not None else elapsed)
        basis=('Camera clock' if source=='camera' else 'Recording start' if start is not None
               else 'Clip offset' if source=='video' else 'Simulated offset')
        out.writerow([f'V{n:03d}',age,('Male','Female')[label],'Yes' if age>60 else 'No',
                      stamp,elapsed,basis,source])
    folder=PROJECT/'P1_private_visits'
    if folder.resolve()!=PROJECT.resolve()/'P1_private_visits':raise OSError('Unexpected directory')
    folder.mkdir(exist_ok=True)
    name=('sample' if source=='sample' else 'visits')+datetime.now().strftime('_%Y%m%d_%H%M%S_')+secrets.token_hex(3)+'.csv'
    target=folder/name
    try:
        with target.open('x',encoding='utf-8-sig',newline='') as file:
            file.write(body.getvalue())
    except FileExistsError:
        raise
    except OSError:
        target.unlink(missing_ok=True)
        raise
    return dict(count=len(rows),name=name)


def worker_main(out,backend,automatic):
    inp=sys.stdin.buffer
    model=CPUModel(inp.read(COUNT*4)) if backend=="cpu" else load_local(CHECKPOINT)
    verify_layout(model)
    read_outputs(model,next(probe_inputs()))
    locator=load_locator() if automatic else None
    if locator is not None:
        with Image.new("L",(480,360),128) as dry:
            if crop_box(dry,locator,"")=="guide":locator=None
    emit(out,{"state":"ready","auto":locator is not None})
    while True:
        line=inp.readline(512)
        if not line:return
        meta=json.loads(line)
        size=meta["size"]
        if not 0<size<=MAX_BYTES:return
        frame=inp.read(size)
        if len(frame)!=size:return
        try:
            manual=meta["manual"]
            if manual=="@visits":
                result=visit_frame(frame,meta["dimensions"],model,locator)
            elif not manual and locator is None:
                result={"state":"guide"}
            else:
                result=analyze(frame,manual,model,locator,meta["dimensions"])
        except StudioError as e:
            result={"state":"error","error":str(e)}
        except Exception as e:
            print("Frame:",type(e).__name__,file=sys.stderr,flush=True)
            result={"state":"error","error":"F05 · Cannot process this frame. Try the manual face box."}
        del frame
        emit(out,result)

def clean_output():
    # Use a dedicated binary pipe. Keep library startup messages out of the protocol.
    channel=os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    if os.name=="nt":
        import msvcrt
        msvcrt.setmode(channel,os.O_BINARY)
        msvcrt.setmode(sys.stdin.fileno(),os.O_BINARY)
    return os.fdopen(channel,"wb")

VERSION="6.2.0"
SCRIPT=Path(__file__).resolve()
FRAME_LIMIT=6.0

class WorkerLost(Exception):
    pass

class Engine:
    def __init__(self):
        self.proc=None
        self.payload=None
        self.backend="keras"
        self.autoframe=True
        self.detector_reason="unknown"
        self.check=None
        self.closed=False
        self.guard=threading.Lock()
        self.limit=FRAME_LIMIT
    def spawn(self,args):
        with self.guard:
            if self.closed:raise WorkerLost()
            self.proc=subprocess.Popen([sys.executable,"-I","-B",str(SCRIPT),*args],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=None)
            return self.proc
    def initialize(self):
        inspect_archive(CHECKPOINT)
        p=self.spawn(["--check"])
        try:
            report,_=p.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            self.stop_child()
            raise StudioError("M04 · The checkpoint took too long to open. Close older copies of P1 and relaunch.") from None
        if p.returncode!=0 or not report:raise StudioError("M05 · Model startup stopped. Close old model windows and relaunch.")
        head,_,payload=report.partition(b"\n")
        if head.startswith(b"ERROR "):raise StudioError(head[6:].decode("utf-8"))
        if head!=b"NATIVE":
            if len(payload)!=COUNT*4:raise StudioError("M06 · Incomplete weight transfer.")
            self.check=json.loads(head)["errors"]
            self.payload=payload
            self.backend="cpu"
        self.proc=None
    def stop_child(self):
        with self.guard:
            p=self.proc
            self.proc=None
        if p is None:return
        if p.poll() is None:
            try:p.kill()
            except OSError:pass
        try:p.wait(timeout=3)
        except subprocess.TimeoutExpired:pass
        for stream in [p.stdin,p.stdout]:
            if stream is not None:
                try:stream.close()
                except OSError:pass
    def close(self):
        with self.guard:
            self.closed=True
        self.stop_child()
        self.payload=None
    def exchange(self,packet,timeout):
        p=self.proc
        if p is None or p.poll() is not None:raise WorkerLost()
        def expire():
            if p.poll() is None:
                try:p.kill()
                except OSError:pass
        alarm=threading.Timer(timeout,expire)
        alarm.daemon=True
        alarm.start()
        try:
            for data in packet:p.stdin.write(data)
            p.stdin.flush()
            line=p.stdout.readline(4096)
            if not line or not line.endswith(b"\n"):raise WorkerLost()
            return json.loads(line)
        except (OSError,ValueError,AttributeError):
            raise WorkerLost() from None
        finally:
            alarm.cancel()
    def start(self):
        self.stop_child()
        self.spawn(["--worker",self.backend,"auto" if self.autoframe else "manual"])
        info=self.exchange([self.payload] if self.payload is not None else [],18 if self.backend=="cpu" else 90)
        if info.get("state")!="ready":raise WorkerLost()
        self.autoframe=bool(info.get("auto"))
    def run(self,job):
        header=json.dumps({"manual":job.manual,"dimensions":job.dimensions,"size":len(job.frame)}).encode()+b"\n"
        return self.exchange([header,job.frame],15.0 if job.manual=="@visits" else self.limit)

class Job:
    def __init__(self,frame,manual,dimensions):
        self.frame=frame
        self.manual=manual
        self.dimensions=dimensions
        self.since=time.monotonic()
        self.done=threading.Event()
        self.result=None
    def matches(self,other):
        return self.dimensions==other.dimensions and self.manual==other.manual and self.frame==other.frame
    def finish(self,outcome):
        self.result=outcome
        self.frame=None
        self.done.set()

class Studio:
    # All scheduling decisions hold the condition lock. Slow work never holds it.
    def __init__(self,engine=None):
        self.engine=engine or Engine()
        self.cv=threading.Condition()
        self.active=None
        self.waiting=None
        self.closing=False
        self.restarts=0
        self.phase="Starting the model…"
        self.status={"state":"loading","message":"Reading epoch 5 and checking both outputs…"}
        self.sequences={}
        self.thread=threading.Thread(target=self.loop,daemon=True,name="P1-owner")
    def snapshot(self):
        with self.cv:
            return dict(self.status,version=VERSION,phase=self.phase,queued=self.waiting is not None,
                        auto=self.engine.autoframe,restarts=self.restarts,
                        detector="ok" if self.engine.autoframe else getattr(self.engine,"detector_reason","failed"),
                        backend=self.engine.backend,check=self.engine.check)
    def add(self,frame,manual,dimensions,tab,seq):
        incoming=Job(frame,manual,dimensions)
        with self.cv:
            if self.closing or self.status['state']!='ready':
                incoming.finish({"state":"error","error":"The model is restarting. Retry shortly."})
                return incoming
            if tab:
                if seq<self.sequences.get(tab,0):
                    incoming.finish({"state":"superseded"})
                    return incoming
                self.sequences[tab]=seq
                if len(self.sequences)>48:self.sequences.pop(next(iter(self.sequences)))
            if self.waiting and self.waiting.matches(incoming):return self.waiting
            if self.waiting:
                self.waiting.finish({"state":"superseded"})
                self.waiting=None
            if self.active and self.active.matches(incoming):return self.active
            self.waiting=incoming
            self.cv.notify_all()
            return incoming
    def close(self):
        with self.cv:
            self.closing=True
            if self.waiting:self.waiting.finish({"state":"superseded"})
            self.waiting=None
            self.cv.notify_all()
        self.engine.close()
        self.thread.join(4)
    def loop(self):
        try:
            self.engine.initialize()
            self.status={"state":"loading","message":"Warming up the local predictor…"}
            self.engine.start()
        except Exception as e:
            self.engine.close()
            self.status={"state":"error","message":str(e) if isinstance(e,StudioError) else "M07 · Startup did not finish. Close older P1 windows and relaunch."}
            print(self.status["message"],flush=True)
            return
        self.status={"state":"ready"}
        self.phase="Ready"
        print("P1",VERSION,"ready |",self.engine.backend,"|", "automatic framing" if self.engine.autoframe else "manual framing",flush=True)
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.waiting is not None or self.closing)
                if self.closing:return
                job=self.active=self.waiting
                self.waiting=None
                self.phase="Running prediction…"
            started=time.monotonic()
            result={"state":"error","error":"R02 · Worker stopped twice. Check available memory, then retry."}
            for attempt in range(2):
                try:
                    if self.engine.proc is None:self.engine.start()
                    result=self.engine.run(job)
                    break
                except Exception as err:
                    self.engine.stop_child()
                    with self.cv:
                        if self.closing:return
                        self.restarts+=1
                        if self.waiting:
                            result={"state":"superseded"}
                            self.phase="Preparing the newest frame…"
                            break
                        if attempt:break
                        self.phase="Restarting the predictor and keeping this frame…"
                    print("Worker recovery",self.restarts,type(err).__name__,flush=True)
            with self.cv:
                result['queue_ms']=round(1000*(started-job.since))
                job.finish(result)
                self.active=None
                self.phase="Ready"

class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 16
    allow_reuse_address = False
    def __init__(self, studio, markup):
        super().__init__(("127.0.0.1", 0), Handler)
        self.studio = studio
        self.address = "127.0.0.1:%s" % self.server_port
        self.origin = "http://" + self.address
        self.key = secrets.token_urlsafe(32)
        index = (ROOT / "index.html").read_text(encoding="utf8")
        # Keep both viewers on one set of tracking, hair and age rules.
        start = index.index("// Begin shared tracking")
        end = index.index("// End shared tracking", start)
        if markup.count("// __P1_TRACKING__") != 1:
            raise StudioError("M08 · The viewer files differ. Run the P1 updater.")
        page = markup.replace("// __P1_TRACKING__", index[start:end])
        self.visits = index.replace("__P1_SESSION__", self.key).encode("utf8")
        self.page = page.replace("__P1_SESSION__", self.key).encode("utf8")

    def handle_error(self,*args):
        pass # Ignore closed tabs and cancelled requests without logging user info.

class Handler(BaseHTTPRequestHandler):
    server_version = "P1"
    sys_version = ""
    def setup(self):
        super().setup()
        self.connection.settimeout(12)
    def log_message(self,*args):
        pass
    def reply(self, code, obj):
        html = isinstance(obj,bytes)
        body = obj if html else json.dumps(obj,allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ("text/html" if html else "application/json")+"; charset=utf-8")
        self.send_header("Cache-Control","no-store, max-age=0")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Permissions-Policy","camera=(self), microphone=(), geolocation=()")
        self.send_header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; img-src 'self' blob: data:; media-src blob: 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def allowed(self):
        return (self.headers.get("Host") == self.server.address
                and self.headers.get("Origin", self.server.origin) == self.server.origin
                and self.headers.get("Sec-Fetch-Site","same-origin") == "same-origin"
                and self.headers.get("X-P1") == self.server.key)
    def do_GET(self):
        if self.headers.get("Host") != self.server.address:
            return self.reply(403,{})
        if self.path == "/version":
            return self.reply(200,{"app":"P1Lab","version":VERSION})
        if self.path in ("/","/index.html"):
            return self.reply(200,self.server.visits)
        if self.path in ("/portrait","/portrait.html"):
            return self.reply(200,self.server.page)
        if self.path == "/state" and self.allowed():
            return self.reply(200,self.server.studio.snapshot())
        return self.reply(404,{})
    def do_POST(self):
        if (not self.allowed() or self.headers.get("Origin") != self.server.origin
                or self.path not in ("/frame","/visits/frame","/save-visits")):
            return self.reply(403,{})
        app = self.server.studio
        if self.path=="/save-visits":
            try:
                n=int(self.headers.get("Content-Length","0"))
                if (not 0<n<=1000000 or self.headers.get("Content-Type")!="application/json"
                        or "Transfer-Encoding" in self.headers):raise ValueError()
                result=save_visits(json.loads(self.rfile.read(n)))
            except OSError:
                return self.reply(500,{"error":"Could not save CSV. Check available disk space and folder permissions."})
            except Exception:
                return self.reply(400,{"error":"Invalid log. No CSV saved."})
            return self.reply(200,result)
        if app.status["state"]!="ready":
            return self.reply(503,{"error":"Model unavailable."})
        length = self.headers.get("Content-Length","")
        if not length.isdigit() or len(length)>8 or not 0 < int(length) <= MAX_BYTES:
            return self.reply(413,{"error":"Image too large. Choose a smaller photo."})
        if self.headers.get("Content-Type") != "application/octet-stream" or "Transfer-Encoding" in self.headers:
            return self.reply(415,{"error":"F03 · Unexpected frame encoding. Refresh the app."})
        try:
            data = self.rfile.read(int(length))
            if len(data)!=int(length):
                raise StudioError("F04 · Incomplete frame. Retry this photo.")
            tab=self.headers.get("X-Tab","")
            guide=self.headers.get("X-Guide","")
            if self.path=="/visits/frame":guide="@visits"
            elif guide.startswith("@"):return self.reply(400,{"error":"Invalid guide."})
            dims=self.headers.get("X-Size","")
            seq=self.headers.get("X-Seq","0")
            if len(tab)>64 or not seq.isdigit() or len(seq)>15 or len(guide)>128 or len(dims)>16:
                return self.reply(400,{"error":"F07 · Invalid request metadata."})
            job=app.add(data,guide,dims,tab,int(seq))
            del data
            if not job.done.wait(118):
                return self.reply(504,{"error":"R03 · Local model unavailable. Keep this tab and restart the application."})
            result=job.result
        except StudioError as e:
            return self.reply(422,{"error":str(e)})
        except Exception as ex:
            print("F05 frame:",type(ex).__name__,flush=True)
            return self.reply(500,{"error":"F05 · Processing failed. Try again with the face box."})
        self.reply(200,result)

def main():
    # Reuse the running local app on Windows instead of loading a second model.
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        api=ctypes.WinDLL('kernel32',use_last_error=True)
        mutex=api.CreateMutexW
        mutex.argtypes=(ctypes.c_void_p,wintypes.BOOL,wintypes.LPCWSTR)
        mutex.restype=wintypes.HANDLE
        instance=mutex(None,False,r"Local\P1Lab.v6")
        if instance and ctypes.get_last_error()==183:
            import urllib.request, re
            try:
                address=(ROOT.parent/".active").read_text(encoding="ascii").strip()
                if not re.fullmatch(r"http://127[.]0[.]0[.]1:[0-9]{1,5}",address):
                    raise ValueError()
                opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(address+"/version",timeout=2) as reply:
                    if json.loads(reply.read(512)).get("app")!="P1Lab":
                        raise ValueError()
                print("P1 is already running at", address)
                webbrowser.open(address,new=2)
            except Exception:
                print("P1 already has a window open. Return to the previous window or close it before relaunching.")
            return
    markup = (ROOT/"portrait.html").read_text(encoding="utf8")
    app = Studio()
    if os.name == "nt":
        reason = prepare_detector()
        app.engine.detector_reason = reason if reason != "ok" else "worker"
        app.engine.autoframe = reason == "ok"
    with LocalServer(app,markup) as server:
        print("\nP1 v6.2.0   |   This PC only\n",server.origin,"\nKeep this window open. Press Ctrl+C here to quit.\n",flush=True)
        if os.name=="nt":
            try: (ROOT.parent/".active").write_text(server.origin,encoding="ascii")
            except OSError: pass
        app.thread.start()
        try:
            webbrowser.open(server.origin,new=2)
        except Exception:
            print("Open the local address printed above.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Studio stopped.")
        finally:
            app.close()
            if os.name=="nt":
                try: (ROOT.parent/".active").unlink(missing_ok=True)
                except OSError: pass

if __name__ == "__main__":
    if sys.argv[1:2]==["--probe-detector"] and len(sys.argv) in (2,3):
        load_locator(sys.argv[2] if len(sys.argv)==3 else None, report=True)
    elif sys.argv[1:]==["--check"]:
        export_checkpoint(clean_output())
    elif len(sys.argv)==4 and sys.argv[1]=="--worker":
        worker_main(clean_output(),sys.argv[2],sys.argv[3]=="auto")
    else:
        main()
