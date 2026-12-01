"""
ບົດຝຶກຫັດ 12: ການກວດຈັບໃບໜ້າ (Face Detection)
C# (EmguCV)                                               ->  Python (OpenCV + Streamlit)
-------------------------------------------------------------------------------------------
MenuStrip: File (Open, Detect Face Haar, Detect Face LBP) ->  st.popover("File") + ປຸ່ມ Detect Face Haar / LBP
File > Open: inputImage = new Image<Bgr, byte>(file)      ->  st.file_uploader -> cv2.imdecode
new CascadeClassifier("haarcascade_frontalface_alt2.xml") ->  cv2.CascadeClassifier(cv2.data.haarcascades + "...")
new CascadeClassifier("lbpcascade_frontalface.xml")       ->  cv2.CascadeClassifier("cascades/lbpcascade_frontalface.xml")
inputImage.Convert<Gray, byte>()                          ->  cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
classifierFace.DetectMultiScale(grayImage, 1.1, 11)       ->  classifier_face.detectMultiScale2(gray, 1.1, 11)
grayImage.ROI = face                                      ->  gray[y:y + h, x:x + w]
e.X += face.X; e.Y += face.Y                              ->  (ex + x, ey + y, ew, eh)
inputImage.Draw(face, new Bgr(0, 0, 255), 3)              ->  cv2.polylines(img, ..., (0, 0, 255), 3)
MessageBox.Show("There are " + count + " People")         ->  st.toast(...)

ສ່ວນເພີ່ມ (ບໍ່ມີໃນ C#) ເພື່ອໃຫ້ກວດຈັບໄດ້ເກືອບທຸກກໍລະນີ:
  🔄 ທຸກມຸມ        : ໝຸນຮູບ 0–360° (cv2.warpAffine) -> ກວດຈັບທຸກມຸມ -> ແປງກອບກັບມາຮູບເດີມ (cv2.transform)
                     -> ລວມກອບຊ້ຳດ້ວຍ cv2.dnn.NMSBoxesRotated
  Detect Face DNN  : YuNet (cv2.FaceDetectorYN) — ໂຄງຂ່າຍປະສາດ CNN ຂະໜາດ ~230 KB

ໝາຍເຫດ: pip opencv ມີແຕ່ file haarcascade_*.xml (ຢູ່ໃນ cv2.data.haarcascades). file ອື່ນເກັບໄວ້ໃນ repo:
  cascades/lbpcascade_frontalface.xml      <- github.com/opencv/opencv/tree/4.x/data/lbpcascades
  models/face_detection_yunet_2023mar.onnx <- github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet (MIT)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from code_viewer import show_code_button  # noqa: E402
from ui import page_header  # noqa: E402

st.set_page_config(page_title="Ex12 - Face Detection", layout="wide")
page_header(12)
show_code_button(__file__)

IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"]
HAAR_DIR = Path(cv2.data.haarcascades)
LBP_DIR = Path(__file__).parent / "cascades"
YUNET_PATH = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"
# facepath ໃນ code C#: ໃຊ້ alt2, ອີກ 3 ແຖວທີ່ comment ໄວ້ = ທາງເລືອກອື່ນ
FACE_XMLS = ["haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml",
             "haarcascade_frontalcatface.xml", "haarcascade_fullbody.xml"]
EYE_XML = "haarcascade_eye.xml"
LBP_XML = "lbpcascade_frontalface.xml"
RED, GREEN, BLUE, YELLOW = (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)  # ລຳດັບສີ BGR ຄື Bgr(...) ໃນ C#
# 🔄 ທຸກມຸມ: Haar/LBP ທົນການອຽງໄດ້ພຽງ ~±10° -> ໝຸນເທື່ອລະ 15°; YuNet ທົນໄດ້ ~±30° -> ໝຸນເທື່ອລະ 30°
ANGLE_STEP = {"haar": 15, "lbp": 15, "dnn": 30}
SWEEP_MAX_SIDE = 960  # ຮູບທີ່ໝຸນ ຫຍໍ້ໃຫ້ດ້ານຍາວສຸດ ≤ 960 px ເພື່ອຄວາມໄວ (ມຸມ 0° ໃຊ້ຮູບຂະໜາດເຕັມ ຄື C#)


def read_bgr(uploaded) -> np.ndarray | None:
    data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def rect_quad(x, y, w, h) -> np.ndarray:
    """ກອບ (x, y, w, h) -> 4 ມຸມ: ໃຊ້ໄດ້ທັງກອບຊື່ ແລະ ກອບອຽງ (ຫຼັງຈາກໝຸນກັບ)."""
    return np.float32([[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]])


def to_gray(image: np.ndarray, equalize: bool) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)                   # inputImage.Convert<Gray, byte>()
    return cv2.equalizeHist(gray) if equalize else gray


# >>> CODE: new CascadeClassifier(path): ໂຫຼດ file .xml ຂອງ Cascade (ໂຫຼດຄັ້ງດຽວ ແລ້ວໃຊ້ຕໍ່)
@st.cache_resource
def load_cascade(name: str) -> cv2.CascadeClassifier:
    path = (LBP_DIR if name.startswith("lbp") else HAAR_DIR) / name
    classifier = cv2.CascadeClassifier(str(path))
    if classifier.empty():
        raise FileNotFoundError(f"ໂຫຼດ Cascade ບໍ່ໄດ້: {path}")
    return classifier
# <<< CODE


# >>> CODE: detectfacehaar(): ກວດຈັບໃບໜ້າດ້ວຍ Haar ແລ້ວຊອກຫາຕາ ພາຍໃນແຕ່ລະໃບໜ້າ
def detect_face_haar(image, face_xml, scale=1.1, neighbors=11, find_eyes=True,
                     eye_scale=1.1, eye_neighbors=7, equalize=False, eyes_upper=False) -> list[dict]:
    classifier_face = load_cascade(face_xml)                         # new CascadeClassifier(facepath)
    classifier_eye = load_cascade(EYE_XML)                           # new CascadeClassifier(eyepath)
    gray = to_gray(image, equalize)                                  # inputImage.Convert<Gray, byte>()
    # DetectMultiScale(grayImage, 1.1, 11); detectMultiScale2 ສົ່ງຈຳນວນກອບທີ່ຊ້ອນກັນມານຳ -> ໃຊ້ເປັນຄະແນນ
    faces, votes = classifier_face.detectMultiScale2(gray, scale, neighbors)
    result = []
    for (x, y, w, h), vote in zip(faces, votes):                     # foreach (var face in faces)
        eyes = []
        if find_eyes:
            eye_h = int(h * 0.6) if eyes_upper else h                # ເພີ່ມ: ຕາຢູ່ເຄິ່ງເທິງ -> ບໍ່ຫາໃນສ່ວນດັງ/ປາກ
            roi = gray[y:y + eye_h, x:x + w]                         # grayImage.ROI = face
            for ex, ey, ew, eh in classifier_eye.detectMultiScale(roi, eye_scale, eye_neighbors):
                eyes.append(rect_quad(ex + x, ey + y, ew, eh))       # e.X += face.X; e.Y += face.Y
        result.append(dict(box=rect_quad(x, y, w, h), score=float(vote), eyes=eyes))
    return result
# <<< CODE


# >>> CODE: detectfaceLBP(): ກວດຈັບໃບໜ້າດ້ວຍ LBP Cascade
def detect_face_lbp(image, scale=1.1, neighbors=7, equalize=False) -> list[dict]:
    classifier_face = load_cascade(LBP_XML)                          # new CascadeClassifier("lbpcascade_frontalface.xml")
    gray = to_gray(image, equalize)
    faces, votes = classifier_face.detectMultiScale2(gray, scale, neighbors)  # DetectMultiScale(grayImage, 1.1, 7)
    return [dict(box=rect_quad(*face), score=float(vote), eyes=[]) for face, vote in zip(faces, votes)]
# <<< CODE


# >>> CODE: ເພີ່ມ: Detect Face DNN — YuNet (CNN) ທົນຕໍ່ການອຽງ, ແສງ ແລະ ໃບໜ້າທີ່ຖືກບັງບາງສ່ວນ
@st.cache_resource
def load_yunet() -> cv2.FaceDetectorYN:
    if not YUNET_PATH.exists():
        raise FileNotFoundError(f"ບໍ່ພົບ model YuNet: {YUNET_PATH}")
    return cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320))


def detect_face_dnn(image, score_threshold=0.6) -> list[dict]:
    detector = load_yunet()
    detector.setInputSize((image.shape[1], image.shape[0]))          # ຂະໜາດຮູບທີ່ຈະກວດຈັບ (w, h)
    detector.setScoreThreshold(score_threshold)                      # ຄວາມໝັ້ນໃຈຂັ້ນຕ່ຳ (0–1)
    _, faces = detector.detect(image)                                # ແຕ່ລະແຖວ: x, y, w, h, 5 ຈຸດ (x, y), score
    if faces is None:
        return []
    return [dict(box=rect_quad(*f[:4]), score=float(f[14]), eyes=[],
                 points=f[4:14].reshape(5, 2))                       # ຕາຂວາ, ຕາຊ້າຍ, ປາຍດັງ, ມຸມປາກຂວາ, ມຸມປາກຊ້າຍ
            for f in faces]
# <<< CODE


DETECTORS = {"haar": detect_face_haar, "lbp": detect_face_lbp, "dnn": detect_face_dnn}


# >>> CODE: ເພີ່ມ: 🔄 ທຸກມຸມ: ໝຸນຮູບ -> ກວດຈັບ -> ແປງກອບກັບມາຮູບເດີມ -> ລວມກອບຊ້ຳ (NMS)
def rotate_image(image: np.ndarray, angle: float):
    """ໝຸນຮູບ angle ອົງສາ (ທວນເຂັມໂມງ) ໂດຍຂະຫຍາຍພື້ນທີ່ບໍ່ໃຫ້ມຸມຮູບຂາດ.
    ສົ່ງຄືນ (ຮູບທີ່ໝຸນແລ້ວ, matrix ສຳລັບແປງຈຸດກັບມາຮູບເດີມ)."""
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w, new_h = int(h * sin + w * cos + 0.5), int(h * cos + w * sin + 0.5)
    m[0, 2] += new_w / 2 - w / 2                                     # ເລື່ອນໃຫ້ຮູບຢູ່ກາງພື້ນທີ່ໃໝ່
    m[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(image, m, (new_w, new_h)), cv2.invertAffineTransform(m)


def map_back(points: np.ndarray, back: np.ndarray, scale: float) -> np.ndarray:
    """ແປງຈຸດຈາກຮູບທີ່ໝຸນ (ແລະ ຫຍໍ້) ກັບມາເປັນຕຳແໜ່ງໃນຮູບເດີມ."""
    return cv2.transform(points.reshape(-1, 1, 2), back).reshape(-1, 2) / scale


@st.cache_data(show_spinner="ກຳລັງກວດຈັບໃບໜ້າ...")
def find_faces(image: np.ndarray, method: str, params: dict, all_angles: bool) -> list[dict]:
    detect = DETECTORS[method]
    found = detect(image, **params)                                  # ມຸມ 0°: ຮູບເດີມ ຂະໜາດເຕັມ (ຄື code C#)
    if not all_angles:
        return found

    k = min(1.0, SWEEP_MAX_SIDE / max(image.shape[:2]))              # ຫຍໍ້ຮູບກ່ອນໝຸນ ເພື່ອຄວາມໄວ
    small = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else image
    for angle in range(ANGLE_STEP[method], 360, ANGLE_STEP[method]):
        rotated, back = rotate_image(small, angle)
        for face in detect(rotated, **params):                       # ໃບໜ້າທີ່ອຽງ angle° ຈະຕັ້ງຊື່ໃນຮູບທີ່ໝຸນແລ້ວ
            face["box"] = map_back(face["box"], back, k)
            face["eyes"] = [map_back(eye, back, k) for eye in face["eyes"]]
            if "points" in face:
                face["points"] = map_back(face["points"], back, k)
            found.append(face)
    if not found:
        return []

    # ໃບໜ້າດຽວກັນມັກຖືກພົບໃນຫຼາຍມຸມທີ່ໃກ້ກັນ -> ເກັບສະເພາະກອບທີ່ຄະແນນສູງສຸດ (Non-Maximum Suppression)
    boxes = [cv2.minAreaRect(face["box"].astype(np.float32)) for face in found]
    keep = cv2.dnn.NMSBoxesRotated(boxes, [face["score"] for face in found], 0.0, 0.3)
    return [found[i] for i in np.array(keep, dtype=int).flatten()]
# <<< CODE


# >>> CODE: inputImage.Draw(rect, new Bgr(...), 3) + MessageBox.Show(...)
def draw_quad(image: np.ndarray, quad: np.ndarray, color, thickness: int = 3) -> None:
    cv2.polylines(image, [np.round(quad).astype(np.int32)], True, color, thickness, cv2.LINE_AA)


def people_message(count: int) -> str:
    if count == 0:
        return "There are no People"
    if count == 1:
        return "There is only 1 Person"  # C#: "There is only" + count -> ຂາດຍະຫວ່າງ ("only1"); ໃນນີ້ແກ້ແລ້ວ
    return f"There are {count} People"
# <<< CODE


ss = st.session_state
ss.setdefault("ex12_id", None)    # file_id ຂອງຮູບທີ່ເປີດຢູ່
ss.setdefault("ex12_done", [])    # ຄຳສັ່ງທີ່ກົດແລ້ວ ("haar" / "lbp" / "dnn") -> ກອບທຸກຄຳສັ່ງຢູ່ໃນຮູບດຽວກັນ ຄື C#

# ---------- MenuStrip: File | Detect Face Haar | Detect Face LBP | Detect Face DNN | parameter | ທຸກມຸມ ----------
m1, m2, m3, m4, m5, m6, m7 = st.columns([0.9, 1.5, 1.5, 1.5, 1.9, 1.3, 1.1], vertical_alignment="center")
with m1.popover("File", width="stretch"):
    # >>> CODE: File > Open: inputImage = new Image<Bgr, byte>(opf.FileName)
    in_file = st.file_uploader("Open", type=IMAGE_TYPES)
    # <<< CODE
    st.caption("**Exit**: ໃນ web app ບໍ່ມີ this.Close() — ປິດ tab browser ຫຼື ກົດ Ctrl+C ໃນ terminal.")

all_angles = m6.toggle("🔄 ທຸກມຸມ", value=True,
                       help="ໝຸນຮູບ 0–360° ແລ້ວກວດຈັບທຸກມຸມ ເພື່ອຫາໃບໜ້າທີ່ອຽງ, ນອນ ຫຼື ກັບຫົວ (ຊ້າລົງ). "
                            "ປິດ = ກວດຈັບຄັ້ງດຽວໃນຮູບຕາມເດີມ ຄື code C#")

with m5.popover("⚙️ ປັບຄ່າ parameter", width="stretch"):
    st.caption("ຄ່າເລີ່ມຕົ້ນ = ຄ່າໃນ code C# (ຍົກເວັ້ນທາງເລືອກທີ່ໝາຍວ່າ \"ບໍ່ມີໃນ code C#\")")
    equalize = st.checkbox("equalizeHist ກ່ອນກວດຈັບ Haar / LBP (ບໍ່ມີໃນ code C#)", value=False,
                           help="ປັບ contrast ຂອງຮູບເທົາກ່ອນ DetectMultiScale (ຄືຕົວຢ່າງ facedetect ຂອງ OpenCV) "
                                "— ຊ່ວຍ LBP ໄດ້ຫຼາຍ ເມື່ອຮູບມືດ ຫຼື contrast ຕ່ຳ")
    st.divider()
    st.markdown("**Haar** (ກອບແດງ = ໃບໜ້າ, ກອບຂຽວ = ຕາ)")
    face_xml = st.selectbox("facepath", FACE_XMLS, index=0,
                            help="ໃນ code C# ໃຊ້ alt2; ອີກ 3 file ແມ່ນແຖວທີ່ comment ໄວ້ (//string facepath = ...)")
    h1, h2 = st.columns(2)
    haar_scale = h1.slider("scaleFactor", 1.05, 1.5, 1.1, step=0.05, key="ex12_haar_scale",
                           help="ຫຍໍ້ຮູບເທື່ອລະ 10% (1.1) ເພື່ອຊອກຫາໃບໜ້າທຸກຂະໜາດ. ນ້ອຍລົງ = ລະອຽດຂຶ້ນ ແຕ່ຊ້າກວ່າ")
    haar_neighbors = h2.slider("minNeighbors", 1, 20, 11, key="ex12_haar_nb",
                               help="ຈຳນວນກອບທີ່ຊ້ອນກັນຂັ້ນຕ່ຳ ຈຶ່ງນັບເປັນໃບໜ້າ. ຫຼາຍຂຶ້ນ = ເຂັ້ມງວດຂຶ້ນ, ຜິດໜ້ອຍລົງ")
    find_eyes = st.checkbox("ຊອກຫາຕາ (haarcascade_eye.xml)", value=True)
    eyes_upper = st.checkbox("ຫາຕາສະເພາະ 60% ເທິງຂອງໃບໜ້າ (ບໍ່ມີໃນ code C#)", value=True, disabled=not find_eyes,
                             help="haarcascade_eye ມັກຫາຜິດເປັນຮູດັງ ຫຼື ມຸມປາກ — ຕາຢູ່ເຄິ່ງເທິງຂອງໃບໜ້າສະເໝີ. "
                                  "ປິດ = ຫາທົ່ວໃບໜ້າ ຄື code C# (grayImage.ROI = face)")
    e1, e2 = st.columns(2)
    eye_scale = e1.slider("scaleFactor (ຕາ)", 1.05, 1.5, 1.1, step=0.05, disabled=not find_eyes)
    eye_neighbors = e2.slider("minNeighbors (ຕາ)", 1, 20, 7, disabled=not find_eyes)
    st.divider()
    st.markdown("**LBP** (ກອບຟ້າ = ໃບໜ້າ)")
    l1, l2 = st.columns(2)
    lbp_scale = l1.slider("scaleFactor", 1.05, 1.5, 1.1, step=0.05, key="ex12_lbp_scale")
    lbp_neighbors = l2.slider("minNeighbors", 1, 20, 7, key="ex12_lbp_nb")
    st.divider()
    st.markdown("**DNN — YuNet** (ກອບເຫຼືອງ = ໃບໜ້າ, ຈຸດຂຽວ = ຕາ ດັງ ມຸມປາກ)")
    dnn_threshold = st.slider("scoreThreshold", 0.3, 0.95, 0.6, step=0.05,
                              help="ຄວາມໝັ້ນໃຈຂັ້ນຕ່ຳ (0–1) ທີ່ຈະນັບເປັນໃບໜ້າ. ສູງຂຶ້ນ = ເຂັ້ມງວດຂຶ້ນ, ຜິດໜ້ອຍລົງ")

PARAMS = {
    "haar": dict(face_xml=face_xml, scale=haar_scale, neighbors=haar_neighbors, find_eyes=find_eyes,
                 eye_scale=eye_scale, eye_neighbors=eye_neighbors, equalize=equalize, eyes_upper=eyes_upper),
    "lbp": dict(scale=lbp_scale, neighbors=lbp_neighbors, equalize=equalize),
    "dnn": dict(score_threshold=dnn_threshold),
}
STYLE = {"haar": ("Haar", RED), "lbp": ("LBP", BLUE), "dnn": ("DNN", YELLOW)}

input_image = read_bgr(in_file) if in_file is not None else None

# ເປີດຮູບໃໝ່ -> ລ້າງກອບເກົ່າ (ຄື inputImage = new Image<Bgr, byte>(...))
file_id = in_file.file_id if in_file else None
if ss.ex12_id != file_id:
    ss.ex12_id, ss.ex12_done = file_id, []

# >>> CODE: detectFaceHaar / detectFaceLBP ToolStripMenuItem_Click: if (inputImage == null) return;
no_image = input_image is None
clicked = {
    "haar": m2.button("Detect Face Haar", type="primary", width="stretch", disabled=no_image),
    "lbp": m3.button("Detect Face LBP", type="primary", width="stretch", disabled=no_image),
    "dnn": m4.button("Detect Face DNN", type="primary", width="stretch", disabled=no_image,
                     help="ເພີ່ມ (ບໍ່ມີໃນ C#): YuNet — ໂຄງຂ່າຍປະສາດ CNN ທີ່ເກັ່ງກວ່າ Haar / LBP"),
}
# <<< CODE
for name, was_clicked in clicked.items():
    if was_clicked and name not in ss.ex12_done:
        ss.ex12_done.append(name)
if m7.button("ລ້າງກອບ", width="stretch", disabled=not ss.ex12_done, help="ລຶບກອບທັງໝົດ ກັບໄປຮູບເດີມ"):
    ss.ex12_done = []

# ---------- imgInput ----------
st.markdown("**imgInput**")
if no_image:
    st.info("ເປີດເມນູ **File → Open** ເພື່ອເລືອກຮູບທີ່ມີໃບໜ້າຄົນ.")
    st.stop()

# C# ແຕ້ມໃສ່ inputImage ໂດຍກົງ (ກອບທຸກຄຳສັ່ງຈຶ່ງຢູ່ໃນຮູບດຽວກັນ) ແລະ ຄຳສັ່ງທີ່ສອງຈະກວດຈັບ
# ໃນຮູບທີ່ມີກອບຂອງຄຳສັ່ງທຳອິດແລ້ວ. ໃນນີ້ກວດຈັບໃນຮູບເດີມສະເໝີ ແລ້ວແຕ້ມກອບທຸກຄຳສັ່ງໃສ່ສຳເນົາ.
output = input_image.copy()
thickness = max(3, round(max(output.shape[:2]) / 640))  # C# ໃຊ້ 3; ຮູບໃຫຍ່ -> ກອບໜາຂຶ້ນ ເພື່ອໃຫ້ເຫັນເມື່ອຫຍໍ້ສະແດງ
notes, missed = [], []
try:
    for name in ss.ex12_done:
        faces = find_faces(input_image, name, PARAMS[name], all_angles)
        label, color = STYLE[name]
        n_eyes = sum(len(face["eyes"]) for face in faces)
        for face in faces:
            draw_quad(output, face["box"], color, thickness)
            for eye in face["eyes"]:
                draw_quad(output, eye, GREEN, thickness)
            for x, y in face.get("points", []):
                cv2.circle(output, (round(x), round(y)), thickness + 1, GREEN, -1, cv2.LINE_AA)
        if name == "haar":
            label = f"Haar ({face_xml})"
        notes.append(f"{label}: ພົບ {len(faces)} ໃບໜ້າ" + (f", {n_eyes} ຕາ" if name == "haar" and find_eyes else ""))
        if not faces:
            missed.append(STYLE[name][0])
        if clicked[name] and name != "lbp":                          # C# ສະແດງ MessageBox ສະເພາະ Haar
            st.toast(people_message(len(faces)))                     # MessageBox.Show(...)
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

if missed:
    tips = ["ໃຊ້ **Detect Face DNN** ທີ່ເກັ່ງກວ່າ"] if "DNN" not in missed else []
    if not all_angles:
        tips.insert(0, "ເປີດ **🔄 ທຸກມຸມ** ຖ້າໃບໜ້າອຽງ ຫຼື ນອນ")
    tips.append("ຫຼຸດ minNeighbors / scoreThreshold ຫຼື ເປີດ equalizeHist ໃນ ⚙️")
    why = (" Haar ແລະ LBP ຮູ້ຈັກສະເພາະໃບໜ້າທີ່ຫັນໜ້າຊື່ເຂົ້າກ້ອງ ແລະ ອຽງບໍ່ເກີນ ~10°."
           if {"Haar", "LBP"} & set(missed) else "")
    st.info(f"{' / '.join(missed)} ບໍ່ພົບໃບໜ້າ.{why} ລອງ: " + " · ".join(tips) + ".")

caption = " · ".join(notes) + ("  (🔄 ທຸກມຸມ)" if all_angles and notes else "")
st.image(output, channels="BGR", width="content",
         caption=caption or "ກົດ Detect Face Haar, Detect Face LBP ຫຼື Detect Face DNN")
if ss.ex12_done:
    st.caption("ກອບ**ແດງ** = ໃບໜ້າ (Haar), ກອບ**ຂຽວ** = ຕາ, ກອບ**ຟ້າ** = ໃບໜ້າ (LBP), "
               "ກອບ**ເຫຼືອງ** = ໃບໜ້າ (DNN) ແລະ ຈຸດ**ຂຽວ** = ຕາ / ປາຍດັງ / ມຸມປາກ.")
    st.caption("**Haar / LBP**: ຮຽນຈາກໃບໜ້າທີ່ຕັ້ງຊື່ ຈຶ່ງຕ້ອງໝຸນຮູບ (🔄) ເພື່ອຫາໃບໜ້າອຽງ; Haar ແມ່ນຍຳກວ່າ, "
               "LBP ໄວກວ່າ. **DNN (YuNet)**: ໂຄງຂ່າຍປະສາດ CNN ທີ່ຮຽນຈາກໃບໜ້າຫຼາຍທ່າທາງ ຈຶ່ງທົນຕໍ່ການອຽງ, ແສງ "
               "ແລະ ການຖືກບັງບາງສ່ວນໄດ້ດີກວ່າ. ບໍ່ມີວິທີໃດກວດຈັບໄດ້ 100%: ຫົວດ້ານຫຼັງ, ໃບໜ້າຖືກບັງເກືອບໝົດ "
               "ຫຼື ນ້ອຍ/ມົວຫຼາຍ ຍັງອາດພາດ.")
